// Chunked WY GDN prefill kernels (exact fp32 state S, C=16 sub-chunks, barrier-free register-resident scan).
//
// Modelled on Splash's common/gdn_blocks.h and common/gdn_solve.h:
//   - solve_blocks: 1 TG per (key_head, block), 2 SGs (one per value head tv = h, h+16).
//     SG 0 multiplies [K | Q] @ K^T via matmul2d(16, 32, 16), then each SG solves its
//     16-row delta-rule block and writes split-half (high, low) coefficients + TwoProd decays.
//   - scan_blocks: 1 SG per 16 state rows (256 SGs total), zero TG memory, zero barriers.
//     State S stays in matmul2d(16, 32, 16) destination registers with per-row power-of-2
//     dynamic scaling and split-half inputs (fp32 precision to ~2^-24).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "prefill_args.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint kGdnD = 128u;
constant constexpr uint kGdnHk = 16u;
constant constexpr uint kGdnHv = 32u;
constant constexpr uint kGdnC = 8192u;
constant constexpr uint kGdnB = kPrefillGdnBlock; // 16
constant constexpr uint kGdnKqStride = 2u * kGdnB * kGdnD; // 4096 bfloat elements per (block, key_head)
constant constexpr float kGdnEps = 1e-6f;
constant constexpr float kGdnLog2e = 1.44269504089f;

inline float pg_sigm(float x) { return 1.f / (1.f + fast::exp2(-kGdnLog2e * x)); }
inline float pg_silu(float x) { return x / (1.f + fast::exp2(-kGdnLog2e * x)); }
inline float pg_exp_clamped(float x) { return x <= -88.f ? 0.f : fast::exp(x); }

inline ushort2 pg_lane_xy(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                 ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

struct GdnHalfParts {
  half4 high, low;
  GdnHalfParts(float4 value) : high(half4(value)), low(half4(value - float4(high))) {}
};

inline float2 pg_half_scale(float2 most, thread float2 &inverse) {
  constexpr uint Top = 14u;
  const uint2 exponent = clamp(as_type<uint2>(most) >> 23, uint2(Top + 1u), uint2(254u));
  inverse = as_type<float2>((exponent - Top) << 23);
  return as_type<float2>(min(uint2(254u + Top) - exponent, uint2(254u)) << 23);
}

inline float pg_largest(float4 v) {
  const float4 a = abs(v);
  return max(max(a.x, a.y), max(a.z, a.w));
}

inline float2 pg_row_largest(float2 v) {
  v = max(v, simd_shuffle_xor(v, 1));
  return max(v, simd_shuffle_xor(v, 8));
}

inline float2 pg_row_sum(float2 v) {
  v += simd_shuffle_xor(v, 1);
  return v + simd_shuffle_xor(v, 8);
}

template <class T, class V> inline void pg_put(thread T &t, ushort e, V v) {
#pragma clang loop unroll(full)
  for (ushort i = 0; i < 4u; ++i) t[e + i] = v[i];
}
template <class T> inline float4 pg_four(thread T &t, ushort e) {
  return float4(t[e], t[e + 1u], t[e + 2u], t[e + 3u]);
}

struct GdnBlockSolution {
  half parts[2][32][16]; // 2048 B: [0=high, 1=low][0..15=C, 16..31=Y][lane]
  float decay[16];       // 64 B
  float inverse[32];     // 128 B
  float decay_rest;      // 4 B
  float pad[3];          // 12 B (total 2256 B == kPrefillGdnSolBytes)
};
static_assert(sizeof(GdnBlockSolution) == kPrefillGdnSolBytes, "GdnBlockSolution size mismatch");

constant constexpr auto kGdnOuter =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto kGdnOuterFirst =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto kGdnUpdate =
    matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// 1. Fully parallel 4-tap causal conv+SiLU, q/k RMSNorm, beta/decay gates, packed kqBlocks [block][h][2][16][128].
//    Grid: (16 key heads, nBlocks), Group: (128).
kernel void prefill_gdn_conv_prep(device const bfloat *convIn [[buffer(0)]], device bfloat *convOut [[buffer(1)]],
                                  device const bfloat *P [[buffer(2)]], device const bfloat *BA [[buffer(3)]],
                                  device const float *ssmConv [[buffer(4)]], device const float *ssmA [[buffer(5)]],
                                  device const float *dtBias [[buffer(6)]], device bfloat *kqBlocks [[buffer(7)]],
                                  device bfloat *vOut [[buffer(8)]], device float *decayOut [[buffer(9)]],
                                  device bfloat *betaOut [[buffer(10)]], constant PrefillGdnArgs &a [[buffer(11)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint b = tg.y;
  const uint r0 = b * kGdnB;
  const uint rEnd = min(r0 + kGdnB, a.rows);
  const uint chanOff = (sg == 0u ? h * kGdnD :
                        sg == 1u ? 2048u + h * kGdnD :
                        sg == 2u ? 4096u + h * kGdnD :
                                   4096u + (h + 16u) * kGdnD) + lane * 4u;
  float4 w0, w1, w2, w3;
  {
    const float4 wt0 = ((device const float4 *)(ssmConv + (chanOff + 0u) * 4u))[0];
    const float4 wt1 = ((device const float4 *)(ssmConv + (chanOff + 1u) * 4u))[0];
    const float4 wt2 = ((device const float4 *)(ssmConv + (chanOff + 2u) * 4u))[0];
    const float4 wt3 = ((device const float4 *)(ssmConv + (chanOff + 3u) * 4u))[0];
    w0 = float4(wt0.x, wt1.x, wt2.x, wt3.x);
    w1 = float4(wt0.y, wt1.y, wt2.y, wt3.y);
    w2 = float4(wt0.z, wt1.z, wt2.z, wt3.z);
    w3 = float4(wt0.w, wt1.w, wt2.w, wt3.w);
  }
  const auto loadTap = [&](int r) -> bfloat4 {
    if (r >= 0) return ((device const bfloat4 *)(P + ulong(r) * 12288u + chanOff))[0];
    return ((device const bfloat4 *)(convIn + ulong(3 + r) * kGdnC + chanOff))[0];
  };
  device bfloat *kqBase = kqBlocks + (ulong(b) * kGdnHk + h) * kGdnKqStride;

  for (uint tr = 0u; tr < kGdnB; ++tr) {
    const uint r = r0 + tr;
    if (r >= a.rows) {
      if (sg == 0u) {
        ((device bfloat4 *)(kqBase + (kGdnB + tr) * kGdnD + lane * 4u))[0] = bfloat4(0.0bf);
      } else if (sg == 1u) {
        ((device bfloat4 *)(kqBase + tr * kGdnD + lane * 4u))[0] = bfloat4(0.0bf);
      }
      continue;
    }
    const bfloat4 x0 = loadTap(int(r) - 3);
    const bfloat4 x1 = loadTap(int(r) - 2);
    const bfloat4 x2 = loadTap(int(r) - 1);
    const bfloat4 cur = loadTap(int(r));
    const float4 acc = ((float4(x0) * w0 + float4(x1) * w1) + float4(x2) * w2) + float4(cur) * w3;
    const bfloat4 convBf = bfloat4(bfloat(pg_silu(float(bfloat(acc.x)))),
                                   bfloat(pg_silu(float(bfloat(acc.y)))),
                                   bfloat(pg_silu(float(bfloat(acc.z)))),
                                   bfloat(pg_silu(float(bfloat(acc.w)))));
    if (sg == 0u) {
      const float4 qf = float4(convBf);
      const float qInv = rsqrt(simd_sum(dot(qf, qf)) / 128.f + kGdnEps);
      ((device bfloat4 *)(kqBase + (kGdnB + tr) * kGdnD + lane * 4u))[0] =
          bfloat4(bfloat(float(bfloat(qf.x * qInv)) * 0.0078125f),
                  bfloat(float(bfloat(qf.y * qInv)) * 0.0078125f),
                  bfloat(float(bfloat(qf.z * qInv)) * 0.0078125f),
                  bfloat(float(bfloat(qf.w * qInv)) * 0.0078125f));
    } else if (sg == 1u) {
      const float4 kf = float4(convBf);
      const float kInv = rsqrt(simd_sum(dot(kf, kf)) / 128.f + kGdnEps);
      ((device bfloat4 *)(kqBase + tr * kGdnD + lane * 4u))[0] =
          bfloat4(bfloat(float(bfloat(kf.x * kInv)) * 0.08838834765f),
                  bfloat(float(bfloat(kf.y * kInv)) * 0.08838834765f),
                  bfloat(float(bfloat(kf.z * kInv)) * 0.08838834765f),
                  bfloat(float(bfloat(kf.w * kInv)) * 0.08838834765f));
    } else {
      const uint tv = h + (sg == 2u ? 0u : 16u);
      ((device bfloat4 *)(vOut + ulong(r) * 4096u + tv * kGdnD + lane * 4u))[0] = convBf;
      if (lane == 0u) {
        const float bv = float(BA[ulong(r) * 64u + tv]);
        const float al = float(BA[ulong(r) * 64u + 32u + tv]);
        const bfloat bet = bfloat(pg_sigm(bv));
        const float xa = float(bfloat(al + dtBias[tv]));
        const float sp = float(bfloat(max(xa, 0.f) + fast::log2(1.f + fast::exp2(-kGdnLog2e * fabs(xa))) * 0.69314718056f));
        betaOut[ulong(r) * kGdnHv + tv] = bet;
        decayOut[ulong(r) * kGdnHv + tv] = pg_exp_clamped(ssmA[tv] * sp);
      }
    }
  }
  if (a.copyConv && rEnd == a.rows) {
    for (uint j = 0u; j < 3u; ++j)
      ((device bfloat4 *)(convOut + ulong(j) * kGdnC + chanOff))[0] = loadTap(int(a.rows) - 3 + int(j));
  }
}

// 1b. Fused conv_prep + solve_blocks: computes 4-tap conv+SiLU, q/k RMSNorm, beta/decay gates,
//     packed kqBlocks, vOut, AND solves the 16-row delta-rule block directly from TG memory
//     (zero kqBlocks/decay/beta DRAM round-trip, saves 1 dispatch per GDN layer per chunk).
//     Grid: (16 key heads, nBlocks), Group: (128 = 4 SGs).
kernel void prefill_gdn_conv_prep_solve(device const bfloat *convIn [[buffer(0)]], device bfloat *convOut [[buffer(1)]],
                                        device const bfloat *P [[buffer(2)]], device const bfloat *BA [[buffer(3)]],
                                        device const float *ssmConv [[buffer(4)]], device const float *ssmA [[buffer(5)]],
                                        device const float *dtBias [[buffer(6)]], device bfloat *kqBlocks [[buffer(7)]],
                                        device bfloat *vOut [[buffer(8)]], device GdnBlockSolution *solutions [[buffer(9)]],
                                        constant PrefillGdnArgs &a [[buffer(10)]],
                                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat kqLocal[2u * kGdnB * kGdnD]; // 8 KiB
  threadgroup float4 products[2][kGdnB][kGdnB / 4];           // 2 KiB
  threadgroup float decayLocal[2][kGdnB];                     // 128 B
  threadgroup float betaLocal[2][kGdnB];                      // 128 B

  const uint h = tg.x;
  const uint b = tg.y;
  const uint r0 = b * kGdnB;
  const uint rEnd = min(r0 + kGdnB, a.rows);
  const uint chanOff = (sg == 0u ? h * kGdnD :
                        sg == 1u ? 2048u + h * kGdnD :
                        sg == 2u ? 4096u + h * kGdnD :
                                   4096u + (h + 16u) * kGdnD) + lane * 4u;
  float4 w0, w1, w2, w3;
  {
    const float4 wt0 = ((device const float4 *)(ssmConv + (chanOff + 0u) * 4u))[0];
    const float4 wt1 = ((device const float4 *)(ssmConv + (chanOff + 1u) * 4u))[0];
    const float4 wt2 = ((device const float4 *)(ssmConv + (chanOff + 2u) * 4u))[0];
    const float4 wt3 = ((device const float4 *)(ssmConv + (chanOff + 3u) * 4u))[0];
    w0 = float4(wt0.x, wt1.x, wt2.x, wt3.x);
    w1 = float4(wt0.y, wt1.y, wt2.y, wt3.y);
    w2 = float4(wt0.z, wt1.z, wt2.z, wt3.z);
    w3 = float4(wt0.w, wt1.w, wt2.w, wt3.w);
  }
  const auto loadTap = [&](int r) -> bfloat4 {
    if (r >= 0) return ((device const bfloat4 *)(P + ulong(r) * 12288u + chanOff))[0];
    return ((device const bfloat4 *)(convIn + ulong(3 + r) * kGdnC + chanOff))[0];
  };
  device bfloat *kqBase = kqBlocks + (ulong(b) * kGdnHk + h) * kGdnKqStride;

  for (uint tr = 0u; tr < kGdnB; ++tr) {
    const uint r = r0 + tr;
    if (r >= a.rows) {
      if (sg == 0u) {
        ((device bfloat4 *)(kqBase + (kGdnB + tr) * kGdnD + lane * 4u))[0] = bfloat4(0.0bf);
        ((threadgroup bfloat4 *)(kqLocal + (kGdnB + tr) * kGdnD + lane * 4u))[0] = bfloat4(0.0bf);
      } else if (sg == 1u) {
        ((device bfloat4 *)(kqBase + tr * kGdnD + lane * 4u))[0] = bfloat4(0.0bf);
        ((threadgroup bfloat4 *)(kqLocal + tr * kGdnD + lane * 4u))[0] = bfloat4(0.0bf);
      } else if (lane == 0u) {
        decayLocal[sg - 2u][tr] = 1.f;
        betaLocal[sg - 2u][tr] = 0.f;
      }
      continue;
    }
    const bfloat4 x0 = loadTap(int(r) - 3);
    const bfloat4 x1 = loadTap(int(r) - 2);
    const bfloat4 x2 = loadTap(int(r) - 1);
    const bfloat4 cur = loadTap(int(r));
    const float4 acc = ((float4(x0) * w0 + float4(x1) * w1) + float4(x2) * w2) + float4(cur) * w3;
    const bfloat4 convBf = bfloat4(bfloat(pg_silu(float(bfloat(acc.x)))),
                                   bfloat(pg_silu(float(bfloat(acc.y)))),
                                   bfloat(pg_silu(float(bfloat(acc.z)))),
                                   bfloat(pg_silu(float(bfloat(acc.w)))));
    if (sg == 0u) {
      const float4 qf = float4(convBf);
      const float qInv = rsqrt(simd_sum(dot(qf, qf)) / 128.f + kGdnEps);
      const bfloat4 qOut = bfloat4(bfloat(float(bfloat(qf.x * qInv)) * 0.0078125f),
                                   bfloat(float(bfloat(qf.y * qInv)) * 0.0078125f),
                                   bfloat(float(bfloat(qf.z * qInv)) * 0.0078125f),
                                   bfloat(float(bfloat(qf.w * qInv)) * 0.0078125f));
      ((device bfloat4 *)(kqBase + (kGdnB + tr) * kGdnD + lane * 4u))[0] = qOut;
      ((threadgroup bfloat4 *)(kqLocal + (kGdnB + tr) * kGdnD + lane * 4u))[0] = qOut;
    } else if (sg == 1u) {
      const float4 kf = float4(convBf);
      const float kInv = rsqrt(simd_sum(dot(kf, kf)) / 128.f + kGdnEps);
      const bfloat4 kOut = bfloat4(bfloat(float(bfloat(kf.x * kInv)) * 0.08838834765f),
                                   bfloat(float(bfloat(kf.y * kInv)) * 0.08838834765f),
                                   bfloat(float(bfloat(kf.z * kInv)) * 0.08838834765f),
                                   bfloat(float(bfloat(kf.w * kInv)) * 0.08838834765f));
      ((device bfloat4 *)(kqBase + tr * kGdnD + lane * 4u))[0] = kOut;
      ((threadgroup bfloat4 *)(kqLocal + tr * kGdnD + lane * 4u))[0] = kOut;
    } else {
      const uint tv = h + (sg == 2u ? 0u : 16u);
      ((device bfloat4 *)(vOut + ulong(r) * 4096u + tv * kGdnD + lane * 4u))[0] = convBf;
      if (lane == 0u) {
        const float bv = float(BA[ulong(r) * 64u + tv]);
        const float al = float(BA[ulong(r) * 64u + 32u + tv]);
        const bfloat bet = bfloat(pg_sigm(bv));
        const float xa = float(bfloat(al + dtBias[tv]));
        const float sp = float(bfloat(max(xa, 0.f) + fast::log2(1.f + fast::exp2(-kGdnLog2e * fabs(xa))) * 0.69314718056f));
        betaLocal[sg - 2u][tr] = float(bet);
        decayLocal[sg - 2u][tr] = pg_exp_clamped(ssmA[tv] * sp);
      }
    }
  }
  if (a.copyConv && rEnd == a.rows) {
    for (uint j = 0u; j < 3u; ++j)
      ((device bfloat4 *)(convOut + ulong(j) * kGdnC + chanOff))[0] = loadTap(int(a.rows) - 3 + int(j));
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {
    constexpr auto kGdnOuter16 =
        matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    const ushort2 at = pg_lane_xy(ushort(lane));
    matmul2d<kGdnOuter16, execution_simdgroup> op;
    const array<int, 2> stKq{1, int(kGdnD)};
    const uint leftBase = sg * kGdnB;
    auto sA = tensor(kqLocal + leftBase * kGdnD, extents<int, 16, 16>(), stKq);
    auto sB = tensor(kqLocal, extents<int, 16, 16>(), stKq);
    auto sums = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < 8u; ++e) sums[e] = 0.f;
#pragma clang loop unroll(full)
    for (uint dim = 0u; dim < kGdnD; dim += 16u) {
      auto tL = tensor(kqLocal + leftBase * kGdnD + dim, extents<int, 16, 16>(), stKq);
      auto tR = tensor(kqLocal + dim, extents<int, 16, 16>(), stKq);
      op.run(tL, tR, sums);
    }
#pragma clang loop unroll(full)
    for (ushort r = 0u; r < 2u; ++r)
      products[sg][at.y + 8u * r][at.x / 4u] = pg_four(sums, 4u * r);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 2u || lane >= kGdnB) return;

  const uint tv = h + sg * kGdnHk;
  device GdnBlockSolution &sol = solutions[ulong(b) * kGdnHv + tv];

  float updates[kGdnB], outputs[kGdnB];
  float reached = 1.f, rest = 0.f;
#pragma clang loop unroll(full)
  for (uint t = 0u; t < kGdnB; ++t) {
    const float d = decayLocal[sg][t];
    const float bv = betaLocal[sg][t];
    const float prod = reached * d;
    const float err = fma(rest, d, fma(reached, d, -prod));
    reached = prod + err;
    rest = err - (reached - prod);
    if (lane == t) sol.decay[t] = reached;
    float mem = 0.f, rd = 0.f;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < t; ++s) {
      updates[s] *= d;
      mem = fma(products[0][t][s / 4u][s & 3u], updates[s], mem);
      rd = fma(products[1][t][s / 4u][s & 3u], updates[s], rd);
    }
    updates[t] = bv * ((lane == t ? 1.f : 0.f) - mem);
    outputs[t] = fma(products[1][t][t / 4u][t & 3u], updates[t], rd);
  }
  if (lane == 0u) sol.decay_rest = rest;

#pragma clang loop unroll(full)
  for (uint row = 0u; row < 2u * kGdnB; ++row) {
    const float val = row < kGdnB ? updates[row] : outputs[row - kGdnB];
    float2 inv;
    const float scaled = val * pg_half_scale(float2(simd_max(abs(val))), inv).x;
    if (lane == 0u) sol.inverse[row] = inv.x;
    const half hi = half(scaled);
    sol.parts[0][row][lane] = hi;
    sol.parts[1][row][lane] = half(scaled - float(hi));
  }
}

// 2. Solve 16-row blocks: 1 TG per (key_head, block), 2 SGs (tv = h and tv = h + 16).
//    Grid: (16, nBlocks), Group: (64).
kernel void prefill_gdn_solve_blocks(device const bfloat *kqBlocks [[buffer(0)]],
                                     device const float *decay [[buffer(1)]],
                                     device const bfloat *beta [[buffer(2)]],
                                     device GdnBlockSolution *solutions [[buffer(3)]],
                                     constant PrefillGdnArgs &a [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 products[2][kGdnB][kGdnB / 4]; // 2 KiB
  const uint h = tg.x;
  const uint b = tg.y;
  const uint first = b * kGdnB;
  const uint live = min(kGdnB, a.rows - first);

  if (sg == 0u) {
    device const bfloat *rows = kqBlocks + (ulong(b) * kGdnHk + h) * kGdnKqStride;
    const ushort2 at = pg_lane_xy(ushort(lane));
    matmul2d<kGdnOuter, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sums = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < 16u; ++e) sums[e] = 0.f;
#pragma clang loop unroll(full)
    for (uint dim = 0u; dim < kGdnD; dim += 16u) {
#pragma clang loop unroll(full)
      for (ushort j = 0u; j < 4u; ++j) {
        const uint token = at.y + 8u * (j & 1u);
        const bfloat4 v = *reinterpret_cast<device const bfloat4 *>(
            rows + (token + (j >> 1) * kGdnB) * kGdnD + dim + at.x);
        if (j < 2u) pg_put(left, 4u * j, v);
        pg_put(right, 4u * j, v);
      }
      op.run(left, right, sums);
    }
#pragma clang loop unroll(full)
    for (ushort r = 0u; r < 2u; ++r) {
      products[0][at.y + 8u * r][at.x / 4u] = pg_four(sums, 4u * r);
#pragma clang loop unroll(full)
      for (ushort i = 0u; i < 4u; ++i)
        reinterpret_cast<threadgroup float *>(products[1][at.x + i])[at.y + 8u * r] = sums[8u + 4u * r + i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane >= kGdnB) return;

  const uint tv = h + sg * kGdnHk;
  const uint gate = first * kGdnHv + tv;
  device GdnBlockSolution &sol = solutions[ulong(b) * kGdnHv + tv];

  float updates[kGdnB], outputs[kGdnB];
  float reached = 1.f, rest = 0.f;
#pragma clang loop unroll(full)
  for (uint t = 0u; t < kGdnB; ++t) {
    const float d = t < live ? decay[gate + t * kGdnHv] : 1.f;
    const float bv = t < live ? float(beta[gate + t * kGdnHv]) : 0.f;
    const float prod = reached * d;
    const float err = fma(rest, d, fma(reached, d, -prod));
    reached = prod + err;
    rest = err - (reached - prod);
    if (lane == t) sol.decay[t] = reached;
    float mem = 0.f, rd = 0.f;
#pragma clang loop unroll(full)
    for (uint s = 0u; s < t; ++s) {
      updates[s] *= d;
      mem = fma(products[0][t][s / 4u][s & 3u], updates[s], mem);
      rd = fma(products[1][t][s / 4u][s & 3u], updates[s], rd);
    }
    updates[t] = bv * ((lane == t ? 1.f : 0.f) - mem);
    outputs[t] = fma(products[1][t][t / 4u][t & 3u], updates[t], rd);
  }
  if (lane == 0u) sol.decay_rest = rest;

#pragma clang loop unroll(full)
  for (uint row = 0u; row < 2u * kGdnB; ++row) {
    const float val = row < kGdnB ? updates[row] : outputs[row - kGdnB];
    float2 inv;
    const float scaled = val * pg_half_scale(float2(simd_max(abs(val))), inv).x;
    if (lane == 0u) sol.inverse[row] = inv.x;
    const half hi = half(scaled);
    sol.parts[0][row][lane] = hi;
    sol.parts[1][row][lane] = half(scaled - float(hi));
  }
}

// 3. Barrier-free register-resident scan: 1 SG per 16 state rows (32 heads x 8 groups = 256 SGs).
//    Grid: (256), Group: (32).
kernel void prefill_gdn_scan_blocks(device float *S [[buffer(0)]],
                                    device const bfloat *kqBlocks [[buffer(1)]],
                                    device const bfloat *values [[buffer(2)]],
                                    device GdnBlockSolution *solutions [[buffer(3)]],
                                    device bfloat *output [[buffer(4)]],
                                    constant PrefillGdnArgs &a [[buffer(5)]],
                                    uint index [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HeadGroups = kGdnD / kGdnB; // 8
  constexpr uint ValueWidth = kGdnHv * kGdnD; // 4096
  const uint tv = index / HeadGroups;
  const uint h = tv & 15u;
  const uint firstRow = (index % HeadGroups) * kGdnB;
  const ushort2 at = pg_lane_xy(ushort(lane));

  matmul2d<kGdnOuter, execution_simdgroup> outer;
  matmul2d<kGdnOuterFirst, execution_simdgroup> outerFirst;
  matmul2d<kGdnUpdate, execution_simdgroup> update;

  const auto steps = [&](device bfloat *blk, ushort hh) {
    return tensor(blk + 16u * hh, extents<int, 16, 2 * kGdnB>(), array<int, 2>{1, int(kGdnD)});
  };
  const auto columns = [&](device bfloat *blk, ushort gg) {
    return tensor(blk + 32u * gg, extents<int, 32, kGdnB>(), array<int, 2>{1, int(kGdnD)});
  };
  const auto solRows = [&](device half *part) {
    return tensor(part, extents<int, kGdnB, 2 * kGdnB>(), array<int, 2>{1, int(kGdnB)});
  };

  auto high = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto low = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto resHigh = outer.template get_left_input_cooperative_tensor<half, half, float>();
  auto resLow = outer.template get_left_input_cooperative_tensor<half, half, float>();
  auto updHigh = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto updLow = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
  using Columns = decltype(columns(const_cast<device bfloat *>(kqBlocks), 0));
#define GDN_STATE update.template get_destination_cooperative_tensor<decltype(updHigh), Columns, float>()
  auto s0 = GDN_STATE, s1 = GDN_STATE, s2 = GDN_STATE, s3 = GDN_STATE;
#undef GDN_STATE
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    fn(ushort(1), s1);
    fn(ushort(2), s2);
    fn(ushort(3), s3);
  };
  const auto cell = [&](ushort r, ushort hh) {
    return (ulong(tv) * kGdnD + firstRow + at.y + 8u * r) * kGdnD + 16u * hh + at.x;
  };

  float2 bound = 0.f, inverse;
  each([&](ushort gg, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
    for (ushort hh = 0u; hh < 2u; ++hh)
#pragma clang loop unroll(full)
      for (ushort r = 0u; r < 2u; ++r) {
        const float4 val = *reinterpret_cast<device const float4 *>(S + cell(r, 2u * gg + hh));
        bound[r] = max(bound[r], pg_largest(val));
        pg_put(s, 8u * hh + 4u * r, val);
      }
  });
  bound = pg_row_largest(bound);
  {
    const float2 sc = pg_half_scale(bound, inverse);
    each([&](ushort, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort e = 0u; e < 16u; ++e) s[e] *= sc[(e >> 2) & 1u];
    });
  }

  device bfloat *blk = const_cast<device bfloat *>(kqBlocks + ulong(h) * kGdnKqStride);
  device GdnBlockSolution *sol = solutions + tv;
  const uint last = a.rows - 1u;
  float carry = 0.f;

  for (uint first = 0u; first < a.rows; first += kGdnB, blk += kGdnHk * kGdnKqStride, sol += kGdnHv) {
    auto sums = outer.template get_destination_cooperative_tensor<decltype(high), decltype(steps(blk, 0)), float>();
    each([&](ushort gg, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort hh = 0u; hh < 2u; ++hh) {
#pragma clang loop unroll(full)
        for (ushort r = 0u; r < 2u; ++r) {
          const GdnHalfParts parts(pg_four(s, 8u * hh + 4u * r));
          pg_put(high, 4u * r, parts.high);
          pg_put(low, 4u * r, parts.low);
        }
        auto rt = steps(blk, 2u * gg + hh);
        if (gg == 0u && hh == 0u) outerFirst.run(low, rt, sums);
        else outer.run(low, rt, sums);
        outer.run(high, rt, sums);
      }
    });

    const float4 dec = *reinterpret_cast<device const float4 *>(sol->decay + at.x);
    float4 outputs[2], updates[2];
    float2 unit;
    {
      float4 residual[2];
#pragma clang loop unroll(full)
      for (ushort r = 0u; r < 2u; ++r) {
        float4 val;
#pragma clang loop unroll(full)
        for (ushort i = 0u; i < 4u; ++i)
          val[i] = float(values[ulong(min(first + at.x + i, last)) * ValueWidth + tv * kGdnD + firstRow + at.y + 8u * r]);
        residual[r] = fma(-dec * inverse[r], pg_four(sums, 4u * r), val);
        outputs[r] = pg_four(sums, 8u + 4u * r) * inverse[r];
      }
      const float2 sc = pg_half_scale(pg_row_largest(float2(pg_largest(residual[0]), pg_largest(residual[1]))), unit);
#pragma clang loop unroll(full)
      for (ushort r = 0u; r < 2u; ++r) {
        const GdnHalfParts parts(residual[r] * sc[r]);
        pg_put(resHigh, 4u * r, parts.high);
        pg_put(resLow, 4u * r, parts.low);
      }
    }
    {
      auto rHigh = solRows(sol->parts[0][0]);
      auto rLow = solRows(sol->parts[1][0]);
      auto solved = outer.template get_destination_cooperative_tensor<decltype(resHigh), decltype(rHigh), float>();
      outerFirst.run(resLow, rLow, solved);
      outer.run(resLow, rHigh, solved);
      outer.run(resHigh, rLow, solved);
      outer.run(resHigh, rHigh, solved);
      const float4 updUnit = *reinterpret_cast<device const float4 *>(sol->inverse + at.x);
      const float4 outUnit = *reinterpret_cast<device const float4 *>(sol->inverse + kGdnB + at.x);
#pragma clang loop unroll(full)
      for (ushort r = 0u; r < 2u; ++r) {
        updates[r] = pg_four(solved, 4u * r) * updUnit * unit[r];
        outputs[r] = fma(dec, outputs[r], pg_four(solved, 8u + 4u * r) * outUnit * unit[r]);
#pragma clang loop unroll(full)
        for (ushort i = 0u; i < 4u; ++i)
          if (first + at.x + i < a.rows)
            output[ulong(first + at.x + i) * ValueWidth + tv * kGdnD + firstRow + at.y + 8u * r] = bfloat(outputs[r][i]);
      }
    }

    const float end = sol->decay[kGdnB - 1u];
    const float rest = sol->decay_rest + carry * end;
    const float decayed = end + rest;
    carry = decayed > 0.f ? (rest - (decayed - end)) / decayed : 0.f;
    const float2 grown = pg_row_sum(float2(dot(abs(updates[0]), 1.f), dot(abs(updates[1]), 1.f)));
    bound = bound * decayed + grown;
    float2 nextInv;
    const float2 nextSc = pg_half_scale(bound, nextInv);
    const float2 keep = decayed * min(inverse * nextSc, float2(MAXFLOAT));
#pragma clang loop unroll(full)
    for (ushort r = 0u; r < 2u; ++r) {
      const GdnHalfParts parts(updates[r] * nextSc[r]);
      pg_put(updHigh, 4u * r, parts.high);
      pg_put(updLow, 4u * r, parts.low);
    }
    each([&](ushort gg, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
      for (ushort e = 0u; e < 16u; ++e) s[e] *= keep[(e >> 2) & 1u];
      auto rt = columns(blk, gg);
      update.run(updLow, rt, s);
      update.run(updHigh, rt, s);
    });
    inverse = nextInv;
  }

  each([&](ushort gg, thread auto &s) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
    for (ushort hh = 0u; hh < 2u; ++hh)
#pragma clang loop unroll(full)
      for (ushort r = 0u; r < 2u; ++r) {
        *reinterpret_cast<device float4 *>(S + cell(r, 2u * gg + hh)) = pg_four(s, 8u * hh + 4u * r) * inverse[r];
      }
  });
}

// 4. Gated RMSNorm per (row, value head tv) -> hOutBf [rows][4096].
// Grid: (rows, 32), group: (32).
kernel void prefill_gdn_norm_gate(device const bfloat *oIn [[buffer(0)]], device const bfloat *P [[buffer(1)]],
                                  device const float *ssmNorm [[buffer(2)]], device bfloat *hOutBf [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, tv = tg.y;
  const float4 nw = ((device const float4 *)ssmNorm)[lane];
  const float4 v = float4(((device const bfloat4 *)(oIn + ulong(row) * 4096u + tv * kGdnD))[lane]);
  const float inv = rsqrt(simd_sum(dot(v, v)) / 128.f + kGdnEps);
  const float4 z = float4(((device const bfloat4 *)(P + ulong(row) * 12288u + 8192u + tv * kGdnD))[lane]);
  const float n0 = float(bfloat((v.x * inv) * nw.x));
  const float n1 = float(bfloat((v.y * inv) * nw.y));
  const float n2 = float(bfloat((v.z * inv) * nw.z));
  const float n3 = float(bfloat((v.w * inv) * nw.w));
  ((device bfloat4 *)(hOutBf + ulong(row) * 4096u + tv * kGdnD))[lane] =
      bfloat4(bfloat(n0 / (1.f + fast::exp2(-kGdnLog2e * z.x))),
              bfloat(n1 / (1.f + fast::exp2(-kGdnLog2e * z.y))),
              bfloat(n2 / (1.f + fast::exp2(-kGdnLog2e * z.z))),
              bfloat(n3 / (1.f + fast::exp2(-kGdnLog2e * z.w))));
}

// 4b. Gated RMSNorm fused directly into tiled INT8 codes/scales/bfloat4-terms (skips writing dead hOutBf!).
// Eliminates 360 prefill_i8_quantize_tiles calls AND 5.28 GB of hOutBf traffic at 22.6K!
// Grid: (ceil(rows/32), 32 heads), Group: (256 = 8 SGs).
kernel void prefill_gdn_norm_gate_i8(device const bfloat *oIn [[buffer(0)]], device const bfloat *P [[buffer(1)]],
                                     device const float *ssmNorm [[buffer(2)]],
                                     device uint4 *i8Codes [[buffer(3)]], device float4 *i8Scales [[buffer(4)]],
                                     device bfloat4 *i8Terms [[buffer(5)]], constant uint &rows [[buffer(6)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint tv = tg.y;
  const uint y = sg;
  const uint row0 = tg.x * 32u + y;
  if (row0 >= rows) return;
  const float4 nw = reinterpret_cast<device const float4 *>(ssmNorm)[lane];
  const uint subGrp = lane >> 3;        // 0..3 within head's 128 dims
  const uint group = tv * 4u + subGrp;  // 0..127 across K=4096
  const uint subLane = lane & 7u;       // 0..7 -> k = subGrp*32 + subLane*4
  const uint x = subLane & 3u;          // 0..3
  const uint t = subLane >> 2;          // 0..1
  uint4 words = uint4(0u);
  float4 sc4 = float4(0.f), tm4 = float4(0.f);
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint row = row0 + r * 8u;
    float4 o = float4(0.f);
    if (row < rows) {
      const float4 v = float4(reinterpret_cast<device const bfloat4 *>(oIn + ulong(row) * 4096u + tv * kGdnD)[lane]);
      const float inv = rsqrt(simd_sum(dot(v, v)) / 128.f + kGdnEps);
      const float4 z = float4(reinterpret_cast<device const bfloat4 *>(P + ulong(row) * 12288u + 8192u + tv * kGdnD)[lane]);
      const float4 n = float4(bfloat4(bfloat((v.x * inv) * nw.x), bfloat((v.y * inv) * nw.y),
                                      bfloat((v.z * inv) * nw.z), bfloat((v.w * inv) * nw.w)));
      o = float4(bfloat4(bfloat(n.x / (1.f + fast::exp2(-kGdnLog2e * z.x))),
                         bfloat(n.y / (1.f + fast::exp2(-kGdnLog2e * z.y))),
                         bfloat(n.z / (1.f + fast::exp2(-kGdnLog2e * z.z))),
                         bfloat(n.w / (1.f + fast::exp2(-kGdnLog2e * z.w)))));
    }
    const float4 ax = fabs(o);
    float m = max(max(ax.x, ax.y), max(ax.z, ax.w));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    uint fin = all(isfinite(o)) ? 1u : 0u;
    fin &= simd_shuffle_xor(fin, 1);
    fin &= simd_shuffle_xor(fin, 2);
    fin &= simd_shuffle_xor(fin, 4);
    const bool coded = (fin != 0u) && (m > 0x1p-100f);
    const float invQ = coded ? precise::divide(127.0f, m) : 0.0f;
    const float sc = coded ? precise::divide(m, 127.0f) : 0.0f;
    const int4 q = int4(clamp(rint(o * invQ), -127.0f, 127.0f));
    words = select(words, uint4(as_type<uint>(char4(q))), uint4(0u, 1u, 2u, 3u) == r);
    int cs = q.x + q.y + q.z + q.w;
    cs += simd_shuffle_xor(cs, 1);
    cs += simd_shuffle_xor(cs, 2);
    cs += simd_shuffle_xor(cs, 4);
    const float qnan = as_type<float>(0x7fc00000u);
    sc4[r] = fin ? sc : qnan;
    tm4[r] = fin ? (sc * float(cs)) : qnan;
  }
  const ulong sAt = (ulong(tg.x) * 128u + group) * 8u + y;
  i8Codes[sAt * 8u + x * 2u + t] = words;
  if (subLane == 0u) {
    i8Scales[sAt] = sc4;
    i8Terms[sAt] = bfloat4(tm4);
  }
}
