// Chunked WY GDN prefill kernels (fp32 state S, C=32 sub-chunks, log-space stable decay).
//
// Round 3: Moves solve_blocks (K@K^T, Q@K^T) and scan_blocks (W@S^T, Q@S^T, M@tildeU, K^T@tildeU)
// onto Metal 4 execution_simdgroups<4> matmul2d(32, 32, 32) / (32, 64, 32) with bfloat inputs and
// fp32 accumulation; state S remains exact fp32 in global memory / registers (only rounded to bfloat
// for the transient matmul2d operand reads, matching splash gdn_blocks.metal).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "prefill_args.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint kGdnD = 128u;
constant constexpr uint kGdnHv = 32u;
constant constexpr uint kGdnC = 8192u;
constant constexpr uint kGdnB = kPrefillGdnBlock; // 32
constant constexpr float kGdnEps = 1e-6f;
constant constexpr float kGdnLog2e = 1.44269504089f;

inline float pg_sigm(float x) { return 1.f / (1.f + fast::exp2(-kGdnLog2e * x)); }
inline float pg_silu(float x) { return x / (1.f + fast::exp2(-kGdnLog2e * x)); }
inline float pg_exp_clamped(float x) { return x <= -88.f ? 0.f : fast::exp(x); }

// 1. Fully parallel 4-tap causal conv+SiLU, q/k RMSNorm, beta/logDecay gates, carried convOut[0..2].
// Grid: (16 key heads, ceil(rows / 16)), group: (128).
kernel void prefill_gdn_conv_prep(device const bfloat *convIn [[buffer(0)]], device bfloat *convOut [[buffer(1)]],
                                  device const bfloat *P [[buffer(2)]], device const bfloat *BA [[buffer(3)]],
                                  device const float *ssmConv [[buffer(4)]], device const float *ssmA [[buffer(5)]],
                                  device const float *dtBias [[buffer(6)]], device bfloat *qOut [[buffer(7)]],
                                  device bfloat *kOut [[buffer(8)]], device bfloat *vOut [[buffer(9)]],
                                  device float *logDecay [[buffer(10)]], device bfloat *betaOut [[buffer(11)]],
                                  constant PrefillGdnArgs &a [[buffer(12)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
  const uint h = tg.x;
  const uint r0 = tg.y * 16u;
  const uint rEnd = min(r0 + 16u, a.rows);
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

  for (uint r = r0; r < rEnd; ++r) {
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
      ((device bfloat4 *)(qOut + ulong(r) * 2048u + h * kGdnD + lane * 4u))[0] =
          bfloat4(bfloat(float(bfloat(qf.x * qInv)) * 0.0078125f),
                  bfloat(float(bfloat(qf.y * qInv)) * 0.0078125f),
                  bfloat(float(bfloat(qf.z * qInv)) * 0.0078125f),
                  bfloat(float(bfloat(qf.w * qInv)) * 0.0078125f));
    } else if (sg == 1u) {
      const float4 kf = float4(convBf);
      const float kInv = rsqrt(simd_sum(dot(kf, kf)) / 128.f + kGdnEps);
      ((device bfloat4 *)(kOut + ulong(r) * 2048u + h * kGdnD + lane * 4u))[0] =
          bfloat4(bfloat(float(bfloat(kf.x * kInv)) * 0.08838834765f),
                  bfloat(float(bfloat(kf.y * kInv)) * 0.08838834765f),
                  bfloat(float(bfloat(kf.z * kInv)) * 0.08838834765f),
                  bfloat(float(bfloat(kf.w * kInv)) * 0.08838834765f));
    } else {
      const uint tv = h + (sg == 2u ? 0u : 16u);
      ((device bfloat4 *)(vOut + ulong(r) * 4096u + tv * kGdnD + lane * 4u))[0] = convBf;
      if (lane == 0u) {
        const float b = float(BA[ulong(r) * 64u + tv]);
        const float al = float(BA[ulong(r) * 64u + 32u + tv]);
        const bfloat bet = bfloat(pg_sigm(b));
        const float xa = float(bfloat(al + dtBias[tv]));
        const float sp = float(bfloat(max(xa, 0.f) + fast::log2(1.f + fast::exp2(-kGdnLog2e * fabs(xa))) * 0.69314718056f));
        betaOut[ulong(r) * kGdnHv + tv] = bet;
        logDecay[ulong(r) * kGdnHv + tv] = ssmA[tv] * sp;
      }
    }
  }
  if (a.copyConv && rEnd == a.rows) {
    for (uint j = 0; j < 3u; ++j)
      ((device bfloat4 *)(convOut + ulong(j) * kGdnC + chanOff))[0] = loadTap(int(a.rows) - 3 + int(j));
  }
}

// 2. Parallel WY block solver using execution_simdgroups<4> matmul2d(32, 32, 32) for K@K^T and Q@K^T!
//    Grid: (32 value heads, nBlocks), Group: (128).
kernel void prefill_gdn_solve_blocks(device const bfloat *qIn [[buffer(0)]], device const bfloat *kIn [[buffer(1)]],
                                     device const bfloat *vIn [[buffer(2)]], device const float *logDecay [[buffer(3)]],
                                     device const bfloat *betaIn [[buffer(4)]], device bfloat *wOut [[buffer(5)]],
                                     device bfloat *uOut [[buffer(6)]], device float *mOut [[buffer(7)]],
                                     device float *gOut [[buffer(8)]], device float *gToEndOut [[buffer(9)]],
                                     device float *gEndOut [[buffer(10)]], constant PrefillGdnArgs &a [[buffer(11)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint tv = tg.x, b = tg.y, h = tv & 15u;
  const uint first = b * kGdnB;
  const uint live = min(kGdnB, a.rows - first);
  const ulong blkHead = ulong(b) * kGdnHv + tv;

  threadgroup float shG[kGdnB];
  threadgroup float shPrefix[kGdnB];
  threadgroup float shBeta[kGdnB];
  threadgroup float shGamma[kGdnB];
  threadgroup bfloat shK[kGdnB * kGdnD]; // 8 KB
  threadgroup bfloat shQ[kGdnB * kGdnD]; // 8 KB
  threadgroup float shL[kGdnB * kGdnB];  // 4 KB
  threadgroup float shM[kGdnB * kGdnB];  // 4 KB (total TG = 24.5 KB)
  threadgroup uint shOverflow[1];

  if (tid < kGdnB) {
    shG[tid] = tid < live ? logDecay[ulong(first + tid) * kGdnHv + tv] : 0.f;
    shBeta[tid] = tid < live ? float(betaIn[ulong(first + tid) * kGdnHv + tv]) : 0.f;
  }
  for (uint p = 0; p < 8u; ++p) {
    const uint idx4 = p * 128u + tid;
    const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
    if (r < live) {
      *(threadgroup bfloat4 *)(shK + r * kGdnD + c4) = *(device const bfloat4 *)(kIn + ulong(first + r) * 2048u + h * kGdnD + c4);
      *(threadgroup bfloat4 *)(shQ + r * kGdnD + c4) = *(device const bfloat4 *)(qIn + ulong(first + r) * 2048u + h * kGdnD + c4);
    } else {
      *(threadgroup bfloat4 *)(shK + r * kGdnD + c4) = bfloat4(0.0bf);
      *(threadgroup bfloat4 *)(shQ + r * kGdnD + c4) = bfloat4(0.0bf);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // K@K^T and Q@K^T via matmul2d(32, 32, 32)!
  constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  const array<int, 2> st{1, int(kGdnD)};
  auto sampleK = tensor(shK, extents<int, 32, 32>(), st);
  auto kkAcc = op.template get_destination_cooperative_tensor<decltype(sampleK), decltype(sampleK), float>();
  auto qkAcc = op.template get_destination_cooperative_tensor<decltype(sampleK), decltype(sampleK), float>();
#pragma unroll
  for (ushort i = 0; i < kkAcc.get_capacity(); ++i) kkAcc[i] = 0.f, qkAcc[i] = 0.f;
#pragma unroll
  for (uint k0 = 0; k0 < kGdnD; k0 += 32u) {
    auto kt = tensor(shK + k0, extents<int, 32, 32>(), st);
    auto qt = tensor(shQ + k0, extents<int, 32, 32>(), st);
    op.run(kt, kt, kkAcc);
    op.run(qt, kt, qkAcc);
  }
  auto tL = tensor(shL, extents<int, 32, 32>(), array<int, 2>{1, 32});
  auto tM = tensor(shM, extents<int, 32, 32>(), array<int, 2>{1, 32});
  kkAcc.store(tL);
  qkAcc.store(tM);

  const uint sg = tid >> 5, lane = tid & 31u;
  if (sg == 0u) {
    const float g = (lane < live) ? shG[lane] : 0.f;
    const float p = simd_prefix_inclusive_sum(g);
    const float tot = simd_broadcast(p, kGdnB - 1u);
    const float gam = (lane < live) ? pg_exp_clamped(p) : 0.f;
    shPrefix[lane] = p;
    shGamma[lane] = gam;
    gOut[blkHead * kGdnB + lane] = gam;
    gToEndOut[blkHead * kGdnB + lane] = (lane < live) ? pg_exp_clamped(tot - p) : 0.f;
    const float gEnd = live > 0u ? simd_broadcast(gam, live - 1u) : 1.f;
    if (lane == 0u) gEndOut[blkHead] = gEnd;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Scale lower triangles using O(1) prefix log-decay differences.
  for (uint idx = tid; idx < kGdnB * kGdnB; idx += 128u) {
    const uint i = idx >> 5, j = idx & 31u;
    float lVal = 0.f, mVal = 0.f;
    if (i < live && j <= i) {
      const float gji = pg_exp_clamped(shPrefix[i] - shPrefix[j]);
      lVal = (j < i) ? (shBeta[i] * gji * shL[idx]) : 0.f;
      mVal = gji * shM[idx];
    }
    shL[idx] = lVal;
    mOut[blkHead * kGdnB * kGdnB + idx] = mVal;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact fp32 block-triangular inversion (I + L)^-1 via 8x8 -> 16x16 -> 32x32,
  // then U = A @ (beta*V), W = A @ (beta*gamma*K) via half(A) x bfloat(RHS) matmul2d
  // fast path (with exact fp32 simdgroup_float8x8 fallback when |A| > 1024 or non-finite).
  // (shQ and shM are dead after mOut is written -> reuse shM [32x32 float] for A!)
  // Step 1: Invert all four 8x8 diagonal blocks in parallel (1 SG/block, 1 col per lane&7).
  // shM holds A = (I + L)^-1 (initialized to 0 off-diagonal, I + lower inverse on diagonal blocks).
  for (uint idx = tid; idx < kGdnB * kGdnB; idx += 128u) shM[idx] = 0.f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 8u) {
    const uint bOff = sg * 8u;
    const uint col = lane;
    float aCol[8];
    for (uint r = 0; r < 8u; ++r) {
      if (r < col) { aCol[r] = 0.f; continue; }
      if (r == col) { aCol[r] = 1.f; continue; }
      float s = 0.f;
      for (uint k = col; k < r; ++k) s = fma(-shL[(bOff + r) * kGdnB + (bOff + k)], aCol[k], s);
      aCol[r] = s;
    }
    for (uint r = col; r < 8u; ++r) shM[(bOff + r) * kGdnB + (bOff + col)] = aCol[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: Merge 8x8 -> 16x16: T10 = -D1 @ L10 @ D0 (sg 0), T32 = -D3 @ L32 @ D2 (sg 1).
  if (sg < 2u) {
    const uint b0 = sg * 16u, b1 = b0 + 8u;
    simdgroup_float8x8 d0, d1, l10, tmp, res;
    simdgroup_load(d0, shM + b0 * kGdnB + b0, kGdnB);
    simdgroup_load(d1, shM + b1 * kGdnB + b1, kGdnB);
    simdgroup_load(l10, shL + b1 * kGdnB + b0, kGdnB);
    tmp = simdgroup_float8x8(0.f);
    res = simdgroup_float8x8(0.f);
    simdgroup_multiply_accumulate(tmp, d1, l10, tmp);
    simdgroup_multiply_accumulate(res, tmp, d0, res);
    // Negate via tmp = -res using store -> negate? Multiply by -1 in TG after store!
    simdgroup_store(res, shM + b1 * kGdnB + b0, kGdnB);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 128u; idx += 128u) {
    const uint r = idx >> 3, c = idx & 7u;
    shM[(8u + r % 8u + (r / 8u) * 16u) * kGdnB + (c + (r / 8u) * 16u)] *= -1.f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Merge 16x16 -> 32x32: A10 = -A11 @ L10_16 @ A00 (4 SGs compute 4 8x8 tiles of A10!).
  // Use shQ (8 KB) as float scratch shT[32x32] for intermediate T = L10_16 @ A00!
  threadgroup float *shT = (threadgroup float *)shQ;
  {
    const uint tr = (sg >> 1) * 8u, tc = (sg & 1u) * 8u;
    simdgroup_float8x8 acc(0.f);
    for (uint k = 0; k < 16u; k += 8u) {
      simdgroup_float8x8 lBlk, aBlk;
      simdgroup_load(lBlk, shL + (16u + tr) * kGdnB + k, kGdnB);
      simdgroup_load(aBlk, shM + k * kGdnB + tc, kGdnB);
      simdgroup_multiply_accumulate(acc, lBlk, aBlk, acc);
    }
    simdgroup_store(acc, shT + tr * 16u + tc, 16u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const uint tr = (sg >> 1) * 8u, tc = (sg & 1u) * 8u;
    simdgroup_float8x8 acc(0.f);
    for (uint k = 0; k < 16u; k += 8u) {
      simdgroup_float8x8 a11, tBlk;
      simdgroup_load(a11, shM + (16u + tr) * kGdnB + (16u + k), kGdnB);
      simdgroup_load(tBlk, shT + k * 16u + tc, 16u);
      simdgroup_multiply_accumulate(acc, a11, tBlk, acc);
    }
    simdgroup_store(acc, shM + (16u + tr) * kGdnB + tc, kGdnB);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 256u; idx += 128u) {
    const uint r = idx >> 4, c = idx & 15u;
    shM[(16u + r) * kGdnB + c] *= -1.f;
  }
  if (tid == 0u) shOverflow[0] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4: U = A @ (beta * V) and W = A @ (beta * gamma * K), stored as bfloat.
  // Fast path: Metal 4 matmul2d(32, 32, 32) with fp16 A (10-bit mantissa) x bf16 V/K -> fp32 acc.
  // Exact fp32 simdgroup_float8x8 fallback if any |A| > 1024 (or non-finite).
  device bfloat *uDst = uOut + blkHead * kGdnB * kGdnD;
  device bfloat *wDst = wOut + blkHead * kGdnB * kGdnD;
  threadgroup half *shAh = (threadgroup half *)shT;                  // 2 KB (32x32 half)
  threadgroup bfloat *shVbf = (threadgroup bfloat *)(shAh + 1024u);  // 2 KB (32x32 bfloat)
  threadgroup bfloat *shKbf = shVbf + 1024u;                         // 2 KB (32x32 bfloat)
  bool bad = false;
  for (uint idx = tid; idx < kGdnB * kGdnB; idx += 128u) {
    const float v = shM[idx];
    // Compare IEEE 754 magnitude bits directly so Metal fast-math cannot fold NaN/Inf checks.
    if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x44800000u) bad = true;
    shAh[idx] = half(v);
  }
  const bool sgBad = simd_any(bad);
  if (lane == 0u && sgBad) shOverflow[0] = 1u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!shOverflow[0]) {
    constexpr auto desc32 = matmul2d_descriptor(32, 32, 32, false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroups<4>> op32;
    const array<int, 2> st32{1, 32};
    auto tA = tensor(shAh, extents<int, 32, 32>(), st32);
    auto tV = tensor(shVbf, extents<int, 32, 32>(), st32);
    auto tK = tensor(shKbf, extents<int, 32, 32>(), st32);
    auto tOutU = tensor(shL, extents<int, 32, 32>(), st32);
    auto tOutW = tensor(shM, extents<int, 32, 32>(), st32); // shM dead on fast path (we return below)
    for (uint cBase = 0; cBase < kGdnD; cBase += 32u) {
      for (uint p = 0; p < 2u; ++p) {
        const uint idx4 = p * 128u + tid;
        const uint r = idx4 >> 3, c4 = (idx4 & 7u) * 4u;
        if (r < live) {
          const float bi = shBeta[r];
          const float4 vv = bi * float4(*(device const bfloat4 *)(vIn + ulong(first + r) * 4096u + tv * kGdnD + cBase + c4));
          const float4 kv = (bi * shGamma[r]) * float4(*(threadgroup const bfloat4 *)(shK + r * kGdnD + cBase + c4));
          *(threadgroup bfloat4 *)(shVbf + r * 32u + c4) = bfloat4(vv);
          *(threadgroup bfloat4 *)(shKbf + r * 32u + c4) = bfloat4(kv);
        } else {
          *(threadgroup bfloat4 *)(shVbf + r * 32u + c4) = bfloat4(0.0bf);
          *(threadgroup bfloat4 *)(shKbf + r * 32u + c4) = bfloat4(0.0bf);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto uAcc = op32.template get_destination_cooperative_tensor<decltype(tA), decltype(tV), float>();
      auto wAcc = op32.template get_destination_cooperative_tensor<decltype(tA), decltype(tK), float>();
#pragma unroll
      for (ushort i = 0; i < uAcc.get_capacity(); ++i) uAcc[i] = 0.f, wAcc[i] = 0.f;
      op32.run(tA, tV, uAcc);
      op32.run(tA, tK, wAcc);
      uAcc.store(tOutU);
      wAcc.store(tOutW);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint p = 0; p < 2u; ++p) {
        const uint idx4 = p * 128u + tid;
        const uint r = idx4 >> 3, c4 = (idx4 & 7u) * 4u;
        if (r < live) {
          *(device bfloat4 *)(uDst + r * kGdnD + cBase + c4) = bfloat4(*(threadgroup const float4 *)(shL + r * 32u + c4));
          *(device bfloat4 *)(wDst + r * kGdnD + cBase + c4) = bfloat4(*(threadgroup const float4 *)(shM + r * 32u + c4));
        }
      }
      if (cBase + 32u < kGdnD) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  threadgroup float *myOutU = shL + sg * 128u;
  threadgroup float *myOutW = myOutU + 64u;
  for (uint cBase = 0; cBase < kGdnD; cBase += 32u) {
    const uint col = cBase + sg * 8u;
    threadgroup float *myV = shT + sg * 512u;
    threadgroup float *myK = myV + 256u;
    for (uint i = lane; i < 32u * 8u; i += 32u) {
      const uint r = i >> 3, c = i & 7u;
      if (r < live) {
        const float bi = shBeta[r];
        myV[i] = bi * float(vIn[ulong(first + r) * 4096u + tv * kGdnD + col + c]);
        myK[i] = bi * shGamma[r] * float(shK[r * kGdnD + col + c]);
      } else {
        myV[i] = 0.f;
        myK[i] = 0.f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tr = 0; tr < 32u; tr += 8u) {
      simdgroup_float8x8 uAcc(0.f), wAcc(0.f);
      for (uint k = 0; k < 32u; k += 8u) {
        simdgroup_float8x8 aBlk, vBlk, kBlk;
        simdgroup_load(aBlk, shM + tr * kGdnB + k, kGdnB);
        simdgroup_load(vBlk, myV + k * 8u, 8u);
        simdgroup_load(kBlk, myK + k * 8u, 8u);
        simdgroup_multiply_accumulate(uAcc, aBlk, vBlk, uAcc);
        simdgroup_multiply_accumulate(wAcc, aBlk, kBlk, wAcc);
      }
      simdgroup_store(uAcc, myOutU, 8u);
      simdgroup_store(wAcc, myOutW, 8u);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 16u) {
        const uint r = tr + (lane >> 1), c4 = (lane & 1u) * 4u;
        *(device bfloat4 *)(uDst + r * kGdnD + col + c4) = bfloat4(*(threadgroup const float4 *)(myOutU + (lane >> 1) * 8u + c4));
        *(device bfloat4 *)(wDst + r * kGdnD + col + c4) = bfloat4(*(threadgroup const float4 *)(myOutW + (lane >> 1) * 8u + c4));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// 3. Fast matmul2d(32, 64, 32) chunk scan!
//    Grid: (32 value heads, 2) = 64 TGs (64 value rows per TG), Group: (128 = 4 cooperating SGs).
//    State S stays exact fp32 in global memory (loaded/stored per chunk as S_fp32, cast to bfloat for
//    the transient W@S^T and Q@S^T matmul2d reads; delta update accumulates in exact fp32!).
//    TG memory: sS (16 KB bfloat [64][128]) + sA (8 KB bfloat [32][128]) + sTU (4 KB bfloat [32][64]) = 28 KB!
kernel void prefill_gdn_scan_blocks(device float *S [[buffer(0)]], device const bfloat *qIn [[buffer(1)]],
                                    device const bfloat *kIn [[buffer(2)]], device const bfloat *wBuf [[buffer(3)]],
                                    device const bfloat *uBuf [[buffer(4)]], device const float *mBuf [[buffer(5)]],
                                    device const float *gBuf [[buffer(6)]], device const float *gToEndBuf [[buffer(7)]],
                                    device const float *gEndBuf [[buffer(8)]], device bfloat *oOut [[buffer(9)]],
                                    constant PrefillGdnArgs &a [[buffer(10)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  const uint tv = tg.x, h = tv & 15u;
  const uint rowBase = tg.y * 64u;
  device float *sGlobal = S + (ulong(tv) * kGdnD + rowBase) * kGdnD;

  // Hold sBf[64][128] (16 KB) in TG for matmul2d W@S^T and Q@S^T!
  // Total TG: sBf (16 KB) + sA (8 KB) + sTU (4 KB) = 28 KB (fits in 32 KB limit!).
  threadgroup bfloat sBf[64 * kGdnD];
  threadgroup bfloat sA[kGdnB * kGdnD];
  threadgroup bfloat sTU[kGdnB * 64];

  // Load S[64][128] once into exact fp32 registers (16 float4s/thread = 64 floats/thread)!
  float4 sReg[16];
  for (uint p = 0; p < 16u; ++p) {
    const uint idx4 = p * 128u + tid;
    const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
    sReg[p] = *(device const float4 *)(sGlobal + r * kGdnD + c4);
    *(threadgroup bfloat4 *)(sBf + r * kGdnD + c4) = bfloat4(sReg[p]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc32x64 = matmul2d_descriptor(32, 64, 32, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc32x64, execution_simdgroups<4>> op;
  const array<int, 2> stD{1, int(kGdnD)};
  const array<int, 2> st64{1, 64};
  const array<int, 2> st32{1, 32};
  auto sampleA = tensor(sA, extents<int, 32, 32>(), stD);
  auto sampleS = tensor(sBf, extents<int, 32, 64>(), stD);

  for (uint b = 0; b < a.nBlocks; ++b) {
    const uint first = b * kGdnB;
    const uint live = min(kGdnB, a.rows - first);
    const ulong blkHead = ulong(b) * kGdnHv + tv;
    device const bfloat *wB = wBuf + blkHead * kGdnB * kGdnD;
    device const bfloat *uB = uBuf + blkHead * kGdnB * kGdnD;
    device const float *mB = mBuf + blkHead * kGdnB * kGdnB;
    device const float *gB = gBuf + blkHead * kGdnB;
    device const float *gteB = gToEndBuf + blkHead * kGdnB;
    const float gEnd = gEndBuf[blkHead];

    // Step A: Load W[32][128] -> sA (bfloat), compute WS = W @ S^T via matmul2d(32, 64, 32).
    for (uint p = 0; p < 8u; ++p) {
      const uint idx4 = p * 128u + tid;
      const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
      *(threadgroup bfloat4 *)(sA + r * kGdnD + c4) =
          r < live ? *(device const bfloat4 *)(wB + r * kGdnD + c4) : bfloat4(0.0bf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto wsAcc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(sampleS), float>();
#pragma unroll
    for (ushort i = 0; i < wsAcc.get_capacity(); ++i) wsAcc[i] = 0.f;
#pragma unroll
    for (uint k0 = 0; k0 < kGdnD; k0 += 32u) {
      auto wt = tensor(sA + k0, extents<int, 32, 32>(), stD);
      auto st = tensor(sBf + k0, extents<int, 32, 64>(), stD);
      op.run(wt, st, wsAcc);
    }
    // Reuse sA[0..2047] (as float) temporarily to read back wsAcc and form tildeU = U - WS!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *shTmp = (threadgroup float *)sA;
    auto tmpT = tensor(shTmp, extents<int, 64, 32>(), st64);
    wsAcc.store(tmpT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kGdnB * 16u; i += 128u) {
      const uint r = i >> 4, c4 = (i & 15u) * 4u;
      const float4 ws4 = *(threadgroup const float4 *)(shTmp + r * 64u + c4);
      const float4 u4 = r < live ? float4(*(device const bfloat4 *)(uB + r * kGdnD + rowBase + c4)) : float4(0.f);
      *(threadgroup bfloat4 *)(sTU + r * 64u + c4) = r < live ? bfloat4(u4 - ws4) : bfloat4(0.0bf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step B: O = (diag(gamma) * Q) @ S^T + M @ tildeU
    for (uint p = 0; p < 8u; ++p) {
      const uint idx4 = p * 128u + tid;
      const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
      const float4 qv = r < live ? (gB[r] * float4(*(device const bfloat4 *)(qIn + ulong(first + r) * 2048u + h * kGdnD + c4)))
                                 : float4(0.f);
      *(threadgroup bfloat4 *)(sA + r * kGdnD + c4) = bfloat4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto oAcc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(sampleS), float>();
#pragma unroll
    for (ushort i = 0; i < oAcc.get_capacity(); ++i) oAcc[i] = 0.f;
#pragma unroll
    for (uint k0 = 0; k0 < kGdnD; k0 += 32u) {
      auto qt = tensor(sA + k0, extents<int, 32, 32>(), stD);
      auto st = tensor(sBf + k0, extents<int, 32, 64>(), stD);
      op.run(qt, st, oAcc);
    }
    // Load M[32][32] into sA (bfloat) and run M @ tildeU (using transpose_right=false!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kGdnB * 8u; i += 128u) {
      const uint r = i >> 3, c4 = (i & 7u) * 4u;
      *(threadgroup bfloat4 *)(sA + r * 32u + c4) =
          r < live ? bfloat4(*(device const float4 *)(mB + r * kGdnB + c4)) : bfloat4(0.0bf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      constexpr auto descNT = matmul2d_descriptor(32, 64, 32, false, false, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<descNT, execution_simdgroups<4>> opNT;
      auto mt = tensor(sA, extents<int, 32, 32>(), st32);
      auto tut = tensor(sTU, extents<int, 64, 32>(), st64);
      opNT.run(mt, tut, oAcc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    oAcc.store(tmpT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < live * 16u; i += 128u) {
      const uint r = i >> 4, c4 = (i & 15u) * 4u;
      *(device bfloat4 *)(oOut + ulong(first + r) * 4096u + tv * kGdnD + rowBase + c4) =
          bfloat4(*(threadgroup const float4 *)(shTmp + r * 64u + c4));
    }

    // Step C: S = gEnd * S + tildeU^T @ (diag(gammaToEnd) * K)
#pragma unroll
    for (uint p = 0; p < 16u; ++p) sReg[p] *= gEnd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = 0; p < 8u; ++p) {
      const uint idx4 = p * 128u + tid;
      const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
      const float4 kv = r < live ? (gteB[r] * float4(*(device const bfloat4 *)(kIn + ulong(first + r) * 2048u + h * kGdnD + c4)))
                                 : float4(0.f);
      *(threadgroup bfloat4 *)(sA + r * kGdnD + c4) = bfloat4(kv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto descTN = matmul2d_descriptor(64, 64, 32, true, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descTN, execution_simdgroups<4>> opTN;
    for (uint hIdx = 0; hIdx < 2u; ++hIdx) {
      auto tut = tensor(sTU, extents<int, 64, 32>(), st64);
      auto kt = tensor(sA + hIdx * 64u, extents<int, 64, 32>(), stD);
      auto dsAcc = opTN.template get_destination_cooperative_tensor<decltype(tut), decltype(kt), float>();
#pragma unroll
      for (ushort i = 0; i < dsAcc.get_capacity(); ++i) dsAcc[i] = 0.f;
      opTN.run(tut, kt, dsAcc);
      threadgroup float *dsTmp = (threadgroup float *)sBf;
      auto dsT = tensor(dsTmp, extents<int, 64, 64>(), st64);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      dsAcc.store(dsT);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint p = 0; p < 16u; ++p) {
        const uint idx4 = p * 128u + tid;
        const uint r = idx4 >> 5, col4 = (idx4 & 31u);
        if (col4 >= hIdx * 16u && col4 < (hIdx + 1u) * 16u) {
          sReg[p] += *(threadgroup const float4 *)(dsTmp + r * 64u + (col4 - hIdx * 16u) * 4u);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Skip redundant sBf refresh on the final sub-chunk.
    if (b + 1u < a.nBlocks) {
      for (uint p = 0; p < 16u; ++p) {
        const uint idx4 = p * 128u + tid;
        const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
        *(threadgroup bfloat4 *)(sBf + r * kGdnD + c4) = bfloat4(sReg[p]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  // Write exact fp32 S back to global memory ONCE!
  for (uint p = 0; p < 16u; ++p) {
    const uint idx4 = p * 128u + tid;
    const uint r = idx4 >> 5, c4 = (idx4 & 31u) * 4u;
    *(device float4 *)(sGlobal + r * kGdnD + c4) = sReg[p];
  }
}

// 4. Gated RMSNorm per (row, value head tv) -> hOutBf [rows][4096].
// Grid: (rows, 32), group: (32).
kernel void prefill_gdn_norm_gate(device const bfloat *oIn [[buffer(0)]], device const bfloat *P [[buffer(1)]],
                                  device const float *ssmNorm [[buffer(2)]], device bfloat *hOutBf [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off)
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
