// Chunked causal prefill attention over existing INT8 KV cache layout (<=2048 ctx; QSA hooks in after longctx lands).
//
// Round 2: Uses Metal 4 matmul2d(16, 32, 16) scoring 2 query rows x 8 GQA query heads = 16 rows
// against 32 INT8 K/V tokens simultaneously! Exact INT8->half cast (all integers in [-127, 127] are exact in half),
// fp32 online softmax accumulation, bf16(p * vScale) * V_int8, and sigmoid output gate -> gOutBf.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "prefill_args.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint kAttnHeadDim = 256u;
constant constexpr uint kAttnQHeads = 16u;
constant constexpr uint kAttnKvHeads = 2u;
constant constexpr uint kAttnGqa = 8u;
constant constexpr float kAttnEps = 1e-6f;
constant constexpr float kAttnScale = 0.0625f; // 1 / sqrt(256)
constant constexpr float kAttnLog2e = 1.44269504089f;

inline float pa_sigm(float x) { return 1.f / (1.f + fast::exp2(-kAttnLog2e * x)); }

inline ushort2 pa_lane_xy(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                 ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

// Prepare Q (post-norm, post-RoPE -> qOutBf) and write INT8 K (post-norm, post-RoPE) + raw INT8 V at pos0 + row.
// Grid: (rows, 18), group: (32).
kernel void prefill_attn_prepare(device const bfloat *Q [[buffer(0)]], device const bfloat *K [[buffer(1)]],
                                 device const bfloat *V [[buffer(2)]], device const float *qNorm [[buffer(3)]],
                                 device const float *kNorm [[buffer(4)]], device const float *invFreq [[buffer(5)]],
                                 device bfloat *qOut [[buffer(6)]], device char *kCodes [[buffer(7)]],
                                 device float *kScales [[buffer(8)]], device char *vCodes [[buffer(9)]],
                                 device float *vScales [[buffer(10)]], constant PrefillAttnArgs &a [[buffer(11)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, head = tg.y;
  const uint pos = a.pos0 + r;
  const bool isQ = head < kAttnQHeads;
  device const bfloat *src = isQ ? (Q + ulong(r) * 8192u + head * 512u)
                                 : (K + ulong(r) * 512u + (head - kAttnQHeads) * kAttnHeadDim);
  device const float *w = isQ ? qNorm : kNorm;
  float x[8];
  float ss = 0.f;
  for (uint j = 0; j < 8u; ++j) {
    x[j] = float(src[32u * j + lane]);
    ss += x[j] * x[j];
  }
  const float inv = rsqrt(simd_sum(ss) / 256.f + kAttnEps);
  float nrm[8];
  for (uint j = 0; j < 8u; ++j) nrm[j] = float(bfloat((x[j] * inv) * w[32u * j + lane]));
  const float ang = float(pos) * invFreq[lane];
  const float cs = fast::cos(ang), sn = fast::sin(ang);
  float out[8];
  out[0] = float(bfloat(nrm[0] * cs - nrm[1] * sn));
  out[1] = float(bfloat(nrm[1] * cs + nrm[0] * sn));
  for (uint j = 2u; j < 8u; ++j) out[j] = nrm[j];
  if (isQ) {
    for (uint j = 0; j < 8u; ++j) qOut[ulong(r) * 4096u + head * kAttnHeadDim + 32u * j + lane] = bfloat(out[j]);
    return;
  }
  const uint kh = head - kAttnQHeads;
  const ulong slot = ulong(pos) * kAttnKvHeads + kh;
  float mx = 0.f;
  for (uint j = 0; j < 8u; ++j) mx = max(mx, fabs(out[j]));
  mx = simd_max(mx);
  for (uint j = 0; j < 8u; ++j)
    kCodes[slot * kAttnHeadDim + 32u * j + lane] =
        char(mx == 0.f ? 0.f : clamp(rint(out[j] * 127.f / mx), -127.f, 127.f));
  if (lane == 0u) kScales[slot] = mx == 0.f ? 0.f : mx / 127.f;

  device const bfloat *vs = V + ulong(r) * 512u + kh * kAttnHeadDim;
  float vv[8], vm = 0.f;
  for (uint j = 0; j < 8u; ++j) {
    vv[j] = float(vs[32u * j + lane]);
    vm = max(vm, fabs(vv[j]));
  }
  vm = simd_max(vm);
  for (uint j = 0; j < 8u; ++j)
    vCodes[slot * kAttnHeadDim + 32u * j + lane] =
        char(vm == 0.f ? 0.f : clamp(rint(vv[j] * 127.f / vm), -127.f, 127.f));
  if (lane == 0u) vScales[slot] = vm == 0.f ? 0.f : vm / 127.f;
}

// Fast matmul2d(16, 32, 16) causal GQA-8 attention!
// Grid: (ceil(rows / 2), 2 kvHeads, 2 dimHalves), group: (32 = 1 SG handling 2 rows x 8 Q heads = 16 query rows!).
// Splitting the 256 head dims across 2 dimHalves cuts oAcc from 128 to 64 floats/lane (eliminating register spill!).
kernel void prefill_attn_causal(device const bfloat *qIn [[buffer(0)]], device const bfloat *Qraw [[buffer(1)]],
                                device const char *kCodes [[buffer(2)]], device const float *kScales [[buffer(3)]],
                                device const char *vCodes [[buffer(4)]], device const float *vScales [[buffer(5)]],
                                device bfloat *gOutBf [[buffer(6)]], constant PrefillAttnArgs &a [[buffer(7)]],
                                uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint rBase = tg.x * 2u;
  if (rBase >= a.maxRows) return;
  const uint kh = tg.y;
  const uint dHalf = tg.z; // 0: dims 0..127, 1: dims 128..255
  const uint dStart = dHalf * 128u;
  const uint nRows = min(2u, a.maxRows - rBase);
  const uint maxPos = a.pos0 + rBase + nRows - 1u;
  const ushort2 xy = pa_lane_xy(ushort(lane)); // x in {0,4,8,12}, y in 0..7

  // Map 16 query rows: qRow = (rLocal * 8 + gqa) where rLocal = qRow >> 3, gqa = qRow & 7.
  const uint r0Local = 0u;
  const uint r1Local = nRows > 1u ? 1u : 0u;
  const uint qh0 = kh * kAttnGqa + xy.y;
  const uint pos0 = a.pos0 + rBase + r0Local;
  const uint pos1 = a.pos0 + rBase + r1Local;
  device const bfloat *qPtr0 = qIn + ulong(rBase + r0Local) * 4096u + qh0 * kAttnHeadDim;
  device const bfloat *qPtr1 = qIn + ulong(rBase + r1Local) * 4096u + qh0 * kAttnHeadDim;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto qLeft = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto kRight = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto pLeft = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto vRight = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto scAcc = op.template get_destination_cooperative_tensor<decltype(qLeft), decltype(kRight), float>();
  auto oSample = op.template get_destination_cooperative_tensor<decltype(pLeft), decltype(vRight), float>();

  // Output accumulator: 8 tiles of (16, 32) = 256 dims! Each lane holds 8 * 16 = 128 floats (wait: OK? Or use 2 passes?).
  // Better: 16x16 tiles? No, half the dims = 128 floats/lane fits! Actually 2 half-head passes (0..127 and 128..255)
  // keeps register count super low -> 4 tiles = 64 floats/lane, huge occupancy!
  // Let's keep all 256 dims in TG? No, 128 floats/lane is fine if we check, OR 4 tiles of 32 = 128 dims x 2?
  // Actually let's use 4 tiles x 2? No, 8 tiles = 128 floats + 16 scAcc = 144 floats (may spill slightly).
  // Two passes? Even better: **grid = (ceil(rows/2), 2 kvHeads, 2 dimHalves)**! Wait: then K is read 2x (still L1/L2 cached!)
  // and each SG holds ONLY 4 tiles of 32 = 64 floats/lane -> ZERO spilling, peak occupancy!
  float oAcc[4][16];
#pragma unroll
  for (uint d = 0; d < 4u; ++d)
#pragma unroll
    for (uint e = 0; e < 16u; ++e) oAcc[d][e] = 0.f;

  // Running online softmax state per query row owned by this lane (y and y+8).
  float m0 = -INFINITY, l0 = 0.f;
  float m1 = -INFINITY, l1 = 0.f;

  for (uint base = 0; base <= maxPos; base += 32u) {
    const uint nTok = min(32u, maxPos - base + 1u);
#pragma unroll
    for (uint e = 0; e < 16u; ++e) scAcc[e] = 0.f;

    // Score Q[16, 256] x K[32, 256]^T in 16 steps of K=16.
    for (uint kk = 0; kk < kAttnHeadDim; kk += 16u) {
      const bfloat4 qb0 = *(device const bfloat4 *)(qPtr0 + kk + xy.x);
      const bfloat4 qb1 = *(device const bfloat4 *)(qPtr1 + kk + xy.x);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) {
        qLeft[i] = qb0[i];
        qLeft[4u + i] = qb1[i];
      }
      // Right operand B[K=16, N=32] (transpose_right=true): lane owns K=xy.x..xy.x+3 for token xy.y + 8*j.
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) {
        const uint tLoc = xy.y + 8u * j;
        const uint tGlob = base + min(tLoc, nTok - 1u);
        const char4 kv = tLoc < nTok ? *(device const char4 *)(kCodes + (ulong(tGlob) * kAttnKvHeads + kh) * kAttnHeadDim + kk + xy.x)
                                     : char4(0);
#pragma unroll
        for (ushort i = 0; i < 4u; ++i) kRight[4u * j + i] = half(kv[i]);
      }
      op.run(qLeft, kRight, scAcc);
    }

    // Apply key scales + 1/sqrt(256) + causal mask.
    // scAcc ownership for matmul2d(16, 32, 16):
    //   [0..3]:   row y,     toks x..x+3
    //   [4..7]:   row y+8,   toks x..x+3
    //   [8..11]:  row y,     toks x+16..x+19
    //   [12..15]: row y+8,   toks x+16..x+19
    float ksLo[4], ksHi[4], vsLo[4], vsHi[4];
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint tLo = xy.x + i, tHi = xy.x + 16u + i;
      const ulong sLo = ulong(base + min(tLo, nTok - 1u)) * kAttnKvHeads + kh;
      const ulong sHi = ulong(base + min(tHi, nTok - 1u)) * kAttnKvHeads + kh;
      ksLo[i] = tLo < nTok ? (kScales[sLo] * kAttnScale) : 0.f;
      ksHi[i] = tHi < nTok ? (kScales[sHi] * kAttnScale) : 0.f;
      vsLo[i] = tLo < nTok ? vScales[sLo] : 0.f;
      vsHi[i] = tHi < nTok ? vScales[sHi] : 0.f;
    }

    float max0 = -INFINITY, max1 = -INFINITY;
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint tLo = base + xy.x + i, tHi = base + xy.x + 16u + i;
      scAcc[i]      = (xy.x + i < nTok && tLo <= pos0)       ? (scAcc[i]      * ksLo[i]) : -INFINITY;
      scAcc[8u + i] = (xy.x + 16u + i < nTok && tHi <= pos0) ? (scAcc[8u + i] * ksHi[i]) : -INFINITY;
      scAcc[4u + i] = (xy.x + i < nTok && tLo <= pos1)       ? (scAcc[4u + i] * ksLo[i]) : -INFINITY;
      scAcc[12u + i]= (xy.x + 16u + i < nTok && tHi <= pos1) ? (scAcc[12u + i]* ksHi[i]) : -INFINITY;
      max0 = max(max0, max(scAcc[i], scAcc[8u + i]));
      max1 = max(max1, max(scAcc[4u + i], scAcc[12u + i]));
    }
    // Row max across the 4 lanes sharing row y (lanes with same (lane>>1)&3 and (lane>>4)&1 -> xor 1 and xor 8!).
    max0 = max(max0, simd_shuffle_xor(max0, 1));
    max0 = max(max0, simd_shuffle_xor(max0, 8));
    max1 = max(max1, simd_shuffle_xor(max1, 1));
    max1 = max(max1, simd_shuffle_xor(max1, 8));

    const float m0New = max(m0, max0);
    const float m1New = max(m1, max1);
    const float r0 = (m0 == -INFINITY || m0New == m0) ? 1.f : fast::exp(m0 - m0New);
    const float r1 = (m1 == -INFINITY || m1New == m1) ? 1.f : fast::exp(m1 - m1New);

    float l0t = 0.f, l1t = 0.f;
    bfloat pLo0[4], pHi0[4], pLo1[4], pHi1[4];
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const float e0a = scAcc[i] == -INFINITY       ? 0.f : fast::exp(scAcc[i] - m0New);
      const float e0b = scAcc[8u + i] == -INFINITY  ? 0.f : fast::exp(scAcc[8u + i] - m0New);
      const float e1a = scAcc[4u + i] == -INFINITY  ? 0.f : fast::exp(scAcc[4u + i] - m1New);
      const float e1b = scAcc[12u + i] == -INFINITY ? 0.f : fast::exp(scAcc[12u + i] - m1New);
      l0t += e0a + e0b;
      l1t += e1a + e1b;
      pLo0[i] = bfloat(e0a * vsLo[i]);
      pHi0[i] = bfloat(e0b * vsHi[i]);
      pLo1[i] = bfloat(e1a * vsLo[i]);
      pHi1[i] = bfloat(e1b * vsHi[i]);
    }
    l0t += simd_shuffle_xor(l0t, 1);
    l0t += simd_shuffle_xor(l0t, 8);
    l1t += simd_shuffle_xor(l1t, 1);
    l1t += simd_shuffle_xor(l1t, 8);
    l0 = l0 * r0 + l0t;
    l1 = l1 * r1 + l1t;
    m0 = m0New;
    m1 = m1New;

    // Rescale existing O accumulators.
    if (r0 != 1.f || r1 != 1.f) {
#pragma unroll
      for (uint d = 0; d < 4u; ++d) {
#pragma unroll
        for (uint i = 0; i < 4u; ++i) {
          oAcc[d][i] *= r0;
          oAcc[d][8u + i] *= r0;
          oAcc[d][4u + i] *= r1;
          oAcc[d][12u + i] *= r1;
        }
      }
    }

    // Accumulate P[16, 32] x V[32, 128] in 2 K-steps of 16 (tokens 0..15 and 16..31).
    for (uint tk = 0; tk < 2u; ++tk) {
      const uint tBase = tk * 16u;
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) {
        pLeft[i] = tk == 0u ? pLo0[i] : pHi0[i];
        pLeft[4u + i] = tk == 0u ? pLo1[i] : pHi1[i];
      }
      for (uint d = 0; d < 4u; ++d) {
#pragma unroll
        for (ushort j = 0; j < 4u; ++j) {
          const uint dim = dStart + d * 32u + xy.y + 8u * j;
#pragma unroll
          for (ushort i = 0; i < 4u; ++i) {
            const uint tLoc = tBase + xy.x + i;
            const char v = tLoc < nTok ? vCodes[(ulong(base + tLoc) * kAttnKvHeads + kh) * kAttnHeadDim + dim] : char(0);
            vRight[4u * j + i] = half(v);
          }
        }
#pragma unroll
        for (ushort e = 0; e < 16u; ++e) oSample[e] = oAcc[d][e];
        op.run(pLeft, vRight, oSample);
#pragma unroll
        for (ushort e = 0; e < 16u; ++e) oAcc[d][e] = float(oSample[e]);
      }
    }
  }

  // Normalize, apply sigmoid(gate), write gOutBf [rows][4096].
  const float invL0 = 1.f / l0;
  const float invL1 = 1.f / l1;
  device const bfloat *gate0 = Qraw + ulong(rBase + r0Local) * 8192u + qh0 * 512u + kAttnHeadDim;
  device bfloat *dst0 = gOutBf + ulong(rBase + r0Local) * 4096u + qh0 * kAttnHeadDim;
  device const bfloat *gate1 = Qraw + ulong(rBase + r1Local) * 8192u + qh0 * 512u + kAttnHeadDim;
  device bfloat *dst1 = gOutBf + ulong(rBase + r1Local) * 4096u + qh0 * kAttnHeadDim;
  for (uint d = 0; d < 4u; ++d) {
    const uint c0 = dStart + d * 32u + xy.x, c1 = c0 + 16u;
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const float o0a = float(bfloat(oAcc[d][i] * invL0));
      const float o0b = float(bfloat(oAcc[d][8u + i] * invL0));
      dst0[c0 + i] = bfloat(o0a * pa_sigm(float(gate0[c0 + i])));
      dst0[c1 + i] = bfloat(o0b * pa_sigm(float(gate0[c1 + i])));
      if (nRows > 1u) {
        const float o1a = float(bfloat(oAcc[d][4u + i] * invL1));
        const float o1b = float(bfloat(oAcc[d][12u + i] * invL1));
        dst1[c0 + i] = bfloat(o1a * pa_sigm(float(gate1[c0 + i])));
        dst1[c1 + i] = bfloat(o1b * pa_sigm(float(gate1[c1 + i])));
      }
    }
  }
}

// Sparse QSA attention on matmul2d(16, 32, 16) for rows with pos >= 2051 (complete > 512).
// Grid: (rows - sparse0, 2 kvHeads), Group: (32 = 1 SG handling 8 GQA query heads in rows 0..7).
// Attends exact 512 selected complete blocks (64 tiles x 32 tokens) + open partial block (0..3 tokens).
kernel void prefill_attn_sparse(device const bfloat *qIn [[buffer(0)]], device const bfloat *Qraw [[buffer(1)]],
                                device const char *kCodes [[buffer(2)]], device const float *kScales [[buffer(3)]],
                                device const char *vCodes [[buffer(4)]], device const float *vScales [[buffer(5)]],
                                device const uint *selected [[buffer(6)]], device bfloat *gOutBf [[buffer(7)]],
                                constant PrefillAttnArgs &a [[buffer(8)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = a.sparse0 + tg.x;
  if (r >= a.rows) return;
  const uint kh = tg.y;
  const uint pos = a.pos0 + r;
  const uint complete = (pos + 1u) >> 2;
  const uint partialLen = (pos + 1u) & 3u;
  const ushort2 xy = pa_lane_xy(ushort(lane)); // x in {0,4,8,12}, y in 0..7
  const uint qh = kh * kAttnGqa + xy.y;
  device const bfloat *qPtr = qIn + ulong(r) * 4096u + qh * kAttnHeadDim;
  device const uint *selRow = selected + ulong(r) * 512u;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto qLeft = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto kRight = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto pLeft = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto vRight = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto scAcc = op.template get_destination_cooperative_tensor<decltype(qLeft), decltype(kRight), float>();
  auto oSample = op.template get_destination_cooperative_tensor<decltype(pLeft), decltype(vRight), float>();

  float oAcc[8][16];
#pragma unroll
  for (uint d = 0; d < 8u; ++d)
#pragma unroll
    for (uint e = 0; e < 16u; ++e) oAcc[d][e] = 0.f;

  float m = -INFINITY, l = 0.f;
  const uint nTiles = 64u + (partialLen > 0u ? 1u : 0u);

  for (uint tile = 0; tile < nTiles; ++tile) {
    const bool isPartial = (tile == 64u);
    const uint nTok = isPartial ? partialLen : 32u;
    const uint bBase = tile * 8u;
    // Zero private-array spill: derive token indices directly from selRow on demand!
    const auto tokAt = [&](uint tLoc) -> uint {
      if (isPartial) return complete * 4u + min(tLoc, partialLen - 1u);
      return selRow[bBase + (tLoc >> 2)] * 4u + (tLoc & 3u);
    };
    uint tTokY[4];
#pragma unroll
    for (ushort j = 0; j < 4u; ++j) {
      const uint tLoc = xy.y + 8u * j;
      tTokY[j] = tLoc < nTok ? tokAt(tLoc) : 0u;
    }

#pragma unroll
    for (uint e = 0; e < 16u; ++e) scAcc[e] = 0.f;

    for (uint kk = 0; kk < kAttnHeadDim; kk += 16u) {
      const bfloat4 qb = *(device const bfloat4 *)(qPtr + kk + xy.x);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) qLeft[i] = qb[i], qLeft[4u + i] = 0.0bf;
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) {
        const uint tLoc = xy.y + 8u * j;
        const char4 kv = tLoc < nTok ? *(device const char4 *)(kCodes + (ulong(tTokY[j]) * kAttnKvHeads + kh) * kAttnHeadDim + kk + xy.x)
                                     : char4(0);
#pragma unroll
        for (ushort i = 0; i < 4u; ++i) kRight[4u * j + i] = half(kv[i]);
      }
      op.run(qLeft, kRight, scAcc);
    }

    float ksLo[4], ksHi[4], vsLo[4], vsHi[4];
    float tmax = -INFINITY;
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const uint tLo = xy.x + i, tHi = xy.x + 16u + i;
      const ulong sLo = tLo < nTok ? (ulong(tokAt(tLo)) * kAttnKvHeads + kh) : 0ul;
      const ulong sHi = tHi < nTok ? (ulong(tokAt(tHi)) * kAttnKvHeads + kh) : 0ul;
      ksLo[i] = tLo < nTok ? (kScales[sLo] * kAttnScale) : 0.f;
      ksHi[i] = tHi < nTok ? (kScales[sHi] * kAttnScale) : 0.f;
      vsLo[i] = tLo < nTok ? vScales[sLo] : 0.f;
      vsHi[i] = tHi < nTok ? vScales[sHi] : 0.f;
      scAcc[i]      = tLo < nTok ? (scAcc[i]      * ksLo[i]) : -INFINITY;
      scAcc[8u + i] = tHi < nTok ? (scAcc[8u + i] * ksHi[i]) : -INFINITY;
      tmax = max(tmax, max(scAcc[i], scAcc[8u + i]));
    }
    tmax = max(tmax, simd_shuffle_xor(tmax, 1));
    tmax = max(tmax, simd_shuffle_xor(tmax, 8));
    const float mNew = max(m, tmax);
    const float rs = (m == -INFINITY || mNew == m) ? 1.f : fast::exp(m - mNew);

    float lt = 0.f;
    bfloat pLo[4], pHi[4];
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const float ea = scAcc[i] == -INFINITY ? 0.f : fast::exp(scAcc[i] - mNew);
      const float eb = scAcc[8u + i] == -INFINITY ? 0.f : fast::exp(scAcc[8u + i] - mNew);
      lt += ea + eb;
      pLo[i] = bfloat(ea * vsLo[i]);
      pHi[i] = bfloat(eb * vsHi[i]);
    }
    lt += simd_shuffle_xor(lt, 1);
    lt += simd_shuffle_xor(lt, 8);
    l = l * rs + lt;
    m = mNew;

    if (rs != 1.f) {
#pragma unroll
      for (uint d = 0; d < 8u; ++d)
#pragma unroll
        for (uint i = 0; i < 4u; ++i) oAcc[d][i] *= rs, oAcc[d][8u + i] *= rs;
    }

    for (uint tk = 0; tk < 2u; ++tk) {
      if (isPartial && tk == 1u) break;
      const uint tBase = tk * 16u;
      uint vTok[4];
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) {
        const uint tLoc = tBase + xy.x + i;
        vTok[i] = tLoc < nTok ? tokAt(tLoc) : 0u;
        pLeft[i] = tk == 0u ? pLo[i] : pHi[i];
        pLeft[4u + i] = 0.0bf;
      }
      for (uint d = 0; d < 8u; ++d) {
#pragma unroll
        for (ushort j = 0; j < 4u; ++j) {
          const uint dim = d * 32u + xy.y + 8u * j;
#pragma unroll
          for (ushort i = 0; i < 4u; ++i) {
            const uint tLoc = tBase + xy.x + i;
            const char v = tLoc < nTok ? vCodes[(ulong(vTok[i]) * kAttnKvHeads + kh) * kAttnHeadDim + dim] : char(0);
            vRight[4u * j + i] = half(v);
          }
        }
#pragma unroll
        for (ushort e = 0; e < 16u; ++e) oSample[e] = oAcc[d][e];
        op.run(pLeft, vRight, oSample);
#pragma unroll
        for (ushort e = 0; e < 16u; ++e) oAcc[d][e] = float(oSample[e]);
      }
    }
  }

  const float invL = 1.f / l;
  device const bfloat *gate = Qraw + ulong(r) * 8192u + qh * 512u + kAttnHeadDim;
  device bfloat *dst = gOutBf + ulong(r) * 4096u + qh * kAttnHeadDim;
  for (uint d = 0; d < 8u; ++d) {
    const uint c0 = d * 32u + xy.x, c1 = c0 + 16u;
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      const float oa = float(bfloat(oAcc[d][i] * invL));
      const float ob = float(bfloat(oAcc[d][8u + i] * invL));
      dst[c0 + i] = bfloat(oa * pa_sigm(float(gate[c0 + i])));
      dst[c1 + i] = bfloat(ob * pa_sigm(float(gate[c1 + i])));
    }
  }
}
