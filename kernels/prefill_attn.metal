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
    const uint kh = head / kAttnGqa;
    const uint qg = head & 7u;
    device bfloat *qDst = qOut + (ulong(kh) * (a.rows + 6u) + ulong(r + 3u)) * 2048u + qg * kAttnHeadDim;
    for (uint j = 0; j < 8u; ++j) qDst[32u * j + lane] = bfloat(out[j]);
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
  const uint pos0 = a.pos0 + rBase + r0Local;
  const uint pos1 = a.pos0 + rBase + r1Local;
  const ulong qKhBase = ulong(kh) * (a.rows + 6u) * 2048u;
  device const bfloat *qPtr0 = qIn + qKhBase + ulong(rBase + r0Local + 3u) * 2048u + xy.y * kAttnHeadDim;
  device const bfloat *qPtr1 = qIn + qKhBase + ulong(rBase + r1Local + 3u) * 2048u + xy.y * kAttnHeadDim;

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
  const uint qh0 = kh * kAttnGqa + xy.y;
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

template <class T>
__attribute__((always_inline)) inline void pa_i8_put(thread T &ct, int base, uint word) {
  const char4 b = as_type<char4>(word);
  *reinterpret_cast<thread char2 *>(&ct[base]) = b.xy;
  *reinterpret_cast<thread char2 *>(&ct[base + 2]) = b.zw;
}

// INT8-query TG-staged causal attention: 4 query rows x 8 GQA heads (M=32), 8 SGs (256 threads).
// Each outer step processes Tokens=128 contiguous causal keys:
//   - QK: each SG scores its own 16 keys with int8xint8->int32 matmul2d(32,16,32) (zero cross-SG reduction!)
// INT8-query TG-staged causal attention: 4 query rows x 8 GQA heads (M=32), 8 SGs (256 threads).
// Total TG memory: 27.1 KiB (q 8 KiB + V stage 8 KiB + half weights 8 KiB + scalars ~3.1 KiB).
// Each outer step processes Tokens=128 contiguous causal keys:
//   - QK: ALL 8 SGs score 16 keys each directly from L2-cached kCodes using int8xint8->int32 matmul2d(32,16,32).
//   - Online softmax: computed directly in-register with 8-SG max/sum reduction (zero scratch.scores!).
//   - PV: ALL 8 SGs update 32 output dims each with halfxint8->float matmul2d(32,32,32) over uint4-staged V.
// Grid: (ceil(maxRows/4), 2 kvHeads), Group: (256).
kernel void prefill_attn_causal_q8q(device const char *qCodes [[buffer(0)]], device const float *qScales [[buffer(1)]],
                                    device const bfloat *Qraw [[buffer(2)]], device const char *kCodes [[buffer(3)]],
                                    device const float *kScales [[buffer(4)]], device const char *vCodes [[buffer(5)]],
                                    device const float *vScales [[buffer(6)]], device bfloat *gOutBf [[buffer(7)]],
                                    constant PrefillAttnArgs &a [[buffer(8)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort M = 32u, D = 256u, Slice = 32u, Tokens = 128u, StageTokens = 32u;
  struct Scratch {
    int8_t q[M * D];               // 8 KiB
    int8_t stage[StageTokens * D]; // 8 KiB (V stage)
    bfloat weights[M * Tokens];  // 8 KiB
    float maxes[M];              // 128 B
    float sums[M];               // 128 B
    float scales[M];             // 128 B
    float reduced[8u * M];       // 1 KiB (max / rescale)
    float sumRed[8u * M];        // 1 KiB (sum)
    float kSc[Tokens];           // 512 B
    float vSc[Tokens];           // 512 B
  };
  threadgroup Scratch scratch;
  const uint rBase = tg.x * 4u;
  if (rBase >= a.maxRows) return;
  const uint kh = tg.y;
  const uint nRows = min(4u, a.maxRows - rBase);
  const uint endPos = a.pos0 + rBase + nRows;
  const ulong qKhBase = ulong(kh) * (a.rows + 6u);

  {
    const uint row = tid >> 3;
    const uint part = tid & 7u;
    const uint lr = row >> 3;
    const uint qg = row & 7u;
    const uint rLoc = rBase + min(lr, nRows - 1u);
    const ulong qRow = qKhBase + ulong(rLoc + 3u);
    threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(scratch.q + row * D) + part * 2u;
    if (lr < nRows) {
      device const uint4 *src =
          reinterpret_cast<device const uint4 *>(qCodes + qRow * 2048u + qg * D) + part * 2u;
      dst[0] = src[0];
      dst[1] = src[1];
    } else {
      dst[0] = uint4(0u);
      dst[1] = uint4(0u);
    }
    if (tid < M) {
      const uint lr2 = tid >> 3;
      const uint qg2 = tid & 7u;
      const uint rLoc2 = rBase + min(lr2, nRows - 1u);
      scratch.scales[tid] = lr2 < nRows ? (qScales[(qKhBase + ulong(rLoc2 + 3u)) * 8u + qg2] * kAttnScale) : 0.f;
      scratch.maxes[tid] = -INFINITY;
      scratch.sums[tid] = 0.f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qkDesc = matmul2d_descriptor(M, 16, Slice, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pvDesc = matmul2d_descriptor(M, 32, StageTokens, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroup> qk;
  matmul2d<pvDesc, execution_simdgroup> pv;
  const auto qSlice = [&](ushort dim) __attribute__((always_inline)) {
    return tensor(scratch.q + dim, extents<int, Slice, M>(), array<int, 2>{1, D});
  };
  const auto wSlice = [&](ushort st) __attribute__((always_inline)) {
    return tensor(scratch.weights + st * StageTokens, extents<int, StageTokens, M>(), array<int, 2>{1, Tokens});
  };
  auto vSlice = tensor(scratch.stage + sg * 32u, extents<int, 32, StageTokens>(), array<int, 2>{1, D});
  auto running = pv.template get_destination_cooperative_tensor<decltype(wSlice(0)), decltype(vSlice), float>();
#pragma unroll
  for (ushort e = 0; e < M; ++e) running[e] = 0.f;

  const auto stageV = [&](uint tokStart) __attribute__((always_inline)) {
    const uint row = tid >> 3;
    const uint piece = tid & 7u;
    const uint gTok = tokStart + row;
    threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(scratch.stage + row * D) + piece * 2u;
    if (gTok < endPos) {
      device const uint4 *src =
          reinterpret_cast<device const uint4 *>(vCodes + (ulong(gTok) * kAttnKvHeads + kh) * D) + piece * 2u;
      dst[0] = src[0];
      dst[1] = src[1];
    } else {
      dst[0] = uint4(0u);
      dst[1] = uint4(0u);
    }
  };

  const ushort2 xy = pa_lane_xy(ushort(lane));
  const ushort x = xy.x, y = xy.y;

  for (uint base = 0u; base < endPos; base += Tokens) {
    if (tid < Tokens) {
      const uint gTok = base + tid;
      scratch.kSc[tid] = gTok < endPos ? kScales[ulong(gTok) * kAttnKvHeads + kh] : 0.f;
      scratch.vSc[tid] = gTok < endPos ? vScales[ulong(gTok) * kAttnKvHeads + kh] : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tok0 = base + sg * 16u;
    auto kSample = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto scAcc = qk.template get_destination_cooperative_tensor<decltype(qSlice(0)), decltype(kSample), int32_t>();
#pragma unroll
    for (ushort e = 0u; e < 16u; ++e) scAcc[e] = 0;
    if (tok0 < endPos) {
      const uint gNear = tok0 + y;
      const uint gFar = gNear + 8u;
      const bool okNear = gNear < endPos;
      const bool okFar = gFar < endPos;
      const ulong bNear = (ulong(gNear) * kAttnKvHeads + kh) * D;
      const ulong bFar = (ulong(gFar) * kAttnKvHeads + kh) * D;
#pragma unroll
      for (ushort dim = 0u; dim < D; dim += Slice) {
        auto keys = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        const uint c0 = dim + x, c1 = c0 + 16u;
        pa_i8_put(keys, 0, okNear ? *reinterpret_cast<device const uint *>(kCodes + bNear + c0) : 0u);
        pa_i8_put(keys, 4, okFar  ? *reinterpret_cast<device const uint *>(kCodes + bFar + c0)  : 0u);
        pa_i8_put(keys, 8, okNear ? *reinterpret_cast<device const uint *>(kCodes + bNear + c1) : 0u);
        pa_i8_put(keys, 12, okFar ? *reinterpret_cast<device const uint *>(kCodes + bFar + c1)  : 0u);
        auto qs = qSlice(dim);
        qk.run(qs, keys, scAcc);
      }
    }

    float fsc[16];
    float rMax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
      const auto idx = scAcc.get_multidimensional_index(e);
      const uint row = idx[1];
      const uint tLoc = sg * 16u + idx[0];
      const uint gTok = base + tLoc;
      const uint pos = a.pos0 + rBase + (row >> 3);
      const float v = (gTok < endPos && gTok <= pos)
                          ? (float(scAcc[e]) * scratch.scales[row] * scratch.kSc[tLoc])
                          : -INFINITY;
      fsc[e] = v;
      rMax[row >> 3] = max(rMax[row >> 3], v);
    }
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      float mx = max(rMax[s], simd_shuffle_xor(rMax[s], 1));
      mx = max(mx, simd_shuffle_xor(mx, 8));
      if ((lane & 9u) == 0u) scratch.reduced[sg * M + y + s * 8u] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < M) {
      float mx = scratch.reduced[tid];
#pragma unroll
      for (uint gIdx = 1u; gIdx < 8u; ++gIdx) mx = max(mx, scratch.reduced[gIdx * M + tid]);
      const float oldMax = scratch.maxes[tid];
      const float nm = max(oldMax, mx);
      const float rs = (oldMax == -INFINITY || nm == oldMax) ? 1.f : fast::exp(oldMax - nm);
      scratch.maxes[tid] = nm;
      scratch.sums[tid] *= rs;
      scratch.reduced[tid] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float newMaxArr[4];
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) newMaxArr[s] = scratch.maxes[y + s * 8u];
    float rSum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (ushort e = 0u; e < 16u; ++e) {
      const auto idx = scAcc.get_multidimensional_index(e);
      const uint row = idx[1];
      const uint slot = row >> 3;
      const uint tLoc = sg * 16u + idx[0];
      const float w = fsc[e] == -INFINITY ? 0.f : fast::exp(fsc[e] - newMaxArr[slot]);
      rSum[slot] += w;
      scratch.weights[row * Tokens + tLoc] = bfloat(w * scratch.vSc[tLoc]);
    }
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      float sm = rSum[s] + simd_shuffle_xor(rSum[s], 1);
      sm += simd_shuffle_xor(sm, 8);
      if ((lane & 9u) == 0u) scratch.sumRed[sg * M + y + s * 8u] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (ushort e = 0u; e < M; ++e) {
      const auto idx = running.get_multidimensional_index(e);
      running[e] *= scratch.reduced[idx[1]];
    }
    if (tid < M) {
      float tot = scratch.sums[tid];
#pragma unroll
      for (uint gIdx = 0u; gIdx < 8u; ++gIdx) tot += scratch.sumRed[gIdx * M + tid];
      scratch.sums[tid] = tot;
    }

#pragma unroll
    for (ushort st = 0u; st < 4u; ++st) {
      if (base + st * StageTokens >= endPos) break;
      stageV(base + st * StageTokens);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto wt = wSlice(st);
      pv.run(wt, vSlice, running);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma unroll
  for (ushort e = 0u; e < M; e += 4u) {
    const auto idx = running.get_multidimensional_index(e);
    const uint row = idx[1];
    const uint lr = row >> 3;
    if (lr >= nRows) continue;
    const uint r = rBase + lr;
    const uint qh = kh * kAttnGqa + (row & 7u);
    const uint col = sg * 32u + idx[0];
    const float denom = scratch.sums[row];
    const bfloat4 gate = *reinterpret_cast<device const bfloat4 *>(
        Qraw + ulong(r) * 8192u + ulong(qh) * 512u + kAttnHeadDim + col);
    bfloat4 out;
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) {
      const float val = float(bfloat(denom > 0.f ? running[e + i] / denom : 0.f));
      out[i] = bfloat(val * pa_sigm(float(gate[i])));
    }
    *reinterpret_cast<device bfloat4 *>(gOutBf + ulong(r) * 4096u + ulong(qh) * kAttnHeadDim + col) = out;
  }
}

// Build ascending union block lists for 4-row groups aligned to absolute position (g = pos >> 2).
kernel void prefill_attn_sparse_list(device const uint *masks [[buffer(0)]],
                                     device uint *lists [[buffer(1)]],
                                     device uint *counts [[buffer(2)]],
                                     constant PrefillAttnArgs &a [[buffer(3)]],
                                     uint gi [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint simdCounts[8];

  const uint g = a.firstGrp + gi;
  const uint grpPosBase = g * 4u;
  const uint sparsePos0 = a.pos0 + a.sparse0;
  const uint sparseEnd = a.pos0 + a.rows;
  const uint totalBlocks = max(a.maxComplete, g + 1u);
  const uint totalWords = min(a.maskWords, (totalBlocks + 31u) >> 5);
  device uint *outList = lists + ulong(gi) * kPrefillSparseListStride;

  uint rowWords[4] = {0u, 0u, 0u, 0u};
  bool rowActive[4] = {false, false, false, false};
  device const uint *rowPtr[4];
#pragma unroll
  for (uint lr = 0u; lr < 4u; ++lr) {
    const uint pos = grpPosBase + lr;
    rowActive[lr] = (pos >= sparsePos0 && pos < sparseEnd);
    const uint complete = (pos + 1u) >> 2;
    rowWords[lr] = (complete + 31u) >> 5;
    rowPtr[lr] = rowActive[lr] ? (masks + ulong(pos - a.pos0) * a.maskWords) : masks;
  }

  uint outOffset = 0u;
  for (uint wordBase = 0u; wordBase < totalWords; wordBase += 256u) {
    const uint w = wordBase + tid;
    uint r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, any = 0u;
    if (w < totalWords) {
      if (rowActive[0]) {
        if (w < rowWords[0]) r0 = rowPtr[0][w];
        if (w == (g >> 5)) r0 |= 1u << (g & 31u);
      }
      if (rowActive[1]) {
        if (w < rowWords[1]) r1 = rowPtr[1][w];
        if (w == (g >> 5)) r1 |= 1u << (g & 31u);
      }
      if (rowActive[2]) {
        if (w < rowWords[2]) r2 = rowPtr[2][w];
        if (w == (g >> 5)) r2 |= 1u << (g & 31u);
      }
      if (rowActive[3] && w < rowWords[3]) r3 = rowPtr[3][w];
      any = r0 | r1 | r2 | r3;
    }
    const uint cnt = popcount(any);
    const uint incl = simd_prefix_inclusive_sum(cnt);
    if (lane == 31u) simdCounts[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = outOffset + (incl - cnt);
    for (uint s = 0u; s < sg; ++s) before += simdCounts[s];
    uint winTot = 0u;
    for (uint s = 0u; s < 8u; ++s) winTot += simdCounts[s];
    while (any != 0u) {
      const uint b = ctz(any);
      any &= any - 1u;
      const uint blk = w * 32u + b;
      const uint mask = (((r0 >> b) & 1u) << 0) | (((r1 >> b) & 1u) << 1) |
                        (((r2 >> b) & 1u) << 2) | (((r3 >> b) & 1u) << 3);
      if (before < kPrefillSparseListStride) outList[before] = (blk << 4) | mask;
      ++before;
    }
    outOffset = min(outOffset + winTot, kPrefillSparseListStride);
    if (wordBase + 256u < totalWords) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 255u) counts[gi] = outOffset;
}

// Sparse QSA attention on 4-row groups aligned to absolute position (g = pos >> 2), modelled on Splash's
// sparse_chunk_tile.h.
//   - Grid: (nGrps, 2 kvHeads), Group: (256 = 8 SGs, 32 dims/SG of output).
//   - M = 4 rows x 8 GQA query heads = 32 fused query rows.
//   - 32 union blocks (128 tokens) per step: each SG scores its own 4 blocks (16 tokens) directly from
//     INT8 keys into registers via matmul2d(32, 16, 32) (bfloat x char -> float), takes base-2 softmax
//     with per-row FP16 weights and rare dynamic reference raising, then stages 64 INT8 value tokens in
//     16 KiB TG memory and runs non-transposed matmul2d(32, 32, 64) (half x char -> float).
struct SparseChunkScratch {
  alignas(16) half weights[32 * 128];  // 8 KiB: [row 0..31][token 0..127]
  alignas(16) int8_t stage[64 * 256];  // 16 KiB: [token 0..63][dim 0..255]
  float reference[32];
  float sums[32];
  float rescale[32];
  float reduced[8 * 32];
  float qScales[32];
  atomic_uint raised;
};

constant constexpr float kSparseChunkHead = 4.0f;
constant constexpr float kSparseChunkMostWeight = 0x1p15f;
constant constexpr float kSparseChunkLeastValueScale = 0x1p-40f;
constant constexpr float kSparseScoreScale = kAttnScale * kAttnLog2e;

inline float pa_row_max(float v) {
  v = max(v, simd_shuffle_xor(v, 1));
  return max(v, simd_shuffle_xor(v, 8));
}
inline float pa_row_sum(float v) {
  v += simd_shuffle_xor(v, 1);
  return v + simd_shuffle_xor(v, 8);
}

kernel void prefill_attn_sparse(device const bfloat *qIn [[buffer(0)]], device const bfloat *Qraw [[buffer(1)]],
                                device const char *kCodes [[buffer(2)]], device const float *kScales [[buffer(3)]],
                                device const char *vCodes [[buffer(4)]], device const float *vScales [[buffer(5)]],
                                device const uint *lists [[buffer(6)]], device const uint *counts [[buffer(7)]],
                                device bfloat *gOutBf [[buffer(8)]], constant PrefillAttnArgs &a [[buffer(9)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort M = 32, D = 256, Slice = 32, Entries = 32, Tokens = 128, StageTokens = 64, BlockTokens = 4;
  constexpr ushort OwnEntries = 4, OwnRows = 4;
  threadgroup SparseChunkScratch scratch;

  const uint gi = tg.x;
  const uint kh = tg.y;
  const uint g = a.firstGrp + gi;
  const uint grpPosBase = g * 4u;
  const uint sparsePos0 = a.pos0 + a.sparse0;
  const uint sparseEnd = a.pos0 + a.rows;
  const uint end = counts[gi];
  device const uint *list = lists + ulong(gi) * kPrefillSparseListStride;

  const int rOff = int(grpPosBase) - int(a.pos0);
  device bfloat *partQ = const_cast<device bfloat *>(qIn + (ulong(kh) * (a.rows + 6u) + ulong(rOff + 3)) * 2048u);

  const ushort2 at = pa_lane_xy(ushort(lane));
  const ushort x = at.x, y = at.y;
  const ushort own = x / BlockTokens;
  const ushort tid = ushort(sg * 32u + lane);
  if (tid < M) {
    scratch.reference[tid] = -INFINITY;
    scratch.sums[tid] = 0.f;
  }
  if (tid == 0u) atomic_store_explicit(&scratch.raised, ~0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qkDesc = matmul2d_descriptor(M, 16, Slice, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pvDesc = matmul2d_descriptor(M, 32, StageTokens, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroup> qk;
  matmul2d<pvDesc, execution_simdgroup> pv;
  const auto qSlice = [&](ushort dim) __attribute__((always_inline)) {
    return tensor(partQ + dim, extents<int, Slice, M>(), array<int, 2>{1, D});
  };
  using Keys = decltype(qk.template get_right_input_cooperative_tensor<bfloat, int8_t, float>());
  const auto wSlice = [&](ushort st) __attribute__((always_inline)) {
    return tensor(scratch.weights + st * StageTokens, extents<int, StageTokens, M>(), array<int, 2>{1, Tokens});
  };
  auto vSlice = tensor(scratch.stage + sg * 32u, extents<int, 32, StageTokens>(), array<int, 2>{1, D});
  auto running = pv.template get_destination_cooperative_tensor<decltype(wSlice(0)), decltype(vSlice), float>();
#pragma unroll
  for (ushort e = 0; e < M; ++e) running[e] = 0.f;

  struct Entry {
    uint raw;
    uint tok0;
    bool held;
  };
  const auto resolve = [&](uint idx) __attribute__((always_inline)) -> Entry {
    Entry res;
    res.held = idx < end;
    res.raw = res.held ? list[idx] : 0u;
    res.tok0 = (res.raw >> 4) * BlockTokens;
    return res;
  };
  const auto stageValues = [&](uint first, ushort st) __attribute__((always_inline)) {
    const ushort row = tid >> 2;
    const ushort piece = tid & 3u;
    const ushort tok = st * StageTokens + row;
    const Entry en = resolve(first + tok / BlockTokens);
    const uint gTok = en.tok0 + (tok & 3u);
    threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(scratch.stage + row * D) + piece * 4u;
    if (en.held && gTok < sparseEnd) {
      device const uint4 *src =
          reinterpret_cast<device const uint4 *>(vCodes + (ulong(gTok) * kAttnKvHeads + kh) * D) + piece * 4u;
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) dst[i] = src[i];
    } else {
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) dst[i] = uint4(0u);
    }
  };

  bool raise = true;
  for (uint first = 0u; first < end;) {
    auto scores = qk.template get_destination_cooperative_tensor<decltype(qSlice(0)), Keys, float>();
#pragma unroll
    for (ushort e = 0; e < M / 2; ++e) scores[e] = 0.f;
    {
      const uint eIdx = first + sg * OwnEntries + y / BlockTokens;
      const Entry near = resolve(eIdx), far = resolve(eIdx + 2u);
      const ushort tMod = y & 3u;
      const uint nearTok = near.tok0 + tMod;
      const uint farTok = far.tok0 + tMod;
      const bool nearOk = near.held && nearTok < sparseEnd;
      const bool farOk = far.held && farTok < sparseEnd;
      const ulong nearBase = (ulong(nearTok) * kAttnKvHeads + kh) * D;
      const ulong farBase = (ulong(farTok) * kAttnKvHeads + kh) * D;
#pragma unroll
      for (ushort dim = 0; dim < D; dim += Slice) {
        auto keys = qk.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
#pragma unroll
        for (ushort t = 0; t < 2u; ++t) {
          const uint col = dim + 16u * t + x;
          const vec<int8_t, 4> ka =
              nearOk ? *reinterpret_cast<device const vec<int8_t, 4> *>(kCodes + nearBase + col) : vec<int8_t, 4>(0);
          const vec<int8_t, 4> kb =
              farOk ? *reinterpret_cast<device const vec<int8_t, 4> *>(kCodes + farBase + col) : vec<int8_t, 4>(0);
#pragma unroll
          for (ushort i = 0; i < 4u; ++i) {
            keys[8u * t + i] = ka[i];
            keys[8u * t + 4u + i] = kb[i];
          }
        }
        auto qs = qSlice(dim);
        qk.run(qs, keys, scores);
      }
    }

    const Entry blk = resolve(first + sg * OwnEntries + own);
    float4 keyScales(0.f), valScales(0.f);
    if (blk.held) {
      const ulong s0 = ulong(blk.tok0) * kAttnKvHeads + kh;
      if (blk.tok0 + 3u < sparseEnd) {
        keyScales = float4(kScales[s0], kScales[s0 + 2u], kScales[s0 + 4u], kScales[s0 + 6u]);
        valScales = float4(vScales[s0], vScales[s0 + 2u], vScales[s0 + 4u], vScales[s0 + 6u]);
      } else {
        keyScales = float4(blk.tok0 + 0u < sparseEnd ? kScales[s0 + 0u] : 0.f,
                           blk.tok0 + 1u < sparseEnd ? kScales[s0 + 2u] : 0.f,
                           blk.tok0 + 2u < sparseEnd ? kScales[s0 + 4u] : 0.f,
                           blk.tok0 + 3u < sparseEnd ? kScales[s0 + 6u] : 0.f);
        valScales = float4(blk.tok0 + 0u < sparseEnd ? vScales[s0 + 0u] : 0.f,
                           blk.tok0 + 1u < sparseEnd ? vScales[s0 + 2u] : 0.f,
                           blk.tok0 + 2u < sparseEnd ? vScales[s0 + 4u] : 0.f,
                           blk.tok0 + 3u < sparseEnd ? vScales[s0 + 6u] : 0.f);
      }
    }
    const uint attending = blk.held ? (blk.raw & 0xFu) : 0u;
    const uint4 toks = blk.tok0 + uint4(0u, 1u, 2u, 3u);
    const auto seen = [&](ushort r) __attribute__((always_inline)) -> bool4 {
      const uint lr = uint(y + 8u * r) >> 3;
      const uint pos = grpPosBase + lr;
      const bool active = pos >= sparsePos0 && pos < sparseEnd;
      return bool4(active && ((attending >> lr) & 1u) != 0u) && (toks <= pos);
    };
    const auto scaled = [&](ushort r, float4 off) __attribute__((always_inline)) -> float4 {
      const float4 raw(scores[4u * r], scores[4u * r + 1u], scores[4u * r + 2u], scores[4u * r + 3u]);
      return fma(raw, keyScales * kSparseScoreScale, off);
    };

    if (raise) {
      const float4 heights = log2(max(valScales, kSparseChunkLeastValueScale));
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        const float4 sc = select(float4(-INFINITY), scaled(r, heights), seen(r));
        const float largest = pa_row_max(max(max(sc.x, sc.y), max(sc.z, sc.w)));
        if (x == 0u) scratch.reduced[sg * M + y + 8u * r] = largest - kSparseChunkHead;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < M) {
        const float before = scratch.reference[tid];
        float largest = before;
        if ((atomic_load_explicit(&scratch.raised, memory_order_relaxed) >> tid) & 1u) {
#pragma unroll
          for (ushort gIdx = 0; gIdx < 8u; ++gIdx) largest = max(largest, scratch.reduced[gIdx * M + tid]);
        }
        const float rs = (largest == before) ? 1.f : (before == -INFINITY ? 0.f : fast::exp2(before - largest));
        scratch.reference[tid] = largest;
        scratch.rescale[tid] = rs;
        scratch.sums[tid] *= rs;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed);
#pragma unroll
      for (ushort e = 0; e < M; ++e) running[e] *= scratch.rescale[running.get_multidimensional_index(e)[1]];
    }

    float added[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const ushort row = y + 8u * r;
      const bool4 vis = seen(r);
      const float4 w = select(float4(0.f), fast::exp2(scaled(r, float4(-scratch.reference[row]))), vis);
      const float4 sc = select(float4(0.f), valScales, vis);
      added[r] = (w.x + w.y) + (w.z + w.w);
      *reinterpret_cast<threadgroup half4 *>(scratch.weights + row * Tokens + (sg * OwnEntries + own) * BlockTokens) =
          half4(w * sc);
      const float largest = max(max(max(sc.x, sc.y), max(sc.z, sc.w)), kSparseChunkLeastValueScale);
      if (!raise && added[r] * largest >= kSparseChunkMostWeight)
        atomic_fetch_or_explicit(&scratch.raised, 1u << row, memory_order_relaxed);
    }
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const float sum = pa_row_sum(added[r]);
      if (x == 0u) scratch.reduced[sg * M + y + 8u * r] = sum;
    }
    stageValues(first, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && atomic_load_explicit(&scratch.raised, memory_order_relaxed) != 0u) {
      raise = true;
      continue;
    }
    raise = false;
    if (tid < M) {
      float sum = scratch.sums[tid];
#pragma unroll
      for (ushort gIdx = 0; gIdx < 8u; ++gIdx) sum += scratch.reduced[gIdx * M + tid];
      scratch.sums[tid] = sum;
    }
#pragma unroll
    for (ushort st = 0; st < 2u; ++st) {
      if (st) {
        if (first + (StageTokens / BlockTokens) >= end) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stageValues(first, st);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      auto wt = wSlice(st);
      pv.run(wt, vSlice, running);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    first += Entries;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort e = 0; e < M; e += 4u) {
    const auto idx = running.get_multidimensional_index(e);
    const uint row = idx[1];
    const uint lr = row >> 3;
    const uint pos = grpPosBase + lr;
    if (pos < sparsePos0 || pos >= sparseEnd) continue;
    const uint r = pos - a.pos0;
    const uint qh = kh * kAttnGqa + (row & 7u);
    const uint col = sg * 32u + idx[0];
    const float denom = scratch.sums[row];
    const bfloat4 gate = *reinterpret_cast<device const bfloat4 *>(
        Qraw + ulong(r) * 8192u + ulong(qh) * 512u + kAttnHeadDim + col);
    bfloat4 out;
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) {
      const float val = float(bfloat(denom > 0.f ? running[e + i] / denom : 0.f));
      out[i] = bfloat(val * pa_sigm(float(gate[i])));
    }
    *reinterpret_cast<device bfloat4 *>(gOutBf + ulong(r) * 4096u + ulong(qh) * kAttnHeadDim + col) = out;
  }
}

// INT8-query variant of prefill_attn_prepare (writes qOut bf16 for causal + qCodes/qScales int8 for sparse_q8q).
// Grid: (rows, 18), group: (32).
kernel void prefill_attn_prepare_q8q(device const bfloat *Q [[buffer(0)]], device const bfloat *K [[buffer(1)]],
                                     device const bfloat *V [[buffer(2)]], device const float *qNorm [[buffer(3)]],
                                     device const float *kNorm [[buffer(4)]], device const float *invFreq [[buffer(5)]],
                                     device bfloat *qOut [[buffer(6)]], device char *qCodes [[buffer(7)]],
                                     device float *qScales [[buffer(8)]], device char *kCodes [[buffer(9)]],
                                     device float *kScales [[buffer(10)]], device char *vCodes [[buffer(11)]],
                                     device float *vScales [[buffer(12)]], constant PrefillAttnArgs &a [[buffer(13)]],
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
    const uint kh = head / kAttnGqa;
    const uint qg = head & 7u;
    const ulong qRow = ulong(kh) * (a.rows + 6u) + ulong(r + 3u);
    device bfloat *qDst = qOut + qRow * 2048u + qg * kAttnHeadDim;
    float qm = 0.f;
    for (uint j = 0; j < 8u; ++j) {
      qDst[32u * j + lane] = bfloat(out[j]);
      qm = max(qm, fabs(out[j]));
    }
    qm = simd_max(qm);
    device char *qcDst = qCodes + qRow * 2048u + qg * kAttnHeadDim;
    for (uint j = 0; j < 8u; ++j)
      qcDst[32u * j + lane] = char(qm == 0.f ? 0.f : clamp(rint(out[j] * 127.f / qm), -127.f, 127.f));
    if (lane == 0u) qScales[qRow * 8u + qg] = qm == 0.f ? 0.f : qm / 127.f;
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

// INT8-query sparse attention tile: same 4-row x 8-SG schedule as prefill_attn_sparse, but
// QK uses int8_t x int8_t -> int32 (halves Q traffic, higher tensor throughput).
kernel void prefill_attn_sparse_q8q(device const char *qCodes [[buffer(0)]], device const float *qScales [[buffer(1)]],
                                    device const bfloat *Qraw [[buffer(2)]],
                                    device const char *kCodes [[buffer(3)]], device const float *kScales [[buffer(4)]],
                                    device const char *vCodes [[buffer(5)]], device const float *vScales [[buffer(6)]],
                                    device const uint *lists [[buffer(7)]], device const uint *counts [[buffer(8)]],
                                    device bfloat *gOutBf [[buffer(9)]], constant PrefillAttnArgs &a [[buffer(10)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort M = 32, D = 256, Slice = 32, Entries = 32, Tokens = 128, StageTokens = 64, BlockTokens = 4;
  constexpr ushort OwnEntries = 4, OwnRows = 4;
  threadgroup SparseChunkScratch scratch;

  const uint gi = tg.x;
  const uint kh = tg.y;
  const uint g = a.firstGrp + gi;
  const uint grpPosBase = g * 4u;
  const uint sparsePos0 = a.pos0 + a.sparse0;
  const uint sparseEnd = a.pos0 + a.rows;
  const uint end = counts[gi];
  device const uint *list = lists + ulong(gi) * kPrefillSparseListStride;

  const int rOff = int(grpPosBase) - int(a.pos0);
  device int8_t *partQ = reinterpret_cast<device int8_t *>(
      const_cast<device char *>(qCodes + (ulong(kh) * (a.rows + 6u) + ulong(rOff + 3)) * 2048u));

  const ushort2 at = pa_lane_xy(ushort(lane));
  const ushort x = at.x, y = at.y;
  const ushort own = x / BlockTokens;
  const ushort tid = ushort(sg * 32u + lane);
  if (tid < M) {
    scratch.reference[tid] = -INFINITY;
    scratch.sums[tid] = 0.f;
    const uint lr = tid >> 3, qg = tid & 7u;
    const uint pos = grpPosBase + lr;
    scratch.qScales[tid] = (pos >= sparsePos0 && pos < sparseEnd)
                               ? qScales[(ulong(kh) * (a.rows + 6u) + ulong(pos - a.pos0 + 3u)) * 8u + qg]
                               : 0.f;
  }
  if (tid == 0u) atomic_store_explicit(&scratch.raised, ~0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qkDesc = matmul2d_descriptor(M, 16, Slice, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pvDesc = matmul2d_descriptor(M, 32, StageTokens, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroup> qk;
  matmul2d<pvDesc, execution_simdgroup> pv;
  const auto qSlice = [&](ushort dim) __attribute__((always_inline)) {
    return tensor(partQ + dim, extents<int, Slice, M>(), array<int, 2>{1, D});
  };
  using Keys = decltype(qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int>());
  const auto wSlice = [&](ushort st) __attribute__((always_inline)) {
    return tensor(scratch.weights + st * StageTokens, extents<int, StageTokens, M>(), array<int, 2>{1, Tokens});
  };
  auto vSlice = tensor(scratch.stage + sg * 32u, extents<int, 32, StageTokens>(), array<int, 2>{1, D});
  auto running = pv.template get_destination_cooperative_tensor<decltype(wSlice(0)), decltype(vSlice), float>();
#pragma unroll
  for (ushort e = 0; e < M; ++e) running[e] = 0.f;

  struct Entry {
    uint raw;
    uint tok0;
    bool held;
  };
  const auto resolve = [&](uint idx) __attribute__((always_inline)) -> Entry {
    Entry res;
    res.held = idx < end;
    res.raw = res.held ? list[idx] : 0u;
    res.tok0 = (res.raw >> 4) * BlockTokens;
    return res;
  };
  const auto stageValues = [&](uint first, ushort st) __attribute__((always_inline)) {
    const ushort row = tid >> 2;
    const ushort piece = tid & 3u;
    const ushort tok = st * StageTokens + row;
    const Entry en = resolve(first + tok / BlockTokens);
    const uint gTok = en.tok0 + (tok & 3u);
    threadgroup uint4 *dst = reinterpret_cast<threadgroup uint4 *>(scratch.stage + row * D) + piece * 4u;
    if (en.held && gTok < sparseEnd) {
      device const uint4 *src =
          reinterpret_cast<device const uint4 *>(vCodes + (ulong(gTok) * kAttnKvHeads + kh) * D) + piece * 4u;
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) dst[i] = src[i];
    } else {
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) dst[i] = uint4(0u);
    }
  };

  bool raise = true;
  for (uint first = 0u; first < end;) {
    auto scores = qk.template get_destination_cooperative_tensor<decltype(qSlice(0)), Keys, int>();
#pragma unroll
    for (ushort e = 0; e < M / 2; ++e) scores[e] = 0;
    {
      const uint eIdx = first + sg * OwnEntries + y / BlockTokens;
      const Entry near = resolve(eIdx), far = resolve(eIdx + 2u);
      const ushort tMod = y & 3u;
      const uint nearTok = near.tok0 + tMod;
      const uint farTok = far.tok0 + tMod;
      const bool nearOk = near.held && nearTok < sparseEnd;
      const bool farOk = far.held && farTok < sparseEnd;
      const ulong nearBase = (ulong(nearTok) * kAttnKvHeads + kh) * D;
      const ulong farBase = (ulong(farTok) * kAttnKvHeads + kh) * D;
#pragma unroll
      for (ushort dim = 0; dim < D; dim += Slice) {
        auto keys = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
#pragma unroll
        for (ushort t = 0; t < 2u; ++t) {
          const uint col = dim + 16u * t + x;
          const vec<int8_t, 4> ka =
              nearOk ? *reinterpret_cast<device const vec<int8_t, 4> *>(kCodes + nearBase + col) : vec<int8_t, 4>(0);
          const vec<int8_t, 4> kb =
              farOk ? *reinterpret_cast<device const vec<int8_t, 4> *>(kCodes + farBase + col) : vec<int8_t, 4>(0);
#pragma unroll
          for (ushort i = 0; i < 4u; ++i) {
            keys[8u * t + i] = ka[i];
            keys[8u * t + 4u + i] = kb[i];
          }
        }
        auto qs = qSlice(dim);
        qk.run(qs, keys, scores);
      }
    }

    const Entry blk = resolve(first + sg * OwnEntries + own);
    float4 keyScales(0.f), valScales(0.f);
    if (blk.held) {
      const ulong s0 = ulong(blk.tok0) * kAttnKvHeads + kh;
      if (blk.tok0 + 3u < sparseEnd) {
        keyScales = float4(kScales[s0], kScales[s0 + 2u], kScales[s0 + 4u], kScales[s0 + 6u]);
        valScales = float4(vScales[s0], vScales[s0 + 2u], vScales[s0 + 4u], vScales[s0 + 6u]);
      } else {
        keyScales = float4(blk.tok0 + 0u < sparseEnd ? kScales[s0 + 0u] : 0.f,
                           blk.tok0 + 1u < sparseEnd ? kScales[s0 + 2u] : 0.f,
                           blk.tok0 + 2u < sparseEnd ? kScales[s0 + 4u] : 0.f,
                           blk.tok0 + 3u < sparseEnd ? kScales[s0 + 6u] : 0.f);
        valScales = float4(blk.tok0 + 0u < sparseEnd ? vScales[s0 + 0u] : 0.f,
                           blk.tok0 + 1u < sparseEnd ? vScales[s0 + 2u] : 0.f,
                           blk.tok0 + 2u < sparseEnd ? vScales[s0 + 4u] : 0.f,
                           blk.tok0 + 3u < sparseEnd ? vScales[s0 + 6u] : 0.f);
      }
    }
    const uint attending = blk.held ? (blk.raw & 0xFu) : 0u;
    const uint4 toks = blk.tok0 + uint4(0u, 1u, 2u, 3u);
    const auto seen = [&](ushort r) __attribute__((always_inline)) -> bool4 {
      const uint lr = uint(y + 8u * r) >> 3;
      const uint pos = grpPosBase + lr;
      const bool active = pos >= sparsePos0 && pos < sparseEnd;
      return bool4(active && ((attending >> lr) & 1u) != 0u) && (toks <= pos);
    };
    const auto scaled = [&](ushort r, float4 off) __attribute__((always_inline)) -> float4 {
      const float4 raw = float4(float(scores[4u * r]), float(scores[4u * r + 1u]),
                                float(scores[4u * r + 2u]), float(scores[4u * r + 3u]));
      const float qSc = scratch.qScales[uint(y + 8u * r)];
      return fma(raw, keyScales * (qSc * kSparseScoreScale), off);
    };

    if (raise) {
      const float4 heights = log2(max(valScales, kSparseChunkLeastValueScale));
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        const float4 sc = select(float4(-INFINITY), scaled(r, heights), seen(r));
        const float largest = pa_row_max(max(max(sc.x, sc.y), max(sc.z, sc.w)));
        if (x == 0u) scratch.reduced[sg * M + y + 8u * r] = largest - kSparseChunkHead;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < M) {
        const float before = scratch.reference[tid];
        float largest = before;
        if ((atomic_load_explicit(&scratch.raised, memory_order_relaxed) >> tid) & 1u) {
#pragma unroll
          for (ushort gIdx = 0; gIdx < 8u; ++gIdx) largest = max(largest, scratch.reduced[gIdx * M + tid]);
        }
        const float rs = (largest == before) ? 1.f : (before == -INFINITY ? 0.f : fast::exp2(before - largest));
        scratch.reference[tid] = largest;
        scratch.rescale[tid] = rs;
        scratch.sums[tid] *= rs;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed);
#pragma unroll
      for (ushort e = 0; e < M; ++e) running[e] *= scratch.rescale[running.get_multidimensional_index(e)[1]];
    }

    float added[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const ushort row = y + 8u * r;
      const bool4 vis = seen(r);
      const float4 w = select(float4(0.f), fast::exp2(scaled(r, float4(-scratch.reference[row]))), vis);
      const float4 sc = select(float4(0.f), valScales, vis);
      added[r] = (w.x + w.y) + (w.z + w.w);
      *reinterpret_cast<threadgroup half4 *>(scratch.weights + row * Tokens + (sg * OwnEntries + own) * BlockTokens) =
          half4(w * sc);
      const float largest = max(max(max(sc.x, sc.y), max(sc.z, sc.w)), kSparseChunkLeastValueScale);
      if (!raise && added[r] * largest >= kSparseChunkMostWeight)
        atomic_fetch_or_explicit(&scratch.raised, 1u << row, memory_order_relaxed);
    }
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const float sum = pa_row_sum(added[r]);
      if (x == 0u) scratch.reduced[sg * M + y + 8u * r] = sum;
    }
    stageValues(first, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && atomic_load_explicit(&scratch.raised, memory_order_relaxed) != 0u) {
      raise = true;
      continue;
    }
    raise = false;
    if (tid < M) {
      float sum = scratch.sums[tid];
#pragma unroll
      for (ushort gIdx = 0; gIdx < 8u; ++gIdx) sum += scratch.reduced[gIdx * M + tid];
      scratch.sums[tid] = sum;
    }
#pragma unroll
    for (ushort st = 0; st < 2u; ++st) {
      if (st) {
        if (first + (StageTokens / BlockTokens) >= end) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stageValues(first, st);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      auto wt = wSlice(st);
      pv.run(wt, vSlice, running);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    first += Entries;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort e = 0; e < M; e += 4u) {
    const auto idx = running.get_multidimensional_index(e);
    const uint row = idx[1];
    const uint lr = row >> 3;
    const uint pos = grpPosBase + lr;
    if (pos < sparsePos0 || pos >= sparseEnd) continue;
    const uint r = pos - a.pos0;
    const uint qh = kh * kAttnGqa + (row & 7u);
    const uint col = sg * 32u + idx[0];
    const float denom = scratch.sums[row];
    const bfloat4 gate = *reinterpret_cast<device const bfloat4 *>(
        Qraw + ulong(r) * 8192u + ulong(qh) * 512u + kAttnHeadDim + col);
    bfloat4 out;
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) {
      const float val = float(bfloat(denom > 0.f ? running[e + i] / denom : 0.f));
      out[i] = bfloat(val * pa_sigm(float(gate[i])));
    }
    *reinterpret_cast<device bfloat4 *>(gOutBf + ulong(r) * 4096u + ulong(qh) * kAttnHeadDim + col) = out;
  }
}
