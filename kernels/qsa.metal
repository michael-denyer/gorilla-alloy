// QSA block-sparse attention indexer and sparse GQA-8 decode kernels
// (docs/spec/gdn_attention.md §3.3, §4).
//
// Radix-select histogram/tie-break structure follows the algorithm in
// splash's runtime/metal/kernels/shared/block_indexer.metal (Apache-2.0).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "../src/kernel_args.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr float kQsaEps = 1e-6f;
constant constexpr float kQsaInvSqrtDim = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr uint kQsaPairs = 32;
constant constexpr uint kQsaScoreBlocks = 64;
constant constexpr uint kQsaScoreThreads = 256;
constant constexpr uint kQsaSelectBits = 12;
constant constexpr uint kQsaSelectBins = 1u << kQsaSelectBits;
constant constexpr uint kQsaSelectThreads = 256;
constant constexpr uint kQsaCandidates = 1920;

inline float qsa_bf16r(float x) { return float(bfloat(x)); }

inline float qsa_sigm(float x) { return 1.f / (1.f + fast::exp2(-1.44269504089f * x)); }

// Exact BF16->FP32 matrix-vector / matrix-matrix projection for indexer weights.
// One simdgroup computes one output column across all `rows` rows (<= 8 or <= 16).
// Grid: (N / 8, 1), Threadgroup: 256 (8 simdgroups).
template <uint MaxRows>
inline void qsa_proj_bf16_impl(device const bfloat *W, device const float *x, device float *y, uint N, uint rows,
                               uint tg, uint sg, uint lane) {
  const uint col = tg * 8 + sg;
  if (col >= N) return;
  device const bfloat4 *w4 = reinterpret_cast<device const bfloat4 *>(W + ulong(col) * 2048);
  float acc[MaxRows];
  for (uint r = 0; r < MaxRows; ++r) acc[r] = 0.f;
  for (uint k4 = lane; k4 < 512; k4 += 32) {
    const float4 wv = float4(w4[k4]);
    for (uint r = 0; r < rows; ++r) {
      device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(r) * 2048);
      const float4 xv = x4[k4];
      acc[r] = fma(xv.x, wv.x, acc[r]);
      acc[r] = fma(xv.y, wv.y, acc[r]);
      acc[r] = fma(xv.z, wv.z, acc[r]);
      acc[r] = fma(xv.w, wv.w, acc[r]);
    }
  }
  for (uint r = 0; r < rows; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0) y[ulong(r) * N + col] = sum;
  }
}

kernel void qsa_proj_k_r8(device const bfloat *Wk [[buffer(0)]], device const float *x [[buffer(1)]],
                          device float *kOut [[buffer(2)]], constant uint &rows [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  qsa_proj_bf16_impl<8>(Wk, x, kOut, kQsaDim, rows, tg, sg, lane);
}

kernel void qsa_proj_k_r16(device const bfloat *Wk [[buffer(0)]], device const float *x [[buffer(1)]],
                           device float *kOut [[buffer(2)]], constant uint &rows [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  qsa_proj_bf16_impl<16>(Wk, x, kOut, kQsaDim, rows, tg, sg, lane);
}

// Fused Q (N=512) + K (N=128) exact BF16->FP32 projection in one dispatch.
// Grid: (64 + 16, 1) = (80, 1), Threadgroup: 256.
template <uint MaxRows>
inline void qsa_proj_qk_impl(device const bfloat *Wq, device const bfloat *Wk, device const float *x,
                             device float *qOut, device float *kOut, uint rows, uint tg, uint sg, uint lane) {
  if (tg < 64)
    qsa_proj_bf16_impl<MaxRows>(Wq, x, qOut, kQsaHeads * kQsaDim, rows, tg, sg, lane);
  else
    qsa_proj_bf16_impl<MaxRows>(Wk, x, kOut, kQsaDim, rows, tg - 64, sg, lane);
}

kernel void qsa_proj_qk_r8(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                           device const float *x [[buffer(2)]], device float *qOut [[buffer(3)]],
                           device float *kOut [[buffer(4)]], constant uint &rows [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  qsa_proj_qk_impl<8>(Wq, Wk, x, qOut, kOut, rows, tg, sg, lane);
}

kernel void qsa_proj_qk_r16(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                            device const float *x [[buffer(2)]], device float *qOut [[buffer(3)]],
                            device float *kOut [[buffer(4)]], constant uint &rows [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  qsa_proj_qk_impl<16>(Wq, Wk, x, qOut, kOut, rows, tg, sg, lane);
}

// Exact BF16->FP32 Q+K projection using Metal 4 matmul2d (zero half rounding).
// Grid: (512/16 + 128/16, 1) = (40, 1) threadgroups (2 TGs/core on M5 Pro),
// Threadgroup: 256 (8 simdgroups). No atomics, no partials buffer.
template <ushort M>
inline void qsa_proj_qk_m2d_impl(device bfloat *Wq, device bfloat *Wk, device bfloat *xBf,
                                 device float *qOut, device float *kOut, uint rows, uint tg, uint tid,
                                 threadgroup float *outTile) {
  constexpr ushort kN = 16;
  constexpr ushort kK = 2048;
  const bool isQ = tg < (512u / kN);
  device bfloat *W = isQ ? (Wq + ulong(tg * kN) * kK) : (Wk + ulong((tg - 512u / kN) * kN) * kK);
  device float *Y = isQ ? qOut : kOut;
  const uint yStride = isQ ? 512u : 128u;
  const uint colBase = isQ ? (tg * kN) : ((tg - 512u / kN) * kN);

  auto xt = tensor(xBf, dextents<int, 2>{int(kK), int(M)}, array<int, 2>{1, int(kK)});
  auto wt = tensor(W, dextents<int, 2>{int(kK), int(kN)}, array<int, 2>{1, int(kK)});
  constexpr auto desc = matmul2d_descriptor(M, kN, kK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto x0 = xt.template slice<kK, M>(0, 0);
  auto w0 = wt.template slice<kK, kN>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  op.run(x0, w0, acc);

  auto ot = tensor(outTile, dextents<int, 2>{int(kN), int(M)}, array<int, 2>{1, int(kN)});
  acc.store(ot.template slice<kN, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < uint(M) * uint(kN); i += 256) {
    const uint r = i / kN;
    const uint c = i % kN;
    if (r < rows) Y[ulong(r) * yStride + colBase + c] = outTile[i];
  }
}

kernel void qsa_proj_qk_m2d_r8(device bfloat *Wq [[buffer(0)]], device bfloat *Wk [[buffer(1)]],
                               device bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                               device float *kOut [[buffer(4)]], constant uint &rows [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float outTile[8 * 16];
  qsa_proj_qk_m2d_impl<8>(Wq, Wk, xBf, qOut, kOut, rows, tg, tid, outTile);
}

kernel void qsa_proj_qk_m2d_r16(device bfloat *Wq [[buffer(0)]], device bfloat *Wk [[buffer(1)]],
                                device bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                                device float *kOut [[buffer(4)]], constant uint &rows [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float outTile[16 * 16];
  qsa_proj_qk_m2d_impl<16>(Wq, Wk, xBf, qOut, kOut, rows, tg, tid, outTile);
}

// 4-way K-split exact BF16->FP32 Q+K projection using full N=32 matmul2d tiles.
// Grid: (20, 4) = 80 TGs (4 TGs/core on M5 Pro); writes deterministic partials
// part[split][row][640] (0..511 Q, 512..639 K), reduced directly in qsa_prep_commit_s4.
template <ushort M>
inline void qsa_proj_qk_m2d_s4_impl(device bfloat *Wq, device bfloat *Wk, device bfloat *xBf, device float *part,
                                    uint rows, uint2 tg, uint tid, threadgroup float *outTile) {
  constexpr ushort kN = 32;
  constexpr ushort kK = 2048;
  constexpr ushort kChunk = 512;
  constexpr uint kStrideOut = 640; // 512 Q + 128 K
  const uint nTile = tg.x;
  const uint split = tg.y;
  const uint kStart = split * kChunk;
  const bool isQ = nTile < (512u / kN);
  const uint localTile = isQ ? nTile : (nTile - 512u / kN);
  device bfloat *W = (isQ ? Wq : Wk) + ulong(localTile * kN) * kK + kStart;
  const uint colBase = isQ ? (localTile * kN) : (512u + localTile * kN);

  auto xt = tensor(xBf + kStart, dextents<int, 2>{int(kChunk), int(M)}, array<int, 2>{1, int(kK)});
  auto wt = tensor(W, dextents<int, 2>{int(kChunk), int(kN)}, array<int, 2>{1, int(kK)});
  constexpr auto desc = matmul2d_descriptor(M, kN, kChunk, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto x0 = xt.template slice<kChunk, M>(0, 0);
  auto w0 = wt.template slice<kChunk, kN>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  op.run(x0, w0, acc);

  auto ot = tensor(outTile, dextents<int, 2>{int(kN), int(M)}, array<int, 2>{1, int(kN)});
  acc.store(ot.template slice<kN, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *dstSplit = part + ulong(split) * uint(M) * kStrideOut;
  for (uint i = tid; i < uint(M) * uint(kN); i += 256) {
    const uint r = i / kN;
    const uint c = i % kN;
    if (r < rows) dstSplit[ulong(r) * kStrideOut + colBase + c] = outTile[i];
  }
}

kernel void qsa_proj_qk_m2d_s4_r8(device bfloat *Wq [[buffer(0)]], device bfloat *Wk [[buffer(1)]],
                                  device bfloat *xBf [[buffer(2)]], device float *part [[buffer(3)]],
                                  constant uint &rows [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float outTile[8 * 32];
  qsa_proj_qk_m2d_s4_impl<8>(Wq, Wk, xBf, part, rows, tg, tid, outTile);
}

kernel void qsa_proj_qk_m2d_s4_r16(device bfloat *Wq [[buffer(0)]], device bfloat *Wk [[buffer(1)]],
                                   device bfloat *xBf [[buffer(2)]], device float *part [[buffer(3)]],
                                   constant uint &rows [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float outTile[16 * 32];
  qsa_proj_qk_m2d_s4_impl<16>(Wq, Wk, xBf, part, rows, tg, tid, outTile);
}

// Fast exact BF16->FP32 Q+K projection reading bfloat4 W and bfloat4 xBf.
// Each simdgroup computes 2 output columns, reusing each row's x vector across both columns.
// Grid: (512/16 + 128/16, 1) = (40, 1) or 1 col/SG -> (80, 1) TGs.
template <uint MaxRows>
inline void qsa_proj_bf16_vec_impl(device const bfloat *W, device const bfloat *xBf, device float *y, uint N,
                                   uint rows, uint tg, uint sg, uint lane) {
  const uint col0 = tg * 8 + sg;
  if (col0 >= N) return;
  device const bfloat4 *w4 = reinterpret_cast<device const bfloat4 *>(W + ulong(col0) * 2048);
  device const bfloat4 *xBase = reinterpret_cast<device const bfloat4 *>(xBf);
  float acc[MaxRows];
  for (uint r = 0; r < MaxRows; ++r) acc[r] = 0.f;
  for (uint k4 = lane; k4 < 512; k4 += 32) {
    const float4 wv = float4(w4[k4]);
    for (uint r = 0; r < rows; ++r) {
      const float4 xv = float4(xBase[ulong(r) * 512 + k4]);
      acc[r] = fma(xv.x, wv.x, acc[r]);
      acc[r] = fma(xv.y, wv.y, acc[r]);
      acc[r] = fma(xv.z, wv.z, acc[r]);
      acc[r] = fma(xv.w, wv.w, acc[r]);
    }
  }
  for (uint r = 0; r < rows; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0) y[ulong(r) * N + col0] = sum;
  }
}

// Fast exact BF16->FP32 Q+K projection using bfloat4 W and bfloat4 xBf (1 SG/col, 80 TGs).
kernel void qsa_proj_qk_bf_r8(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                              device const bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                              device float *kOut [[buffer(4)]], constant uint &rows [[buffer(5)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  if (tg < 64)
    qsa_proj_bf16_vec_impl<8>(Wq, xBf, qOut, 512u, rows, tg, sg, lane);
  else
    qsa_proj_bf16_vec_impl<8>(Wk, xBf, kOut, 128u, rows, tg - 64, sg, lane);
}

kernel void qsa_proj_qk_bf_r16(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                               device const bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                               device float *kOut [[buffer(4)]], constant uint &rows [[buffer(5)]],
                               uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  if (tg < 64)
    qsa_proj_bf16_vec_impl<16>(Wq, xBf, qOut, 512u, rows, tg, sg, lane);
  else
    qsa_proj_bf16_vec_impl<16>(Wk, xBf, kOut, 128u, rows, tg - 64, sg, lane);
}

// Fast exact BF16->FP32 K-only projection using bfloat4 W and bfloat4 xBf (16 TGs).
kernel void qsa_proj_k_bf_r8(device const bfloat *Wk [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                             device float *kOut [[buffer(2)]], constant uint &rows [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  qsa_proj_bf16_vec_impl<8>(Wk, xBf, kOut, 128u, rows, tg, sg, lane);
}

kernel void qsa_proj_k_bf_r16(device const bfloat *Wk [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                              device float *kOut [[buffer(2)]], constant uint &rows [[buffer(3)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  qsa_proj_bf16_vec_impl<16>(Wk, xBf, kOut, 128u, rows, tg, sg, lane);
}

// RMSNorm (128 dims, unrounded before RoPE), NeoX half-split RoPE on first 64 dims,
// then round to bfloat16 (docs/spec/gdn_attention.md §4).
inline void qsa_norm_rope_store(float val, device const float *normW, device const float *invFreq, uint pos,
                                device bfloat *out, threadgroup float *sgSums, threadgroup float *rot, uint tid,
                                uint sg, uint lane) {
  const float ss = simd_sum(val * val);
  if (lane == 0) sgSums[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((sgSums[0] + sgSums[1]) + sgSums[2]) + sgSums[3];
  const float inv = rsqrt(total / float(kQsaDim) + kQsaEps);
  const float nrm = (val * inv) * normW[tid];
  rot[tid] = nrm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = nrm;
  if (tid < kQsaPairs) {
    const float ang = float(pos) * invFreq[tid];
    res = nrm * fast::cos(ang) - rot[tid + kQsaPairs] * fast::sin(ang);
  } else if (tid < 2 * kQsaPairs) {
    const uint i = tid - kQsaPairs;
    const float ang = float(pos) * invFreq[i];
    res = nrm * fast::cos(ang) + rot[i] * fast::sin(ang);
  }
  out[tid] = bfloat(res);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Commit previous step's accepted raw keys into qsaPending/qsaIndex, tape current
// step's raw keys (rounded to bf16). Threadgroup: 128 threads (one per dim).
// Also used on dense steps (no Q norm/RoPE, no current-step block pooling).
kernel void qsa_commit_dense(device const bfloat *pendingIn [[buffer(0)]], device bfloat *pendingOut [[buffer(1)]],
                             device const bfloat *prevTape [[buffer(2)]], device bfloat *curTape [[buffer(3)]],
                             device const float *kCur [[buffer(4)]], device bfloat *qsaIndex [[buffer(5)]],
                             device const float *kNorm [[buffer(6)]], device const float *invFreq [[buffer(7)]],
                             constant StepTree &step [[buffer(8)]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sgSums[4];
  threadgroup float rot[kQsaDim];
  float pend[4];
  for (uint s = 0; s < kQsaPending; ++s) pend[s] = float(pendingIn[s * kQsaDim + tid]);
  pend[3] = 0.f;
  const uint start = step.position - step.fold;
  for (uint f = 0; f < step.fold; ++f) {
    const uint pos = start + f;
    const uint slot = pos % kQsaBlock;
    pend[slot] = float(prevTape[ulong(step.folded[f]) * kQsaDim + tid]);
    if (slot == kQsaBlock - 1) {
      const float mean = (((pend[0] + pend[1]) + pend[2]) + pend[3]) * 0.25f;
      qsa_norm_rope_store(mean, kNorm, invFreq, pos - 3, qsaIndex + ulong(pos / kQsaBlock) * kQsaDim, sgSums, rot,
                          tid, sg, lane);
      pend[0] = pend[1] = pend[2] = pend[3] = 0.f;
    }
  }
  const uint openLen = step.position % kQsaBlock;
  for (uint s = 0; s < kQsaPending; ++s)
    pendingOut[s * kQsaDim + tid] = s < openLen ? bfloat(pend[s]) : bfloat(0.f);
  for (uint r = 0; r < step.rows; ++r)
    curTape[ulong(r) * kQsaDim + tid] = bfloat(kCur[ulong(r) * kQsaDim + tid]);
}

// Single-dispatch fused 8-way K-split exact BF16->FP32 K-only projection + previous-step commit.
// Grid: (33, 1), Threadgroup: 128 (4 simdgroups).
// tg 0..31: nTile = tg & 3, split = tg >> 2; full N=32 matmul2d tiles writing partials
//           part[split][row][128], last split per nTile reduces deterministically into curTape.
// tg 32: commits step.fold previous-step keys from prevTape + pendingIn into qsaIndex/pendingOut
//        in parallel with the 32 matmul2d TGs (disjoint buffers: prevTape != curTape).
template <ushort M>
inline void qsa_proj_k_commit_s8_impl(device bfloat *Wk, device bfloat *xBf, device float *part,
                                      device atomic_uint *counters, device const bfloat *pendingIn,
                                      device bfloat *pendingOut, device const bfloat *prevTape,
                                      device bfloat *curTape, device bfloat *qsaIndex, device const float *kNorm,
                                      device const float *invFreq, constant StepTree &step, uint tg, uint tid, uint sg,
                                      uint lane, threadgroup float *outTile, threadgroup uint &arrival,
                                      threadgroup float *sgSums, threadgroup float *rot) {
  if (tg == 32u) {
    float pend[4];
    for (uint s = 0; s < kQsaPending; ++s) pend[s] = float(pendingIn[s * kQsaDim + tid]);
    pend[3] = 0.f;
    const uint start = step.position - step.fold;
    for (uint f = 0; f < step.fold; ++f) {
      const uint pos = start + f;
      const uint slot = pos % kQsaBlock;
      pend[slot] = float(prevTape[ulong(step.folded[f]) * kQsaDim + tid]);
      if (slot == kQsaBlock - 1) {
        const float mean = (((pend[0] + pend[1]) + pend[2]) + pend[3]) * 0.25f;
        qsa_norm_rope_store(mean, kNorm, invFreq, pos - 3, qsaIndex + ulong(pos / kQsaBlock) * kQsaDim, sgSums, rot,
                            tid, sg, lane);
        pend[0] = pend[1] = pend[2] = pend[3] = 0.f;
      }
    }
    const uint openLen = step.position % kQsaBlock;
    for (uint s = 0; s < kQsaPending; ++s)
      pendingOut[s * kQsaDim + tid] = s < openLen ? bfloat(pend[s]) : bfloat(0.f);
    return;
  }

  constexpr ushort kN = 32;
  constexpr ushort kK = 2048;
  constexpr ushort kChunk = 256;
  const uint nTile = tg & 3u;
  const uint split = tg >> 2u;
  const uint kStart = split * kChunk;
  const uint colBase = nTile * kN;
  const uint rows = step.rows;
  device bfloat *W = Wk + ulong(colBase) * kK + kStart;

  auto xt = tensor(xBf + kStart, dextents<int, 2>{int(kChunk), int(M)}, array<int, 2>{1, int(kK)});
  auto wt = tensor(W, dextents<int, 2>{int(kChunk), int(kN)}, array<int, 2>{1, int(kK)});
  constexpr auto desc = matmul2d_descriptor(M, kN, kChunk, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto x0 = xt.template slice<kChunk, M>(0, 0);
  auto w0 = wt.template slice<kChunk, kN>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  op.run(x0, w0, acc);

  auto ot = tensor(outTile, dextents<int, 2>{int(kN), int(M)}, array<int, 2>{1, int(kN)});
  acc.store(ot.template slice<kN, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint splitStride = uint(M) * kQsaDim;
  device float *dstSplit = part + ulong(split) * splitStride;
  for (uint i = tid; i < uint(M) * uint(kN); i += 128u) {
    const uint r = i / kN;
    const uint c = i % kN;
    if (r < rows) dstSplit[ulong(r) * kQsaDim + colBase + c] = outTile[i];
  }

  device atomic_uint *counter = counters + nTile;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (arrival != 7u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

  for (uint i = tid; i < uint(M) * uint(kN); i += 128u) {
    const uint r = i / kN;
    const uint c = i % kN;
    if (r >= rows) continue;
    const ulong off = ulong(r) * kQsaDim + colBase + c;
    const float s0 = (part[off] + part[splitStride + off]) +
                     (part[2 * splitStride + off] + part[3 * splitStride + off]);
    const float s1 = (part[4 * splitStride + off] + part[5 * splitStride + off]) +
                     (part[6 * splitStride + off] + part[7 * splitStride + off]);
    curTape[off] = bfloat(s0 + s1);
  }
  if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

kernel void qsa_proj_k_commit_s8_r8(device bfloat *Wk [[buffer(0)]], device bfloat *xBf [[buffer(1)]],
                                    device float *part [[buffer(2)]], device atomic_uint *counters [[buffer(3)]],
                                    device const bfloat *pendingIn [[buffer(4)]], device bfloat *pendingOut [[buffer(5)]],
                                    device const bfloat *prevTape [[buffer(6)]], device bfloat *curTape [[buffer(7)]],
                                    device bfloat *qsaIndex [[buffer(8)]], device const float *kNorm [[buffer(9)]],
                                    device const float *invFreq [[buffer(10)]], constant StepTree &step [[buffer(11)]],
                                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float outTile[8 * 32];
  threadgroup uint arrival;
  threadgroup float sgSums[4];
  threadgroup float rot[kQsaDim];
  qsa_proj_k_commit_s8_impl<8>(Wk, xBf, part, counters, pendingIn, pendingOut, prevTape, curTape, qsaIndex, kNorm,
                               invFreq, step, tg, tid, sg, lane, outTile, arrival, sgSums, rot);
}

kernel void qsa_proj_k_commit_s8_r16(device bfloat *Wk [[buffer(0)]], device bfloat *xBf [[buffer(1)]],
                                     device float *part [[buffer(2)]], device atomic_uint *counters [[buffer(3)]],
                                     device const bfloat *pendingIn [[buffer(4)]],
                                     device bfloat *pendingOut [[buffer(5)]],
                                     device const bfloat *prevTape [[buffer(6)]], device bfloat *curTape [[buffer(7)]],
                                     device bfloat *qsaIndex [[buffer(8)]], device const float *kNorm [[buffer(9)]],
                                     device const float *invFreq [[buffer(10)]], constant StepTree &step [[buffer(11)]],
                                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float outTile[16 * 32];
  threadgroup uint arrival;
  threadgroup float sgSums[4];
  threadgroup float rot[kQsaDim];
  qsa_proj_k_commit_s8_impl<16>(Wk, xBf, part, counters, pendingIn, pendingOut, prevTape, curTape, qsaIndex, kNorm,
                                invFreq, step, tg, tid, sg, lane, outTile, arrival, sgSums, rot);
}

// Sparse-step commit + tape + current-step path-completed block keys + Q norm/RoPE.
// Grid: (1 + rows * 4, 1), Threadgroup: 128 threads.
// tg 0: commit accepted rows, write pendingOut + curTape, pool blocks completed by current step's rows.
// tg 1..rows*4: RMSNorm + RoPE + bf16 store for each (row, qsaHead).
kernel void qsa_prep_commit(device const bfloat *pendingIn [[buffer(0)]], device bfloat *pendingOut [[buffer(1)]],
                            device const bfloat *prevTape [[buffer(2)]], device bfloat *curTape [[buffer(3)]],
                            device const float *kCur [[buffer(4)]], device const float *qCur [[buffer(5)]],
                            device bfloat *qsaIndex [[buffer(6)]], device bfloat *blockKeys [[buffer(7)]],
                            device bfloat *qBfOut [[buffer(8)]], device const float *kNorm [[buffer(9)]],
                            device const float *qNorm [[buffer(10)]], device const float *invFreq [[buffer(11)]],
                            constant StepTree &step [[buffer(12)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sgSums[4];
  threadgroup float rot[kQsaDim];
  if (tg == 0) {
    float pend[4];
    for (uint s = 0; s < kQsaPending; ++s) pend[s] = float(pendingIn[s * kQsaDim + tid]);
    pend[3] = 0.f;
    const uint start = step.position - step.fold;
    for (uint f = 0; f < step.fold; ++f) {
      const uint pos = start + f;
      const uint slot = pos % kQsaBlock;
      pend[slot] = float(prevTape[ulong(step.folded[f]) * kQsaDim + tid]);
      if (slot == kQsaBlock - 1) {
        const float mean = (((pend[0] + pend[1]) + pend[2]) + pend[3]) * 0.25f;
        qsa_norm_rope_store(mean, kNorm, invFreq, pos - 3, qsaIndex + ulong(pos / kQsaBlock) * kQsaDim, sgSums, rot,
                            tid, sg, lane);
        pend[0] = pend[1] = pend[2] = pend[3] = 0.f;
      }
    }
    const uint openLen = step.position % kQsaBlock;
    for (uint s = 0; s < kQsaPending; ++s)
      pendingOut[s * kQsaDim + tid] = s < openLen ? bfloat(pend[s]) : bfloat(0.f);
    for (uint r = 0; r < step.rows; ++r)
      curTape[ulong(r) * kQsaDim + tid] = bfloat(kCur[ulong(r) * kQsaDim + tid]);
    // Pool any block completed by a row of the current step, from its own path + committed pend[].
    for (uint r = 0; r < step.rows; ++r) {
      const uint last = step.position + step.depth[r];
      if (last % kQsaBlock != kQsaBlock - 1) continue;
      const uint blkFirst = last - 3;
      float sum = 0.f;
      for (uint t = 0; t < kQsaBlock; ++t) {
        const uint p = blkFirst + t;
        if (p < step.position) {
          sum += float(bfloat(pend[t]));
        } else {
          const uint anc = step.path[r][p - step.position];
          sum += float(bfloat(kCur[ulong(anc) * kQsaDim + tid]));
        }
      }
      qsa_norm_rope_store(sum * 0.25f, kNorm, invFreq, blkFirst, blockKeys + ulong(r) * kQsaDim, sgSums, rot, tid, sg,
                          lane);
    }
    return;
  }
  const uint idx = tg - 1;
  const uint r = idx / kQsaHeads;
  const uint h = idx % kQsaHeads;
  if (r >= step.rows) return;
  const uint pos = step.position + step.depth[r];
  const float val = qCur[(ulong(r) * kQsaHeads + h) * kQsaDim + tid];
  qsa_norm_rope_store(val, qNorm, invFreq, pos, qBfOut + (ulong(r) * kQsaHeads + h) * kQsaDim, sgSums, rot, tid, sg,
                      lane);
}

// Sparse-step commit + tape + path-completed block keys + Q norm/RoPE reducing
// qsa_proj_qk_m2d_s4 partials [4][MaxRows][640] directly (0 extra dispatches).
template <uint MaxRows>
inline void qsa_prep_commit_s4_impl(device const bfloat *pendingIn, device bfloat *pendingOut,
                                    device const bfloat *prevTape, device bfloat *curTape, device const float *part,
                                    device bfloat *qsaIndex, device bfloat *blockKeys, device bfloat *qBfOut,
                                    device const float *kNorm, device const float *qNorm, device const float *invFreq,
                                    constant StepTree &step, uint tg, uint tid, uint sg, uint lane,
                                    threadgroup float *sgSums, threadgroup float *rot) {
  constexpr uint kStrideOut = 640u;
  const uint splitStride = MaxRows * kStrideOut;
  if (tg == 0) {
    float pend[4];
    for (uint s = 0; s < kQsaPending; ++s) pend[s] = float(pendingIn[s * kQsaDim + tid]);
    pend[3] = 0.f;
    const uint start = step.position - step.fold;
    for (uint f = 0; f < step.fold; ++f) {
      const uint pos = start + f;
      const uint slot = pos % kQsaBlock;
      pend[slot] = float(prevTape[ulong(step.folded[f]) * kQsaDim + tid]);
      if (slot == kQsaBlock - 1) {
        const float mean = (((pend[0] + pend[1]) + pend[2]) + pend[3]) * 0.25f;
        qsa_norm_rope_store(mean, kNorm, invFreq, pos - 3, qsaIndex + ulong(pos / kQsaBlock) * kQsaDim, sgSums, rot,
                            tid, sg, lane);
        pend[0] = pend[1] = pend[2] = pend[3] = 0.f;
      }
    }
    const uint openLen = step.position % kQsaBlock;
    for (uint s = 0; s < kQsaPending; ++s)
      pendingOut[s * kQsaDim + tid] = s < openLen ? bfloat(pend[s]) : bfloat(0.f);
    bfloat kBf[MaxRows];
    for (uint r = 0; r < step.rows; ++r) {
      const ulong off = ulong(r) * kStrideOut + 512u + tid;
      const float sum = ((part[off] + part[splitStride + off]) + part[2 * splitStride + off]) +
                        part[3 * splitStride + off];
      kBf[r] = bfloat(sum);
      curTape[ulong(r) * kQsaDim + tid] = kBf[r];
    }
    for (uint r = 0; r < step.rows; ++r) {
      const uint last = step.position + step.depth[r];
      if (last % kQsaBlock != kQsaBlock - 1) continue;
      const uint blkFirst = last - 3;
      float sum = 0.f;
      for (uint t = 0; t < kQsaBlock; ++t) {
        const uint p = blkFirst + t;
        sum += p < step.position ? float(bfloat(pend[t])) : float(kBf[step.path[r][p - step.position]]);
      }
      qsa_norm_rope_store(sum * 0.25f, kNorm, invFreq, blkFirst, blockKeys + ulong(r) * kQsaDim, sgSums, rot, tid, sg,
                          lane);
    }
    return;
  }
  const uint idx = tg - 1;
  const uint r = idx / kQsaHeads;
  const uint h = idx % kQsaHeads;
  if (r >= step.rows) return;
  const ulong off = ulong(r) * kStrideOut + h * kQsaDim + tid;
  const float val = ((part[off] + part[splitStride + off]) + part[2 * splitStride + off]) +
                    part[3 * splitStride + off];
  const uint pos = step.position + step.depth[r];
  qsa_norm_rope_store(val, qNorm, invFreq, pos, qBfOut + (ulong(r) * kQsaHeads + h) * kQsaDim, sgSums, rot, tid, sg,
                      lane);
}

kernel void qsa_prep_commit_s4_r8(device const bfloat *pendingIn [[buffer(0)]], device bfloat *pendingOut [[buffer(1)]],
                                  device const bfloat *prevTape [[buffer(2)]], device bfloat *curTape [[buffer(3)]],
                                  device const float *part [[buffer(4)]], device bfloat *qsaIndex [[buffer(5)]],
                                  device bfloat *blockKeys [[buffer(6)]], device bfloat *qBfOut [[buffer(7)]],
                                  device const float *kNorm [[buffer(8)]], device const float *qNorm [[buffer(9)]],
                                  device const float *invFreq [[buffer(10)]], constant StepTree &step [[buffer(11)]],
                                  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sgSums[4];
  threadgroup float rot[kQsaDim];
  qsa_prep_commit_s4_impl<8>(pendingIn, pendingOut, prevTape, curTape, part, qsaIndex, blockKeys, qBfOut, kNorm, qNorm,
                             invFreq, step, tg, tid, sg, lane, sgSums, rot);
}

kernel void qsa_prep_commit_s4_r16(device const bfloat *pendingIn [[buffer(0)]], device bfloat *pendingOut [[buffer(1)]],
                                   device const bfloat *prevTape [[buffer(2)]], device bfloat *curTape [[buffer(3)]],
                                   device const float *part [[buffer(4)]], device bfloat *qsaIndex [[buffer(5)]],
                                   device bfloat *blockKeys [[buffer(6)]], device bfloat *qBfOut [[buffer(7)]],
                                   device const float *kNorm [[buffer(8)]], device const float *qNorm [[buffer(9)]],
                                   device const float *invFreq [[buffer(10)]], constant StepTree &step [[buffer(11)]],
                                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sgSums[4];
  threadgroup float rot[kQsaDim];
  qsa_prep_commit_s4_impl<16>(pendingIn, pendingOut, prevTape, curTape, part, qsaIndex, blockKeys, qBfOut, kNorm,
                              qNorm, invFreq, step, tg, tid, sg, lane, sgSums, rot);
}

// MPP matmul2d block scoring over committed qsaIndex blocks + own-path blocks.
// Each threadgroup handles one tile of kQsaScoreBlocks (64) history blocks; the
// final threadgroup (tg == numHistTiles) scores the <= 4 blocks completed on each
// row's own path.
// For M <= 8 rows: single 32x64x128 matmul2d. For M <= 16 rows: two 32x64x128 halves
// reusing the staged tile_k (24 KB TG memory total).
template <uint MaxRows>
inline void qsa_score_impl(device bfloat *qBf, device const bfloat *qsaIndex, device const bfloat *blockKeys,
                           device float *scores, constant StepTree &step, constant QsaArgs &qa, uint tg, uint tid,
                           threadgroup bfloat *tileK, threadgroup float *products) {
  constexpr uint kHalfRows = 8;
  constexpr uint kM = kHalfRows * kQsaHeads; // 32
  constexpr uint kN = kQsaScoreBlocks;       // 64
  constexpr uint kD = kQsaDim;               // 128
  constexpr uint kChunks = (kD * 2) / 16;    // 16 uint4s per key

  const uint numHistTiles = (qa.historyBlocks + kN - 1) / kN;
  if (tg == numHistTiles) {
    // Score own-path completed blocks [qa.historyBlocks, complete) for each row.
    if (qa.maxComplete <= qa.historyBlocks) return;
    const uint lane = tid % 32;
    for (uint r = tid / 32; r < step.rows; r += kQsaScoreThreads / 32) {
      const uint complete = (step.position + step.depth[r] + 1) / kQsaBlock;
      for (uint blk = qa.historyBlocks; blk < complete; ++blk) {
        const uint owner = step.path[r][blk * kQsaBlock + 3 - step.position];
        device const bfloat *kb = blockKeys + ulong(owner) * kD;
        float s = 0.f;
        for (uint h = 0; h < kQsaHeads; ++h) {
          device const bfloat *qb = qBf + (ulong(r) * kQsaHeads + h) * kD;
          float part = 0.f;
          for (uint d = lane; d < kD; d += 32) part = fma(float(qb[d]), float(kb[d]), part);
          const float dot = simd_sum(part);
          if (dot > 0.f) s += dot;
        }
        if (lane == 0) scores[ulong(r) * qa.scoreStride + blk] = s * kQsaInvSqrtDim;
      }
    }
    return;
  }
  if (tg > numHistTiles) return;

  const uint block0 = tg * kN;
  if (block0 >= qa.historyBlocks) return;

  // Stage kN pooled keys [64][128] into threadgroup memory (16 KB).
  for (uint c = tid; c < kN * kChunks; c += kQsaScoreThreads) {
    const uint bLocal = c / kChunks;
    const uint blk = block0 + bLocal;
    uint4 data = uint4(0);
    if (blk < qa.historyBlocks)
      data = reinterpret_cast<device const uint4 *>(qsaIndex + ulong(blk) * kD)[c % kChunks];
    reinterpret_cast<threadgroup uint4 *>(tileK)[c] = data;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(kM, kN, kD, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<kQsaScoreThreads / 32>> product;
  auto kt = tensor(tileK, dextents<int, 2>{int(kD), int(kN)}, array<int, 2>{1, int(kD)});
  auto k0 = kt.template slice<kD, kN>(0, 0);
  auto pt = tensor(products, dextents<int, 2>{int(kN), int(kM)}, array<int, 2>{1, int(kN)});

  constexpr uint kParts = MaxRows / kHalfRows;
  for (uint part = 0; part < kParts; ++part) {
    const uint row0 = part * kHalfRows;
    if (row0 >= step.rows) break;
    auto qt = tensor(qBf + ulong(row0) * kQsaHeads * kD,
                     dextents<int, 2>{int(kD), int(kM)}, array<int, 2>{1, int(kD)});
    auto q0 = qt.template slice<kD, kM>(0, 0);
    auto dots = product.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    product.run(q0, k0, dots);
    dots.store(pt.template slice<kN, kM>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint kGroupsPerRow = kN / 4; // 16 float4s per row
    constexpr uint kTotalGroups = kHalfRows * kGroupsPerRow; // 128
    if (tid < kTotalGroups) {
      const uint rl = tid / kGroupsPerRow;
      const uint g = tid % kGroupsPerRow;
      const uint r = row0 + rl;
      if (r < step.rows) {
        const uint blk = block0 + g * 4;
        if (blk < qa.historyBlocks) {
          threadgroup const float4 *p4 = reinterpret_cast<threadgroup const float4 *>(products);
          float4 acc = max(p4[(rl * kQsaHeads + 0) * kGroupsPerRow + g], 0.0f) +
                       max(p4[(rl * kQsaHeads + 1) * kGroupsPerRow + g], 0.0f) +
                       max(p4[(rl * kQsaHeads + 2) * kGroupsPerRow + g], 0.0f) +
                       max(p4[(rl * kQsaHeads + 3) * kGroupsPerRow + g], 0.0f);
          acc *= kQsaInvSqrtDim;
          device float *dst = scores + ulong(r) * qa.scoreStride + blk;
          if ((qa.scoreStride & 3u) == 0 && blk + 4 <= qa.historyBlocks) {
            *reinterpret_cast<device float4 *>(dst) = acc;
          } else {
            dst[0] = acc.x;
            if (blk + 1 < qa.historyBlocks) dst[1] = acc.y;
            if (blk + 2 < qa.historyBlocks) dst[2] = acc.z;
            if (blk + 3 < qa.historyBlocks) dst[3] = acc.w;
          }
        }
      }
    }
    if (part + 1 < kParts) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void qsa_score_r8(device bfloat *qBf [[buffer(0)]], device const bfloat *qsaIndex [[buffer(1)]],
                         device const bfloat *blockKeys [[buffer(2)]], device float *scores [[buffer(3)]],
                         constant QsaStepArgs &sa [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup bfloat tileK[kQsaScoreBlocks * kQsaDim];
  threadgroup float products[8 * kQsaHeads * kQsaScoreBlocks];
  qsa_score_impl<8>(qBf, qsaIndex, blockKeys, scores, sa.step, sa.qa, tg, tid, tileK, products);
}

kernel void qsa_score_r16(device bfloat *qBf [[buffer(0)]], device const bfloat *qsaIndex [[buffer(1)]],
                          device const bfloat *blockKeys [[buffer(2)]], device float *scores [[buffer(3)]],
                          constant QsaStepArgs &sa [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup bfloat tileK[kQsaScoreBlocks * kQsaDim];
  threadgroup float products[8 * kQsaHeads * kQsaScoreBlocks];
  qsa_score_impl<16>(qBf, qsaIndex, blockKeys, scores, sa.step, sa.qa, tg, tid, tileK, products);
}

// Radix-select scratch: 31,796 bytes (fits 32 KiB threadgroup memory).
struct QsaThreshold {
  uint bin;
  uint wanted;
  uint all;
  uint count;
};

struct QsaSelectScratch {
  atomic_uint histogram[kQsaSelectBins];
  uint2 candidates[kQsaCandidates];
  atomic_uint candidateCount;
  uint simdCounts[kQsaSelectThreads / 32];
  QsaThreshold threshold;
};
static_assert(sizeof(QsaSelectScratch) <= 32768, "QsaSelectScratch exceeds 32 KiB");

inline uint qsa_score_bits(float v) {
  const uint u = as_type<uint>(v);
  return u == 0x80000000u ? 0u : u;
}

inline uint qsa_sg_offset(threadgroup const uint *counts, uint lane, uint sg) {
  const uint n = lane < (kQsaSelectThreads / 32u) ? counts[lane] : 0u;
  return simd_shuffle(simd_prefix_exclusive_sum(n), ushort(sg));
}

inline void qsa_find_threshold(threadgroup QsaSelectScratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  constexpr uint kRun = kQsaSelectBins / kQsaSelectThreads; // 16
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1 - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint inc = simd_prefix_inclusive_sum(local);
  if (lane == 31) x.simdCounts[sg] = inc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inc - local + qsa_sg_offset(x.simdCounts, lane, sg);
  if (above < wanted && above + local >= wanted) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold = {bins - 1 - (tid * kRun + j), wanted - above, run[j] == wanted - above, run[j]};
        break;
      }
      above += run[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void qsa_fast_threshold(threadgroup QsaSelectScratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  const uint cnt = tid < bins ? atomic_load_explicit(&x.histogram[bins - 1 - tid], memory_order_relaxed) : 0u;
  const uint inc = simd_prefix_inclusive_sum(cnt);
  if (lane == 31) x.simdCounts[sg] = inc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint above = inc - cnt + qsa_sg_offset(x.simdCounts, lane, sg);
  if (above < wanted && above + cnt >= wanted)
    x.threshold = {bins - 1 - tid, wanted - above, cnt == wanted - above, cnt};
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool Ties>
inline void qsa_candidate_passes(threadgroup uint2 *cands, uint count, int high, uint equal, uint equalMask,
                                 thread uint &prefix, thread uint &prefixMask, thread uint &wanted, thread bool &all,
                                 threadgroup QsaSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBits = 8;
  for (; high >= 0 && !all; high -= int(kBits)) {
    const uint width = min(kBits, uint(high) + 1);
    const uint shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    if (tid < bins) atomic_store_explicit(&x.histogram[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += kQsaSelectThreads) {
      const uint2 c = cands[i];
      const uint key = Ties ? (0x7fffffffu - c.y) : c.x;
      if ((c.x & equalMask) == equal && (key & prefixMask) == prefix)
        atomic_fetch_add_explicit(&x.histogram[(key >> shift) & (bins - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_fast_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefixMask |= (bins - 1) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0;
  }
}

// Per-row top-512 radix select (earliest-block tie-break) + tail block + ascending compaction.
// Grid: (rows, 1), Threadgroup: 256.
kernel void qsa_select_compact(device const float *scores [[buffer(0)]], device uint *mask [[buffer(1)]],
                               device uint *list [[buffer(2)]], device uint *counts [[buffer(3)]],
                               constant QsaStepArgs &sa [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  constant StepTree &step = sa.step;
  constant QsaArgs &qa = sa.qa;
  threadgroup QsaSelectScratch x;
  if (r >= step.rows) return;
  const uint complete = (step.position + step.depth[r] + 1) / kQsaBlock;
  device uint *rowList = list + ulong(r) * kQsaMaxSelected;

  if (complete <= kQsaTopBlocks) {
    const uint n = complete + 1;
    for (uint b = tid; b < n; b += kQsaSelectThreads) rowList[b] = b;
    if (tid == 0) counts[r] = n;
    return;
  }

  device const float *s = scores + ulong(r) * qa.scoreStride;
  device uint *bits = mask + ulong(r) * qa.maskWords;
  const uint words = min(qa.maskWords, (complete / 32) + 1);
  constexpr uint kShift0 = 31 - kQsaSelectBits; // 19
  constexpr uint kSimdgroups = kQsaSelectThreads / 32;

  // First radix pass over bits [30..19].
  for (uint i = tid; i < kQsaSelectBins; i += kQsaSelectThreads)
    atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < complete; b += kQsaSelectThreads) {
    const uint v = qsa_score_bits(s[b]);
    atomic_fetch_add_explicit(&x.histogram[(v >> kShift0) & (kQsaSelectBins - 1)], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  qsa_find_threshold(x, kQsaSelectBins, kQsaTopBlocks, tid, lane, sg);
  const QsaThreshold thr = x.threshold;
  const uint bin0 = thr.bin;
  uint prefix = bin0 << kShift0;
  uint prefixMask = (kQsaSelectBins - 1) << kShift0;
  uint wanted = thr.wanted;
  bool all = thr.all != 0;

  if (all || thr.count <= kQsaCandidates) {
    if (!all && tid == 0) atomic_store_explicit(&x.candidateCount, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = (words + kSimdgroups - 1) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      const uint v = b < complete ? qsa_score_bits(s[b]) : 0u;
      const uint top = (v >> kShift0) & (kQsaSelectBins - 1);
      const bool take = b < complete && (all ? top >= bin0 : top > bin0);
      uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (w == complete / 32) word |= 1u << (complete % 32);
      if (lane == 0) bits[w] = word;
      if (!all && b < complete && top == bin0)
        x.candidates[atomic_fetch_add_explicit(&x.candidateCount, 1u, memory_order_relaxed)] = uint2(v, b);
    }
    if (!all) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint candCount = atomic_load_explicit(&x.candidateCount, memory_order_relaxed);
      qsa_candidate_passes<false>(x.candidates, candCount, 30 - int(kQsaSelectBits), 0u, 0u, prefix, prefixMask,
                                  wanted, all, x, tid, lane, sg);
      uint earliest = 0, earliestMask = 0;
      if (!all)
        qsa_candidate_passes<true>(x.candidates, candCount, 30, prefix, prefixMask, earliest, earliestMask, wanted,
                                   all, x, tid, lane, sg);
      threadgroup_barrier(mem_flags::mem_device);
      device atomic_uint *abits = reinterpret_cast<device atomic_uint *>(bits);
      for (uint i = tid; i < candCount; i += kQsaSelectThreads) {
        const uint2 c = x.candidates[i];
        const uint v = c.x & prefixMask;
        if (v > prefix || (v == prefix && ((0x7fffffffu - c.y) & earliestMask) >= earliest))
          atomic_fetch_or_explicit(&abits[c.y / 32], 1u << (c.y % 32), memory_order_relaxed);
      }
    }
  } else {
    // Fallback when > 1920 scores share the top 12-bit bin: scan scores again.
    for (int high = 30 - int(kQsaSelectBits); high >= 0 && !all; high -= int(kQsaSelectBits)) {
      const uint width = min(kQsaSelectBits, uint(high) + 1);
      const uint shift = uint(high) + 1 - width;
      const uint bins = 1u << width;
      for (uint i = tid; i < bins; i += kQsaSelectThreads)
        atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += kQsaSelectThreads) {
        const uint v = qsa_score_bits(s[b]);
        if ((v & prefixMask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_find_threshold(x, bins, wanted, tid, lane, sg);
      prefix |= x.threshold.bin << shift;
      prefixMask |= (bins - 1) << shift;
      wanted = x.threshold.wanted;
      all = x.threshold.all != 0;
    }
    const uint per = (words + kSimdgroups - 1) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
    uint before = 0;
    if (!all) {
      uint eq = 0;
      for (uint w = w0; w < w1; ++w) {
        const uint b = w * 32 + lane;
        eq += (b < complete && (qsa_score_bits(s[b]) & prefixMask) == prefix) ? 1u : 0u;
      }
      eq = simd_sum(eq);
      if (lane == 0) x.simdCounts[sg] = eq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      before += qsa_sg_offset(x.simdCounts, lane, sg);
    }
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      const uint v = b < complete ? (qsa_score_bits(s[b]) & prefixMask) : 0u;
      const bool equal = b < complete && v == prefix;
      const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
      const bool take =
          (b < complete && v > prefix) || (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
      uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (w == complete / 32) word |= 1u << (complete % 32);
      if (lane == 0) bits[w] = word;
      before += popcount(equals);
    }
  }

  // Compact bitmap words into strictly ascending block indices in rowList[0..512].
  threadgroup_barrier(mem_flags::mem_device);
  uint outOff = 0;
  for (uint base = 0; base < words; base += kQsaSelectThreads) {
    const uint w = base + tid;
    const uint word = w < words ? bits[w] : 0u;
    const uint cnt = popcount(word);
    const uint inc = simd_prefix_inclusive_sum(cnt);
    if (lane == 31) x.simdCounts[sg] = inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sgVal = lane < kSimdgroups ? x.simdCounts[lane] : 0u;
    uint pos = outOff + (inc - cnt) + simd_shuffle(simd_prefix_exclusive_sum(sgVal), ushort(sg));
    outOff += simd_sum(sgVal);
    for (uint m = word; m; m &= m - 1) {
      const uint bit = ctz(m);
      if (pos < kQsaMaxSelected) rowList[pos++] = w * 32 + bit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) counts[r] = min(outOff, uint(kQsaMaxSelected));
}

// Sparse GQA-8 attention decode over each row's selected ascending block list.
// 1 threadgroup = (row r, KV head kh, split s), 256 threads = 8 simdgroups.
// Processes 2 blocks (8 tokens) per tile using the same char4 TG tile and online
// softmax math as attn_decode_gqa8.
kernel void attn_decode_qsa_gqa8(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                                 device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                                 device const float *vScales [[buffer(4)]], device const uint *qsaList [[buffer(5)]],
                                 device const uint *qsaCounts [[buffer(6)]], device float *part [[buffer(7)]],
                                 constant QsaStepArgs &sa [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constant StepTree &step = sa.step;
  constant QsaArgs &qa = sa.qa;
  threadgroup char4 kTile[8 * 64];
  threadgroup char4 vTile[8 * 64];
  threadgroup float kSc[8];
  threadgroup float vSc[8];

  const uint r = tg.x, kh = tg.y, qh = kh * 8 + sg;
  const uint bStart = tg.z * qa.blocksPerSplit;
  const uint count = qsaCounts[r];
  if (bStart >= count) return;
  const uint bEnd = min(count, bStart + qa.blocksPerSplit);
  const uint last = step.position + step.depth[r];
  device const uint *rowList = qsaList + ulong(r) * kQsaMaxSelected;

  const auto slotOf = [&](uint p) -> ulong {
    return p < step.position ? p : step.position + step.path[r][p - step.position];
  };

  device const float4 *qr4 = reinterpret_cast<device const float4 *>(qIn + ulong(r) * 4096 + qh * 256);
  const float4 q0 = qr4[lane * 2];
  const float4 q1 = qr4[lane * 2 + 1];

  float m = -INFINITY, l = 0.f;
  float4 O0 = float4(0.f), O1 = float4(0.f);

  for (uint bBase = bStart; bBase < bEnd; bBase += 2) {
    const uint nBlk = min(2u, bEnd - bBase);
    // Load up to 8 tokens (2 blocks * 4 tokens) cooperatively across the 8 simdgroups.
    const uint blkIdx = bBase + (sg >> 2);
    const uint inBlk = sg & 3u;
    bool valid = false;
    if ((sg >> 2) < nBlk) {
      const uint tok = rowList[blkIdx] * kQsaBlock + inBlk;
      if (tok <= last) {
        valid = true;
        const ulong slot = slotOf(tok);
        const ulong kvOff = (slot * 2 + kh) * 64;
        device const char4 *kc4 = reinterpret_cast<device const char4 *>(kCodes) + kvOff;
        device const char4 *vc4 = reinterpret_cast<device const char4 *>(vCodes) + kvOff;
        kTile[sg * 64 + lane * 2] = kc4[lane * 2];
        kTile[sg * 64 + lane * 2 + 1] = kc4[lane * 2 + 1];
        vTile[sg * 64 + lane * 2] = vc4[lane * 2];
        vTile[sg * 64 + lane * 2 + 1] = vc4[lane * 2 + 1];
        if (lane == 0) {
          kSc[sg] = kScales[slot * 2 + kh] * 0.0625f;
          vSc[sg] = vScales[slot * 2 + kh];
        }
      }
    }
    if (!valid && lane == 0) {
      kSc[sg] = 0.f;
      vSc[sg] = 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask of active tokens within this 8-token tile (computed cheaply from rowList).
    uint validMask = 0;
    for (uint t = 0; t < nBlk * kQsaBlock; ++t) {
      const uint tok = rowList[bBase + (t >> 2)] * kQsaBlock + (t & 3u);
      if (tok <= last) validMask |= 1u << t;
    }
    if (validMask) {
      float sc[8];
      float tileMax = -INFINITY;
      for (uint t = 0; t < nBlk * kQsaBlock; ++t) {
        if ((validMask & (1u << t)) == 0) {
          sc[t] = -INFINITY;
          continue;
        }
        const char4 k0 = kTile[t * 64 + lane * 2];
        const char4 k1 = kTile[t * 64 + lane * 2 + 1];
        const float dd = dot(q0, float4(k0)) + dot(q1, float4(k1));
        const float s = simd_sum(dd) * kSc[t];
        sc[t] = s;
        tileMax = max(tileMax, s);
      }
      const float mNew = max(m, tileMax);
      const float rs = (mNew == -INFINITY || mNew == m) ? 1.f : fast::exp(m - mNew);
      l *= rs;
      O0 *= rs;
      O1 *= rs;
      for (uint t = 0; t < nBlk * kQsaBlock; ++t) {
        if ((validMask & (1u << t)) == 0) continue;
        const float p = fast::exp(sc[t] - mNew);
        l += p;
        const float pt = qsa_bf16r(p * vSc[t]);
        const char4 v0 = vTile[t * 64 + lane * 2];
        const char4 v1 = vTile[t * 64 + lane * 2 + 1];
        O0 = fma(float4(v0), pt, O0);
        O1 = fma(float4(v1), pt, O1);
      }
      m = mNew;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float *out = part + ((ulong(r) * 16 + qh) * kAttnMaxSplits + tg.z) * kAttnPart;
  if (lane == 0) out[0] = m, out[1] = l;
  device float4 *op4 = reinterpret_cast<device float4 *>(out + 2);
  op4[lane * 2] = O0;
  op4[lane * 2 + 1] = O1;
}

// Merges attn_decode_qsa_gqa8 splits in split order and writes gated gOut + gOutBf.
// Grid: (rows, 16), Threadgroup: 32.
kernel void attn_combine_qsa_f4(device const float *part [[buffer(0)]], device const float *Q [[buffer(1)]],
                                device const uint *qsaCounts [[buffer(2)]], device float *gOut [[buffer(3)]],
                                device bfloat *gOutBf [[buffer(4)]], constant QsaArgs &qa [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, qh = tg.y;
  const uint splits = (qsaCounts[r] + qa.blocksPerSplit - 1) / qa.blocksPerSplit;
  device const float *in = part + (ulong(r) * 16 + qh) * kAttnMaxSplits * kAttnPart;
  float M = -INFINITY;
  for (uint s = 0; s < splits; ++s) M = max(M, in[s * kAttnPart]);
  float l = 0.f;
  float4 O0 = float4(0.f), O1 = float4(0.f);
  for (uint s = 0; s < splits; ++s) {
    device const float *ps = in + s * kAttnPart;
    const float w = (ps[0] == -INFINITY) ? 0.f : fast::exp(ps[0] - M);
    l += ps[1] * w;
    device const float4 *p4 = reinterpret_cast<device const float4 *>(ps + 2);
    O0 += p4[lane * 2] * w;
    O1 += p4[lane * 2 + 1] * w;
  }
  device const float4 *g4 = reinterpret_cast<device const float4 *>(Q + ulong(r) * 8192 + qh * 512 + 256);
  const float4 gate0 = g4[lane * 2];
  const float4 gate1 = g4[lane * 2 + 1];
  const float4 att0 = float4(qsa_bf16r(O0.x / l), qsa_bf16r(O0.y / l), qsa_bf16r(O0.z / l), qsa_bf16r(O0.w / l));
  const float4 att1 = float4(qsa_bf16r(O1.x / l), qsa_bf16r(O1.y / l), qsa_bf16r(O1.z / l), qsa_bf16r(O1.w / l));
  const bfloat4 b0 = bfloat4(bfloat(att0.x * qsa_sigm(gate0.x)), bfloat(att0.y * qsa_sigm(gate0.y)),
                             bfloat(att0.z * qsa_sigm(gate0.z)), bfloat(att0.w * qsa_sigm(gate0.w)));
  const bfloat4 b1 = bfloat4(bfloat(att1.x * qsa_sigm(gate1.x)), bfloat(att1.y * qsa_sigm(gate1.y)),
                             bfloat(att1.z * qsa_sigm(gate1.z)), bfloat(att1.w * qsa_sigm(gate1.w)));
  device float4 *out4 = reinterpret_cast<device float4 *>(gOut + ulong(r) * 4096 + qh * 256);
  device bfloat4 *outBf4 = reinterpret_cast<device bfloat4 *>(gOutBf + ulong(r) * 4096 + qh * 256);
  out4[lane * 2] = float4(b0);
  out4[lane * 2 + 1] = float4(b1);
  outBf4[lane * 2] = b0;
  outBf4[lane * 2 + 1] = b1;
}

// Sparse GQA-8 attention decode using Metal 4 matmul2d (M=8 query heads, N=32
// tokens = 8 blocks per step, D=256). Stages int8 keys/values directly (8 KB),
// overlapping the value gather with online softmax.
// Grid: (rows, 2, splits), Threadgroup: 256 (8 simdgroups).
kernel void attn_decode_qsa_m2d(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                                device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                                device const float *vScales [[buffer(4)]], device const uint *qsaList [[buffer(5)]],
                                device const uint *qsaCounts [[buffer(6)]], device float *part [[buffer(7)]],
                                constant QsaStepArgs &sa [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  constexpr ushort kM = 8;
  constexpr ushort kStepBlocks = 8;
  constexpr ushort kN = kStepBlocks * kQsaBlock; // 32 tokens
  constexpr ushort kD = 256;
  constexpr uint kRowChunks = kD / 16; // 16 uint4s per token row

  threadgroup bfloat qStage[kM * kD];       // 4096 B
  threadgroup int8_t kvStage[kN * kD];      // 8192 B (keys, then values)
  threadgroup float kSc[kN];                // 128 B
  threadgroup float vSc[kN];                // 128 B
  threadgroup uint slots[kN];               // 128 B
  threadgroup uint validTok[kN];            // 128 B
  threadgroup uint allValidTg;              // 4 B
  threadgroup float scores[kM * kN];        // 1024 B
  threadgroup bfloat probs[kM * kN];        // 512 B
  threadgroup float rowMax[kM];             // 32 B
  threadgroup float rowSum[kM];             // 32 B
  threadgroup float rowScale[kM];           // 32 B
  threadgroup atomic_uint needRescale;      // 4 B

  constant StepTree &step = sa.step;
  constant QsaArgs &qa = sa.qa;
  const uint r = tg.x, kh = tg.y;
  const uint bStart = tg.z * qa.blocksPerSplit;
  const uint count = qsaCounts[r];
  if (bStart >= count) return;
  const uint bEnd = min(count, bStart + qa.blocksPerSplit);
  const uint last = step.position + step.depth[r];
  device const uint *rowList = qsaList + ulong(r) * kQsaMaxSelected;

  // Stage row r's 8 query heads as bf16 (qIn values are already bf16-rounded).
  device const float *qr = qIn + ulong(r) * 4096 + kh * 8 * kD;
  for (uint i = tid; i < uint(kM) * kD; i += 256) qStage[i] = bfloat(qr[i]);
  if (tid < kM) {
    rowMax[tid] = -INFINITY;
    rowSum[tid] = 0.f;
    rowScale[tid] = 1.f;
  }

  auto qt = tensor(qStage, dextents<int, 2>{int(kD), int(kM)}, array<int, 2>{1, int(kD)});
  auto kt = tensor(kvStage, dextents<int, 2>{int(kD), int(kN)}, array<int, 2>{1, int(kD)});
  auto vt = tensor(kvStage, dextents<int, 2>{int(kD), int(kN)}, array<int, 2>{1, int(kD)});
  auto st = tensor(scores, dextents<int, 2>{int(kN), int(kM)}, array<int, 2>{1, int(kN)});
  auto pt = tensor(probs, dextents<int, 2>{int(kN), int(kM)}, array<int, 2>{1, int(kN)});

  auto q0 = qt.template slice<kD, kM>(0, 0);
  auto k0 = kt.template slice<kD, kN>(0, 0);
  auto p0 = pt.template slice<kN, kM>(0, 0);
  auto v0 = vt.template slice<kD, kN>(0, 0);

  constexpr auto qkDesc = matmul2d_descriptor(kM, kN, kD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc =
      matmul2d_descriptor(kM, kD, kN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qkOp;
  matmul2d<pvDesc, execution_simdgroups<8>> pvOp;
  auto running = pvOp.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(kM) * kD;
#pragma unroll
  for (ushort idx = 0; idx < running.get_capacity(); ++idx)
    if (runningFull || running.is_valid_element(idx)) running[idx] = 0.f;

  device const uint4 *k4 = reinterpret_cast<device const uint4 *>(kCodes);
  device const uint4 *v4 = reinterpret_cast<device const uint4 *>(vCodes);

  for (uint bBase = bStart; bBase < bEnd; bBase += kStepBlocks) {
    const uint nBlk = min(uint(kStepBlocks), bEnd - bBase);
    // Compute token slots and scales once per 32-token tile.
    if (tid == 0) {
      atomic_store_explicit(&needRescale, 0u, memory_order_relaxed);
      allValidTg = (nBlk == kStepBlocks && rowList[bBase + kStepBlocks - 1] * kQsaBlock + 3 <= last) ? 1u : 0u;
    }
    if (tid < kN) {
      const uint bi = tid >> 2;
      const uint inBlk = tid & 3u;
      uint ok = 0;
      uint sl = 0;
      float ks = 0.f, vs = 0.f;
      if (bi < nBlk) {
        const uint tok = rowList[bBase + bi] * kQsaBlock + inBlk;
        if (tok <= last) {
          ok = 1;
          sl = tok < step.position ? tok : (step.position + step.path[r][tok - step.position]);
          ks = kScales[ulong(sl) * 2 + kh] * 0.0625f;
          vs = vScales[ulong(sl) * 2 + kh];
        }
      }
      validTok[tid] = ok;
      slots[tid] = sl;
      kSc[tid] = ks;
      vSc[tid] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool allValid = allValidTg != 0;

    // Gather keys into kvStage (2 uint4 = 32 bytes per thread).
    if (allValid) {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] = k4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col];
      }
    } else {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] =
            validTok[tok] ? k4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col] : uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // QK^T: [8][256] bf16 x [32][256] int8 -> [8][32] fp32.
    auto stepScores = qkOp.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    qkOp.run(q0, k0, stepScores);
    stepScores.store(st.template slice<kN, kM>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap: gather values into kvStage while computing online softmax over scores.
    if (allValid) {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] = v4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col];
      }
    } else {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] =
            validTok[tok] ? v4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col] : uint4(0);
      }
    }

    // Online softmax: 1 simdgroup (32 lanes) per query head, 1 token per lane.
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool ok = allValid || (validTok[lane] != 0);
    const float sc = ok ? scores[sg * kN + lane] * kSc[lane] : -INFINITY;
    const float prevM = rowMax[sg];
    const float mNew = max(prevM, simd_max(sc));
    const float rs = (mNew == -INFINITY || mNew == prevM) ? 1.f : fast::exp(prevM - mNew);
    const float p = ok ? fast::exp(sc - mNew) : 0.f;
    const float pSum = simd_sum(p);
    probs[sg * kN + lane] = bfloat(ok ? p * vSc[lane] : 0.f);
    if (lane == 0) {
      rowMax[sg] = mNew;
      rowSum[sg] = rowSum[sg] * rs + pSum;
      rowScale[sg] = rs;
      if (rs != 1.f) atomic_store_explicit(&needRescale, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&needRescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort idx = 0; idx < running.get_capacity(); ++idx) {
        if (!runningFull && !running.is_valid_element(idx)) continue;
        auto coords = running.get_multidimensional_index(idx);
        running[idx] *= rowScale[coords[1]];
      }
    }
    // PV: [8][32] bf16 x [32][256] int8 -> accumulate into [8][256] fp32.
    pvOp.run(p0, v0, running);
    if (bBase + kStepBlocks < bEnd) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write partial outputs [kM][kD] using scores/stage? Store row-by-row via temp or direct device tensor.
  device float *baseOut = part + ((ulong(r) * 16 + kh * 8) * kAttnMaxSplits + tg.z) * kAttnPart;
  auto ot = tensor(baseOut + 2, dextents<int, 2>{int(kD), int(kM)}, array<int, 2>{1, int(kAttnMaxSplits * kAttnPart)});
  running.store(ot.template slice<kD, kM>(0, 0));
  if (tid < kM) {
    device float *hdr = baseOut + ulong(tid) * kAttnMaxSplits * kAttnPart;
    hdr[0] = rowMax[tid];
    hdr[1] = rowSum[tid];
  }
}

// 64-token tile (16 blocks/step) variant of attn_decode_qsa_m2d: halves barrier
// rounds and online-softmax rescales while fitting inside 24 KiB TG memory.
kernel void attn_decode_qsa_m2d_b16(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                                    device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                                    device const float *vScales [[buffer(4)]], device const uint *qsaList [[buffer(5)]],
                                    device const uint *qsaCounts [[buffer(6)]], device float *part [[buffer(7)]],
                                    constant QsaStepArgs &sa [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  constexpr ushort kM = 8;
  constexpr ushort kStepBlocks = 16;
  constexpr ushort kN = kStepBlocks * kQsaBlock; // 64 tokens
  constexpr ushort kD = 256;
  constexpr uint kRowChunks = kD / 16; // 16 uint4s per token row

  threadgroup bfloat qStage[kM * kD];       // 4096 B
  threadgroup int8_t kvStage[kN * kD];      // 16384 B (keys, then values)
  threadgroup float kSc[kN];                // 256 B
  threadgroup float vSc[kN];                // 256 B
  threadgroup uint slots[kN];               // 256 B
  threadgroup uint validTok[kN];            // 256 B
  threadgroup uint allValidTg;              // 4 B
  threadgroup float scores[kM * kN];        // 2048 B
  threadgroup bfloat probs[kM * kN];        // 1024 B
  threadgroup float rowMax[kM];             // 32 B
  threadgroup float rowSum[kM];             // 32 B
  threadgroup float rowScale[kM];           // 32 B
  threadgroup atomic_uint needRescale;      // 4 B

  constant StepTree &step = sa.step;
  constant QsaArgs &qa = sa.qa;
  const uint r = tg.x, kh = tg.y;
  const uint bStart = tg.z * qa.blocksPerSplit;
  const uint count = qsaCounts[r];
  if (bStart >= count) return;
  const uint bEnd = min(count, bStart + qa.blocksPerSplit);
  const uint last = step.position + step.depth[r];
  device const uint *rowList = qsaList + ulong(r) * kQsaMaxSelected;

  device const float *qr = qIn + ulong(r) * 4096 + kh * 8 * kD;
  for (uint i = tid; i < uint(kM) * kD; i += 256) qStage[i] = bfloat(qr[i]);
  if (tid < kM) {
    rowMax[tid] = -INFINITY;
    rowSum[tid] = 0.f;
    rowScale[tid] = 1.f;
  }

  auto qt = tensor(qStage, dextents<int, 2>{int(kD), int(kM)}, array<int, 2>{1, int(kD)});
  auto kt = tensor(kvStage, dextents<int, 2>{int(kD), int(kN)}, array<int, 2>{1, int(kD)});
  auto vt = tensor(kvStage, dextents<int, 2>{int(kD), int(kN)}, array<int, 2>{1, int(kD)});
  auto st = tensor(scores, dextents<int, 2>{int(kN), int(kM)}, array<int, 2>{1, int(kN)});
  auto pt = tensor(probs, dextents<int, 2>{int(kN), int(kM)}, array<int, 2>{1, int(kN)});

  auto q0 = qt.template slice<kD, kM>(0, 0);
  auto k0 = kt.template slice<kD, kN>(0, 0);
  auto p0 = pt.template slice<kN, kM>(0, 0);
  auto v0 = vt.template slice<kD, kN>(0, 0);

  constexpr auto qkDesc = matmul2d_descriptor(kM, kN, kD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc =
      matmul2d_descriptor(kM, kD, kN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qkOp;
  matmul2d<pvDesc, execution_simdgroups<8>> pvOp;
  auto running = pvOp.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
  const bool runningFull = uint(running.get_capacity()) * 256u == uint(kM) * kD;
#pragma unroll
  for (ushort idx = 0; idx < running.get_capacity(); ++idx)
    if (runningFull || running.is_valid_element(idx)) running[idx] = 0.f;

  device const uint4 *k4 = reinterpret_cast<device const uint4 *>(kCodes);
  device const uint4 *v4 = reinterpret_cast<device const uint4 *>(vCodes);

  for (uint bBase = bStart; bBase < bEnd; bBase += kStepBlocks) {
    const uint nBlk = min(uint(kStepBlocks), bEnd - bBase);
    if (tid == 0) {
      atomic_store_explicit(&needRescale, 0u, memory_order_relaxed);
      allValidTg = (nBlk == kStepBlocks && rowList[bBase + kStepBlocks - 1] * kQsaBlock + 3 <= last) ? 1u : 0u;
    }
    if (tid < kN) {
      const uint bi = tid >> 2;
      const uint inBlk = tid & 3u;
      uint ok = 0;
      uint sl = 0;
      float ks = 0.f, vs = 0.f;
      if (bi < nBlk) {
        const uint tok = rowList[bBase + bi] * kQsaBlock + inBlk;
        if (tok <= last) {
          ok = 1;
          sl = tok < step.position ? tok : (step.position + step.path[r][tok - step.position]);
          ks = kScales[ulong(sl) * 2 + kh] * 0.0625f;
          vs = vScales[ulong(sl) * 2 + kh];
        }
      }
      validTok[tid] = ok;
      slots[tid] = sl;
      kSc[tid] = ks;
      vSc[tid] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool allValid = allValidTg != 0;

    if (allValid) {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] = k4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col];
      }
    } else {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] =
            validTok[tok] ? k4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col] : uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto stepScores = qkOp.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    qkOp.run(q0, k0, stepScores);
    stepScores.store(st.template slice<kN, kM>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (allValid) {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] = v4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col];
      }
    } else {
#pragma unroll
      for (uint c = tid; c < uint(kN) * kRowChunks; c += 256) {
        const uint tok = c >> 4;
        const uint col = c & 15u;
        reinterpret_cast<threadgroup uint4 *>(kvStage)[c] =
            validTok[tok] ? v4[(ulong(slots[tok]) * 2 + kh) * kRowChunks + col] : uint4(0);
      }
    }

    // Online softmax: 1 simdgroup (32 lanes) per query head, 2 tokens per lane.
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint t0 = lane, t1 = lane + 32;
    const bool ok0 = allValid || (validTok[t0] != 0);
    const bool ok1 = allValid || (validTok[t1] != 0);
    const float sc0 = ok0 ? scores[sg * kN + t0] * kSc[t0] : -INFINITY;
    const float sc1 = ok1 ? scores[sg * kN + t1] * kSc[t1] : -INFINITY;
    const float prevM = rowMax[sg];
    const float mNew = max(prevM, simd_max(max(sc0, sc1)));
    const float rs = (mNew == -INFINITY || mNew == prevM) ? 1.f : fast::exp(prevM - mNew);
    const float p0v = ok0 ? fast::exp(sc0 - mNew) : 0.f;
    const float p1v = ok1 ? fast::exp(sc1 - mNew) : 0.f;
    const float pSum = simd_sum(p0v + p1v);
    probs[sg * kN + t0] = bfloat(ok0 ? p0v * vSc[t0] : 0.f);
    probs[sg * kN + t1] = bfloat(ok1 ? p1v * vSc[t1] : 0.f);
    if (lane == 0) {
      rowMax[sg] = mNew;
      rowSum[sg] = rowSum[sg] * rs + pSum;
      rowScale[sg] = rs;
      if (rs != 1.f) atomic_store_explicit(&needRescale, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&needRescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort idx = 0; idx < running.get_capacity(); ++idx) {
        if (!runningFull && !running.is_valid_element(idx)) continue;
        auto coords = running.get_multidimensional_index(idx);
        running[idx] *= rowScale[coords[1]];
      }
    }
    pvOp.run(p0, v0, running);
    if (bBase + kStepBlocks < bEnd) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float *baseOut = part + ((ulong(r) * 16 + kh * 8) * kAttnMaxSplits + tg.z) * kAttnPart;
  auto ot = tensor(baseOut + 2, dextents<int, 2>{int(kD), int(kM)}, array<int, 2>{1, int(kAttnMaxSplits * kAttnPart)});
  running.store(ot.template slice<kD, kM>(0, 0));
  if (tid < kM) {
    device float *hdr = baseOut + ulong(tid) * kAttnMaxSplits * kAttnPart;
    hdr[0] = rowMax[tid];
    hdr[1] = rowSum[tid];
  }
}
