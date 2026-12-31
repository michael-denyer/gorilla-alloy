// Chunked prefill QSA block-sparse indexer kernels (docs/spec/gdn_attention.md §4).
//
// Numerics contract:
//   - Q/K projections stay exact BF16 -> FP32 (Metal 4 matmul2d, NO half rounding).
//   - Block key pooling averages 4 bf16-rounded raw keys in fp32, RMSNorms with qsaKNorm,
//     applies NeoX half-split RoPE on first 64 dims at block start position blk*4, rounds to bf16.
//   - Score: sum_{h=0..3} max(dot(q[h], k_blk), 0) / sqrt(128).
//   - Selection: exact deterministic top-512 radix select (higher score wins; ties broken by smaller blk).
//
// Radix-select histogram/tie-break follows the standard MSB histogram algorithm
// (same mathematical spec as splash runtime/metal/kernels/shared/block_indexer.metal, Apache-2.0).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "prefill_args.h"
#include "../src/kernel_args.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint kPqDim = kQsaDim;               // 128
constant constexpr uint kPqHeads = kQsaHeads;           // 4
constant constexpr uint kPqBlock = kQsaBlock;           // 4
constant constexpr uint kPqPairs = 32u;
constant constexpr uint kPqHidden = 2048u;
constant constexpr float kPqEps = 1e-6f;
constant constexpr float kPqInvSqrtDim = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr uint kPqScoreBlocks = 64u;
constant constexpr uint kPqTopK = kQsaTopBlocks;        // 512

// 1. Exact BF16 -> FP32 Q+K (or K-only) projection on Metal 4 matmul2d (NO half rounding).
//    Output: qOut [rows][512] float (when needQ=1), kOut [rows][128] float.
template <ushort kM, ushort kN>
inline void prefill_qsa_proj_qk_impl(device const bfloat *Wq, device const bfloat *Wk, device const bfloat *xBf,
                                     device float *qOut, device float *kOut, constant PrefillQsaArgs &a, uint2 tg) {
  const uint mBase = tg.y * uint(kM);
  if (mBase >= a.rows) return;
  const uint qTiles = 512u / uint(kN);
  const bool isQ = a.needQ && (tg.x < qTiles);
  const uint nBase = (isQ ? tg.x : (a.needQ ? tg.x - qTiles : tg.x)) * uint(kN);
  const uint N = isQ ? 512u : 128u;
  const uint validM = min(uint(kM), a.rows - mBase);
  device bfloat *wPtr = const_cast<device bfloat *>((isQ ? Wq : Wk) + ulong(nBase) * kPqHidden);
  device bfloat *xPtr = const_cast<device bfloat *>(xBf + ulong(mBase) * kPqHidden);
  device float *yPtr = (isQ ? qOut : kOut) + ulong(mBase) * N + nBase;

  auto xt = tensor(xPtr, dextents<int, 2>{int(kPqHidden), int(validM)}, array<int, 2>{1, int(kPqHidden)});
  auto wt = tensor(wPtr, dextents<int, 2>{int(kPqHidden), int(kN)}, array<int, 2>{1, int(kPqHidden)});
  auto yt = tensor(yPtr, dextents<int, 2>{int(kN), int(validM)}, array<int, 2>{1, int(N)});
  constexpr auto desc = matmul2d_descriptor(kM, kN, kPqHidden, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto x0 = xt.template slice<kPqHidden, kM>(0, 0);
  auto w0 = wt.template slice<kPqHidden, kN>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  op.run(x0, w0, acc);
  acc.store(yt);
}

// Grid: (needQ ? 10 : 2, ceil(rows / 32)), Group: (128).
kernel void prefill_qsa_proj_qk(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                                device const bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                                device float *kOut [[buffer(4)]], constant PrefillQsaArgs &a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]]) {
  prefill_qsa_proj_qk_impl<32, 64>(Wq, Wk, xBf, qOut, kOut, a, tg);
}

// Small-batch K-split exact BF16 -> FP32 Q+K (or K-only) projection: 16x32 tile, 8 in-TG K-splits of 256.
// Grid: (needQ ? 20 : 4, ceil(rows / 16)), Group: (256).
kernel void prefill_qsa_proj_qk_ksplit(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                                       device const bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                                       device float *kOut [[buffer(4)]], constant PrefillQsaArgs &a [[buffer(5)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8][16 * 32];
  const uint mBase = tg.y * 16u;
  if (mBase >= a.rows) return;
  const uint qTiles = 512u / 32u;
  const bool isQ = a.needQ && (tg.x < qTiles);
  const uint nBase = (isQ ? tg.x : (a.needQ ? tg.x - qTiles : tg.x)) * 32u;
  const uint N = isQ ? 512u : 128u;
  const uint validM = min(16u, a.rows - mBase);
  device bfloat *wPtr = const_cast<device bfloat *>((isQ ? Wq : Wk) + ulong(nBase) * kPqHidden);
  device bfloat *xPtr = const_cast<device bfloat *>(xBf + ulong(mBase) * kPqHidden);
  device float *yPtr = (isQ ? qOut : kOut) + ulong(mBase) * N + nBase;
  const uint k0 = sg * 256u;
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  const array<int, 2> st{1, int(kPqHidden)};
  auto sampleX = tensor(xPtr, extents<int, 32, 16>(), st);
  auto sampleW = tensor(wPtr, extents<int, 32, 32>(), st);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleX), decltype(sampleW), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;
  for (uint k = k0; k < k0 + 256u; k += 32u) {
    auto xs = tensor(xPtr + k, extents<int, 32, 16>(), st);
    auto ws = tensor(wPtr + k, extents<int, 32, 32>(), st);
    op.run(xs, ws, acc);
  }
  auto pt = tensor(parts[sg], extents<int, 32, 16>(), array<int, 2>{1, 32});
  acc.store(pt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = sg * 32u + lane;
  for (uint idx = tid; idx < validM * 32u; idx += 256u) {
    const uint r = idx >> 5, c = idx & 31u;
    float s = 0.f;
#pragma unroll
    for (uint i = 0; i < 8u; ++i) s += parts[i][idx];
    yPtr[ulong(r) * N + c] = s;
  }
}

inline void pq_norm_rope_store(float val, device const float *normW, device const float *invFreq, uint pos,
                               device bfloat *out, threadgroup float *sgSums, threadgroup float *rot,
                               uint tid, uint sg, uint lane) {
  const float ss = simd_sum(val * val);
  if (lane == 0u) sgSums[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = ((sgSums[0] + sgSums[1]) + sgSums[2]) + sgSums[3];
  const float inv = rsqrt(total / float(kPqDim) + kPqEps);
  const float nrm = (val * inv) * normW[tid];
  rot[tid] = nrm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = nrm;
  if (tid < kPqPairs) {
    const float ang = float(pos) * invFreq[tid];
    res = nrm * fast::cos(ang) - rot[tid + kPqPairs] * fast::sin(ang);
  } else if (tid < 2u * kPqPairs) {
    const uint i = tid - kPqPairs;
    const float ang = float(pos) * invFreq[i];
    res = nrm * fast::cos(ang) + rot[i] * fast::sin(ang);
  }
  out[tid] = bfloat(res);
}

// 2. Pool all complete 4-token blocks finished inside this chunk into qsaIndex[blk][128].
//    Grid: (nNewBlks), Group: (128).
kernel void prefill_qsa_pool_blocks(device const bfloat *pendIn [[buffer(0)]], device const float *kCur [[buffer(1)]],
                                    device bfloat *qsaIndex [[buffer(2)]], device const float *kNorm [[buffer(3)]],
                                    device const float *invFreq [[buffer(4)]], constant PrefillQsaArgs &a [[buffer(5)]],
                                    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sgSums[4];
  threadgroup float rot[kPqDim];
  const uint blk = a.firstBlk + tg;
  const uint blkFirst = blk * kPqBlock;
  float kv[4];
  for (uint t = 0; t < kPqBlock; ++t) {
    const uint p = blkFirst + t;
    kv[t] = p < a.pos0 ? float(pendIn[ulong(p % kPqBlock) * kPqDim + tid])
                       : float(bfloat(kCur[ulong(p - a.pos0) * kPqDim + tid]));
  }
  const float mean = (((kv[0] + kv[1]) + kv[2]) + kv[3]) * 0.25f;
  pq_norm_rope_store(mean, kNorm, invFreq, blkFirst, qsaIndex + ulong(blk) * kPqDim, sgSums, rot, tid, sg, lane);
}

// 3. Save trailing open-block raw keys into BOTH halves of st.qsaPending (bfloat[2][3][128]).
//    Grid: (1), Group: (128).
kernel void prefill_qsa_save_pending(device const bfloat *pendIn [[buffer(0)]], device const float *kCur [[buffer(1)]],
                                     device bfloat *pendAll [[buffer(2)]], constant PrefillQsaArgs &a [[buffer(3)]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint endPos = a.pos0 + a.rows;
  const uint openStart = (endPos / kPqBlock) * kPqBlock;
  const uint openLen = endPos % kPqBlock;
  for (uint s = 0; s < kQsaPending; ++s) {
    bfloat v = 0.0bf;
    if (s < openLen) {
      const uint p = openStart + s;
      v = p < a.pos0 ? pendIn[ulong(p % kPqBlock) * kPqDim + tid]
                     : bfloat(kCur[ulong(p - a.pos0) * kPqDim + tid]);
    }
    pendAll[ulong(s) * kPqDim + tid] = v;
    pendAll[ulong(kQsaPending + s) * kPqDim + tid] = v;
  }
}

// 4. Q RMSNorm + NeoX RoPE -> qsaQBf [rows][4][128].
//    Grid: (rows, 4), Group: (128).
kernel void prefill_qsa_q_norm(device const float *qCur [[buffer(0)]], device bfloat *qBfOut [[buffer(1)]],
                               device const float *qNorm [[buffer(2)]], device const float *invFreq [[buffer(3)]],
                               constant PrefillQsaArgs &a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sgSums[4];
  threadgroup float rot[kPqDim];
  const uint r = tg.x, h = tg.y;
  const uint pos = a.pos0 + r;
  const float val = qCur[(ulong(r) * kPqHeads + h) * kPqDim + tid];
  pq_norm_rope_store(val, qNorm, invFreq, pos, qBfOut + (ulong(r) * kPqHeads + h) * kPqDim, sgSums, rot, tid, sg, lane);
}

// 5. Score pooled blocks via matmul2d(32, 64, 128) (8 rows x 4 heads vs 64 blocks).
//    Grid: (ceil(maxComplete / 64), ceil(rows / 8)), Group: (256).
kernel void prefill_qsa_score(device bfloat *qBf [[buffer(0)]], device const bfloat *qsaIndex [[buffer(1)]],
                              device float *scores [[buffer(2)]], constant PrefillQsaArgs &a [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kHalfRows = 8u;
  constexpr uint kM = kHalfRows * kPqHeads; // 32
  constexpr uint kN = kPqScoreBlocks;       // 64
  constexpr uint kChunks = (kPqDim * 2u) / 16u; // 16 uint4s per key

  threadgroup bfloat tileK[kN * kPqDim];
  threadgroup float products[kM * kN];

  const uint block0 = tg.x * kN;
  const uint row0 = tg.y * kHalfRows;
  if (block0 >= a.maxComplete || row0 >= a.rows) return;

  for (uint c = tid; c < kN * kChunks; c += 256u) {
    const uint bLoc = c / kChunks;
    const uint blk = block0 + bLoc;
    reinterpret_cast<threadgroup uint4 *>(tileK)[c] =
        blk < a.maxComplete ? reinterpret_cast<device const uint4 *>(qsaIndex + ulong(blk) * kPqDim)[c % kChunks]
                            : uint4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(kM, kN, kPqDim, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto kt = tensor(tileK, dextents<int, 2>{int(kPqDim), int(kN)}, array<int, 2>{1, int(kPqDim)});
  auto qt = tensor(qBf + ulong(row0) * kPqHeads * kPqDim,
                   dextents<int, 2>{int(kPqDim), int(kM)}, array<int, 2>{1, int(kPqDim)});
  auto k0 = kt.template slice<kPqDim, kN>(0, 0);
  auto q0 = qt.template slice<kPqDim, kM>(0, 0);
  auto dots = op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  op.run(q0, k0, dots);
  auto pt = tensor(products, dextents<int, 2>{int(kN), int(kM)}, array<int, 2>{1, int(kN)});
  dots.store(pt.template slice<kN, kM>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kGroupsPerRow = kN / 4u; // 16 float4s
  if (tid < kHalfRows * kGroupsPerRow) {
    const uint rl = tid / kGroupsPerRow;
    const uint g = tid % kGroupsPerRow;
    const uint r = row0 + rl;
    const uint blk = block0 + g * 4u;
    if (r < a.rows && blk < a.maxComplete) {
      threadgroup const float4 *p4 = reinterpret_cast<threadgroup const float4 *>(products);
      float4 acc = max(p4[(rl * kPqHeads + 0u) * kGroupsPerRow + g], 0.f) +
                   max(p4[(rl * kPqHeads + 1u) * kGroupsPerRow + g], 0.f) +
                   max(p4[(rl * kPqHeads + 2u) * kGroupsPerRow + g], 0.f) +
                   max(p4[(rl * kPqHeads + 3u) * kGroupsPerRow + g], 0.f);
      acc *= kPqInvSqrtDim;
      device float *dst = scores + ulong(r) * a.scoreStride + blk;
      if (blk + 4u <= a.maxComplete) {
        *reinterpret_cast<device float4 *>(dst) = acc;
      } else {
        dst[0] = acc.x;
        if (blk + 1u < a.maxComplete) dst[1] = acc.y;
        if (blk + 2u < a.maxComplete) dst[2] = acc.z;
        if (blk + 3u < a.maxComplete) dst[3] = acc.w;
      }
    }
  }
}

// 6. Fast deterministic 12-bit MSB radix select with parallel prefix threshold search and
//    threadgroup candidate gather (modelled on Splash's block_indexer_select).
//    Output: mask[row][maskWords] uint32 bitmap of the exact top-512 complete blocks
//    (ties broken by smaller block index).
constant constexpr uint kPqSelectBits = 12u;
constant constexpr uint kPqSelectThreads = 256u;
constant constexpr uint kPqCandidates = 1920u;

struct PqThreshold {
  uint bin;
  uint wanted;
  uint all;
  uint count;
};

struct PqSelectScratch {
  atomic_uint hist[1u << kPqSelectBits]; // 16384 B
  uint2 candidates[kPqCandidates];       // 15360 B
  atomic_uint candCount;                 // 4 B
  uint simdCounts[kPqSelectThreads / 32u]; // 32 B
  PqThreshold threshold;                 // 16 B
};
static_assert(sizeof(PqSelectScratch) <= 32768, "PqSelectScratch must fit in 32 KiB TG memory");

inline uint pq_score_bits(float s) { return s > 0.f ? as_type<uint>(s) : 0u; }

inline void pq_threshold(threadgroup PqSelectScratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  constexpr uint kRun = (1u << kPqSelectBits) / kPqSelectThreads; // 16
  uint run[kRun];
  uint local = 0u;
  for (uint j = 0u; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.hist[bins - 1u - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint incl = simd_prefix_inclusive_sum(local);
  if (lane == 31u) x.simdCounts[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = incl - local;
  for (uint g = 0u; g < sg; ++g) above += x.simdCounts[g];
  if (above < wanted && above + local >= wanted) {
    for (uint j = 0u; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold = {bins - 1u - (tid * kRun + j), wanted - above, run[j] == wanted - above ? 1u : 0u, run[j]};
        break;
      }
      above += run[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void pq_fast_threshold(threadgroup PqSelectScratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  const uint cnt = tid < bins ? atomic_load_explicit(&x.hist[bins - 1u - tid], memory_order_relaxed) : 0u;
  const uint incl = simd_prefix_inclusive_sum(cnt);
  if (lane == 31u) x.simdCounts[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = incl - cnt;
  for (uint g = 0u; g < sg; ++g) above += x.simdCounts[g];
  if (above < wanted && above + cnt >= wanted)
    x.threshold = {bins - 1u - tid, wanted - above, cnt == wanted - above ? 1u : 0u, cnt};
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool Ties>
inline void pq_candidate_passes(threadgroup const uint2 *cands, uint count, int high, uint equal, uint equalMask,
                                thread uint &prefix, thread uint &prefixMask, thread uint &wanted, thread bool &all,
                                threadgroup PqSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBits = 8u;
  for (; high >= 0 && !all; high -= int(kBits)) {
    const uint width = min(kBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    if (tid < bins) atomic_store_explicit(&x.hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += kPqSelectThreads) {
      const uint2 c = cands[i];
      const uint key = Ties ? (0x7FFFFFFFu - c.y) : c.x;
      if ((c.x & equalMask) == equal && (key & prefixMask) == prefix)
        atomic_fetch_add_explicit(&x.hist[(key >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pq_fast_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefixMask |= (bins - 1u) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0u;
  }
}

// Grid: (rows), Group: (256).
kernel void prefill_qsa_select(device const float *scores [[buffer(0)]], device uint *mask [[buffer(1)]],
                               constant PrefillQsaArgs &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = a.pos0 + row;
  const uint complete = (pos + 1u) / kPqBlock;
  if (complete <= kPqTopK) return;

  device const float *rowS = scores + ulong(row) * a.scoreStride;
  device uint *outBits = mask + ulong(row) * a.maskWords;
  const uint words = min(a.maskWords, (complete + 31u) >> 5);
  constexpr uint kBins = 1u << kPqSelectBits;
  constexpr uint kShift0 = 31u - kPqSelectBits;
  constexpr uint kSimdgroups = kPqSelectThreads / 32u;

  threadgroup PqSelectScratch x;
  for (uint i = tid; i < kBins; i += kPqSelectThreads) atomic_store_explicit(&x.hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = tid; b < complete; b += kPqSelectThreads) {
    const uint v = pq_score_bits(rowS[b]);
    atomic_fetch_add_explicit(&x.hist[(v >> kShift0) & (kBins - 1u)], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  pq_threshold(x, kBins, kPqTopK, tid, lane, sg);
  const PqThreshold th0 = x.threshold;
  const uint bin0 = th0.bin;
  uint prefix = bin0 << kShift0;
  uint prefixMask = (kBins - 1u) << kShift0;
  uint wanted = th0.wanted;
  bool all = th0.all != 0u;

  const uint per = (words + kSimdgroups - 1u) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);

  if (all || th0.count <= kPqCandidates) {
    if (!all && tid == 0u) atomic_store_explicit(&x.candCount, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32u + lane;
      const uint v = b < complete ? pq_score_bits(rowS[b]) : 0u;
      const uint top = (v >> kShift0) & (kBins - 1u);
      const bool take = b < complete && (all ? top >= bin0 : top > bin0);
      const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (lane == 0u) outBits[w] = word;
      if (!all && b < complete && top == bin0) {
        const uint idx = atomic_fetch_add_explicit(&x.candCount, 1u, memory_order_relaxed);
        x.candidates[idx] = uint2(v, b);
      }
    }
    if (all) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&x.candCount, memory_order_relaxed);
    pq_candidate_passes<false>(x.candidates, count, 30 - int(kPqSelectBits), 0u, 0u, prefix, prefixMask, wanted, all,
                               x, tid, lane, sg);
    uint earliest = 0u, earliestMask = 0u;
    if (!all)
      pq_candidate_passes<true>(x.candidates, count, 30, prefix, prefixMask, earliest, earliestMask, wanted, all, x,
                                tid, lane, sg);
    threadgroup_barrier(mem_flags::mem_device);
    device atomic_uint *atomicBits = reinterpret_cast<device atomic_uint *>(outBits);
    for (uint i = tid; i < count; i += kPqSelectThreads) {
      const uint2 c = x.candidates[i];
      const uint v = c.x & prefixMask;
      if (v > prefix || (v == prefix && ((0x7FFFFFFFu - c.y) & earliestMask) >= earliest))
        atomic_fetch_or_explicit(&atomicBits[c.y >> 5], 1u << (c.y & 31u), memory_order_relaxed);
    }
    return;
  }

  // Fallback when > 1920 scores share the top 12-bit bin (parallel threshold search, zero serial scan).
  for (int high = 30 - int(kPqSelectBits); high >= 0 && !all; high -= int(kPqSelectBits)) {
    const uint width = min(kPqSelectBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += kPqSelectThreads) atomic_store_explicit(&x.hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < complete; b += kPqSelectThreads) {
      const uint v = pq_score_bits(rowS[b]);
      if ((v & prefixMask) == prefix)
        atomic_fetch_add_explicit(&x.hist[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pq_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefixMask |= (bins - 1u) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0u;
  }

  uint before = 0u;
  if (!all) {
    uint equal = 0u;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32u + lane;
      equal += (b < complete && (pq_score_bits(rowS[b]) & prefixMask) == prefix) ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0u) x.simdCounts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < sg; ++g) before += x.simdCounts[g];
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32u + lane;
    const uint v = b < complete ? (pq_score_bits(rowS[b]) & prefixMask) : 0u;
    const bool eq = b < complete && v == prefix;
    const uint eqMask = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
    const bool take =
        (b < complete && v > prefix) || (eq && (all || before + popcount(eqMask & ((1u << lane) - 1u)) < wanted));
    const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (lane == 0u) outBits[w] = word;
    before += popcount(eqMask);
  }
}

// 7. Coded INT8 QSA indexer (modelled on Splash 1.9.3 block_indexer_{code,score_codes,select_codes}):
//    Quantizes qsaIndex[0..maxComplete-1] and qsaQBf[0..rows*4-1] to INT8 with per-vector scales,
//    scores via execution_simdgroup int8 matmul2d(16, 64, 128) into half scores, then selects exact
//    top-512 with BF16 re-scoring of only the uncertain candidates within 4 sigma of the threshold.
constant constexpr uint kPqCodeGroups = 32u;

inline float2 pq_load_limits(device const float2 *limits, uint lane) {
  float2 lim = 0.f;
  for (uint i = lane; i < kPqCodeGroups; i += 32u) lim = max(lim, limits[i]);
  return simd_max(lim);
}

inline float pq_code_unit(float2 lim, float4 scales) {
  return max(64.f * lim.x * dot(scales, 1.f), FLT_MIN);
}

// Grid: (32), Group: (256 = 8 SGs).
kernel void prefill_qsa_code(device const bfloat *qBf [[buffer(0)]], device const bfloat *qsaIndex [[buffer(1)]],
                             device char4 *codes [[buffer(2)]], device float *scales [[buffer(3)]],
                             device float2 *limits [[buffer(4)]], constant PrefillQsaArgs &a [[buffer(5)]],
                             uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kSgs = 8u;
  threadgroup float2 largest[kSgs];
  const uint blocks = a.maxComplete;
  const uint entries = blocks + a.rows * kPqHeads;
  const uint totalSteps = (entries + kSgs - 1u) / kSgs;
  const uint perGrp = (totalSteps + groups - 1u) / groups;
  const uint s0 = group * perGrp;
  const uint s1 = min(s0 + perGrp, totalSteps);
  float2 lim = 0.f;
  for (uint at = s0 * kSgs + sg; at < min(s1 * kSgs, entries); at += kSgs) {
    const bool own = at < blocks;
    device const bfloat *src = own ? (qsaIndex + ulong(at) * kPqDim) : (qBf + ulong(at - blocks) * kPqDim);
    const float4 x = float4(reinterpret_cast<device const bfloat4 *>(src)[lane]);
    const float4 ax = fabs(x);
    const float m = simd_max(max(max(ax.x, ax.y), max(ax.z, ax.w)));
    const float inv = m > 0.f ? (127.f / m) : 0.f;
    const float sc = m > 0.f ? (m / 127.f) : 0.f;
    const uint to = own ? at : (a.scoreStride + at - blocks);
    codes[ulong(to) * (kPqDim / 4u) + lane] = char4(clamp(rint(x * inv), -127.f, 127.f));
    if (lane == 0u) scales[to] = sc;
    if (own) lim = max(lim, float2(sc, simd_sum(dot(x, x))));
  }
  if (lane == 0u) largest[sg] = lim;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0u) return;
  lim = simd_max(lane < kSgs ? largest[lane] : float2(0.f));
  if (lane == 0u) limits[group] = lim;
}

// Grid: (ceil(maxComplete / 128), ceil(rows / 64)), Group: (256 = 8 SGs).
// Each SG computes 16 rows x 64 blocks (4 row-groups x 2 block-tiles = 64 rows x 128 blocks per TG).
kernel void prefill_qsa_score_codes(device int8_t *codes [[buffer(0)]], device const float *scales [[buffer(1)]],
                                    device const float2 *limits [[buffer(2)]], device half *scores [[buffer(3)]],
                                    constant PrefillQsaArgs &a [[buffer(4)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort R = 16u, N = 64u, D = kPqDim, Stride = 16u, Runs = N / Stride;
  constexpr auto desc = matmul2d_descriptor(R, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  const uint row0 = (tg.y * 4u + (sg & 3u)) * R;
  const uint block0 = (tg.x * 2u + (sg >> 2)) * N;
  if (row0 >= a.rows || block0 >= a.maxComplete) return;
  const uint complete = (a.pos0 + min(row0 + R, a.rows)) / kPqBlock;
  if (complete <= kPqTopK || block0 >= complete) return;

  const uint head0 = a.scoreStride + row0 * kPqHeads;
  const ushort2 at = ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                             ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
  const float2 lim = pq_load_limits(limits, lane);
  float4 heads[2];
#pragma unroll
  for (ushort r = 0u; r < 2u; ++r) {
    const uint rr = row0 + at.y + 8u * r;
    if (rr < a.rows) {
      heads[r] = *reinterpret_cast<device const float4 *>(scales + head0 + (at.y + 8u * r) * kPqHeads);
      heads[r] /= pq_code_unit(lim, heads[r]);
    } else {
      heads[r] = float4(0.f);
    }
  }
  auto keys = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
  keys.load(tensor(codes + ulong(block0) * D, extents<int, D, N>(), array<int, 2>{1, int(D)}));
  float4 sums[2][Runs];
#pragma unroll
  for (ushort r = 0u; r < 2u; ++r)
#pragma unroll
    for (ushort j = 0u; j < Runs; ++j) sums[r][j] = float4(0.f);

#pragma clang loop unroll(disable)
  for (ushort h = 0u; h < kPqHeads; ++h) {
    auto queries = tensor(codes + ulong(head0 + h) * D, extents<int, D, R>(),
                          array<int, 2>{1, int(kPqHeads * D)});
    auto dots = op.template get_destination_cooperative_tensor<decltype(queries), decltype(keys), int>();
    op.run(queries, keys, dots);
#pragma unroll
    for (ushort e = 0u; e < 2u * Runs; ++e) {
      const ushort r = e / Runs, j = e % Runs;
      const ushort i = (r / 2u) * (8u * Runs) + j * 8u + (r % 2u) * 4u;
      sums[r][j] = fma(max(float4(dots[i], dots[i + 1u], dots[i + 2u], dots[i + 3u]), 0.f), heads[r][h], sums[r][j]);
    }
  }
#pragma unroll
  for (ushort r = 0u; r < 2u; ++r) {
    if (row0 + at.y + 8u * r >= a.rows) continue;
#pragma unroll
    for (ushort j = 0u; j < Runs; ++j) {
      const uint b = block0 + at.x + Stride * j;
      if (b < a.scoreStride)
        *reinterpret_cast<device half4 *>(scores + ulong(row0 + at.y + 8u * r) * a.scoreStride + b) =
            half4(sums[r][j] * *reinterpret_cast<device const float4 *>(scales + b));
    }
  }
}

// Grid: (rows), Group: (256 = 8 SGs).
kernel void prefill_qsa_select_codes(device const half *scores [[buffer(0)]], device uint *mask [[buffer(1)]],
                                     device const bfloat *qBf [[buffer(2)]],
                                     device const bfloat *qsaIndex [[buffer(3)]],
                                     device const float *scales [[buffer(4)]],
                                     device const float2 *limits [[buffer(5)]],
                                     constant PrefillQsaArgs &a [[buffer(6)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = a.pos0 + row;
  const uint complete = (pos + 1u) / kPqBlock;
  if (complete <= kPqTopK) return;

  constexpr uint kBits = 11u;
  constexpr uint kBins = 1u << kBits;
  constexpr uint kShift = 15u - kBits;
  constexpr uint kSgs = kPqSelectThreads / 32u;

  threadgroup PqSelectScratch x;
  threadgroup atomic_uint certain;
  device const half *rowS = scores + ulong(row) * a.scoreStride;
  device uint *outBits = mask + ulong(row) * a.maskWords;
  const uint words = min(a.maskWords, (complete + 31u) >> 5);

  for (uint i = tid; i < kBins; i += kPqSelectThreads) atomic_store_explicit(&x.hist[i], 0u, memory_order_relaxed);
  if (tid == 0u) {
    atomic_store_explicit(&x.candCount, 0u, memory_order_relaxed);
    atomic_store_explicit(&certain, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = tid * 4u; b < complete; b += kPqSelectThreads * 4u) {
    const ushort4 bin = (*reinterpret_cast<device const ushort4 *>(rowS + b) >> kShift) & ushort(kBins - 1u);
#pragma unroll
    for (uint i = 0u; i < 4u; ++i)
      if (b + i < complete) atomic_fetch_add_explicit(&x.hist[bin[i]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  pq_threshold(x, kBins, kPqTopK, tid, lane, sg);
  const uint bin0 = x.threshold.bin;

  device const bfloat4 *heads = reinterpret_cast<device const bfloat4 *>(qBf + ulong(row) * kPqHeads * kPqDim);
  const float4 q0 = float4(heads[0u * (kPqDim / 4u) + lane]);
  const float4 q1 = float4(heads[1u * (kPqDim / 4u) + lane]);
  const float4 q2 = float4(heads[2u * (kPqDim / 4u) + lane]);
  const float4 q3 = float4(heads[3u * (kPqDim / 4u) + lane]);
  const float qLen = dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3);
  const float4 qSc = *reinterpret_cast<device const float4 *>(scales + a.scoreStride + row * kPqHeads);
  const float2 lim = pq_load_limits(limits, lane);
  const float unit = pq_code_unit(lim, qSc);
  const float near = 4.f * sqrt((lim.x * lim.x * simd_sum(qLen) + lim.y * dot(qSc, qSc)) / 12.f) / unit;
  const float least = float(as_type<half>(ushort(bin0 << kShift))) * (1.f - 0x1p-10f) - near;
  const ushort hiBits = ushort(min((bin0 + 1u) << kShift, 0x7BFFu));
  const float most = float(as_type<half>(hiBits)) * (1.f + 0x1p-10f) + near;

  const uint per = (words + kSgs - 1u) / kSgs;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint above = 0u;
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32u + lane;
    const float v = b < complete ? float(rowS[b]) : -1.f;
    const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(b < complete && v > most)));
    above += popcount(word);
    if (lane == 0u) outBits[w] = word;
    if (b >= complete || v < least || v > most) continue;
    const uint idx = atomic_fetch_add_explicit(&x.candCount, 1u, memory_order_relaxed);
    if (idx < kPqCandidates) x.candidates[idx].y = b;
  }
  if (lane == 0u) atomic_fetch_add_explicit(&certain, above, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = atomic_load_explicit(&x.candCount, memory_order_relaxed);
  const uint aboveTot = atomic_load_explicit(&certain, memory_order_relaxed);

  const auto exactScore = [&](uint blk) -> uint {
    device const bfloat4 *kPtr = reinterpret_cast<device const bfloat4 *>(qsaIndex + ulong(blk) * kPqDim);
    const float4 k = float4(kPtr[lane]);
    const float s = (max(simd_sum(dot(q0, k)), 0.f) + max(simd_sum(dot(q1, k)), 0.f) +
                     max(simd_sum(dot(q2, k)), 0.f) + max(simd_sum(dot(q3, k)), 0.f)) * kPqInvSqrtDim;
    return pq_score_bits(s);
  };

  if (aboveTot < kPqTopK && aboveTot + count >= kPqTopK && count <= kPqCandidates) {
    // Score 16 candidates per SG per iteration via BF16 matmul2d(8, 16, 32) (2 rows x 4 heads).
    constexpr ushort M = 2u * kPqHeads, N = 16u, Slice = 32u;
    constexpr auto desc =
        matmul2d_descriptor(M, N, Slice, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const ushort2 to = ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                               ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
    const uint beforeRow = min(row, 1u);
    const auto twoRows = [&](ushort slice) {
      return tensor(const_cast<device bfloat *>(qBf + ulong(row - beforeRow) * kPqHeads * kPqDim + slice * Slice),
                    extents<int, Slice, M>(), array<int, 2>{1, int(kPqDim)});
    };
    const float loVal = (least - near) * unit;
    const float hiVal = (most + near) * unit;
    const float stretch = float(1u << 24) / max(hiVal - loVal, FLT_MIN);
    for (uint first = sg * N; first < count; first += kSgs * N) {
      device const bfloat4 *k0Ptr =
          reinterpret_cast<device const bfloat4 *>(qsaIndex + ulong(x.candidates[min(first + to.y, count - 1u)].y) * kPqDim);
      device const bfloat4 *k1Ptr =
          reinterpret_cast<device const bfloat4 *>(qsaIndex + ulong(x.candidates[min(first + to.y + 8u, count - 1u)].y) * kPqDim);
      auto keys = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
      auto dots = op.template get_destination_cooperative_tensor<decltype(twoRows(0)), decltype(keys), float>();
#pragma unroll
      for (ushort i = 0u; i < 4u; ++i) dots[i] = 0.f;
#pragma clang loop unroll(disable)
      for (ushort slice = 0u; slice < kPqDim / Slice; ++slice) {
#pragma unroll
        for (ushort e = 0u; e < 16u; ++e) {
          device const bfloat4 *kp = ((e / 4u) & 1u) ? k1Ptr : k0Ptr;
          keys[e] = kp[slice * (Slice / 4u) + (e / 8u) * 4u + (to.x / 4u)][e & 3u];
        }
        auto left = twoRows(slice);
        op.run(left, keys, dots);
      }
      float4 sum = max(float4(dots[0], dots[1], dots[2], dots[3]), 0.f);
      sum += simd_shuffle_xor(sum, 2);
      sum += simd_shuffle_xor(sum, 4);
      const uint4 place = uint4(clamp((sum - loVal) * stretch, 0.f, float((1u << 24) - 1u)));
#pragma unroll
      for (ushort i = 0u; i < 4u; ++i)
        if (to.y == beforeRow * kPqHeads && first + to.x + i < count) x.candidates[first + to.x + i].x = place[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint wanted = kPqTopK - aboveTot;
    bool all = (count == wanted);
    uint prefix = 0u, prefixMask = 0u;
    if (!all)
      pq_candidate_passes<false>(x.candidates, count, 23, 0u, 0u, prefix, prefixMask, wanted, all, x, tid, lane, sg);
    uint earliest = 0u, earliestMask = 0u;
    if (!all)
      pq_candidate_passes<true>(x.candidates, count, 30, prefix, prefixMask, earliest, earliestMask, wanted, all, x,
                                tid, lane, sg);
    threadgroup_barrier(mem_flags::mem_device);
    device atomic_uint *atomicBits = reinterpret_cast<device atomic_uint *>(outBits);
    for (uint i = tid; i < count; i += kPqSelectThreads) {
      const uint2 c = x.candidates[i];
      const uint v = c.x & prefixMask;
      if (v > prefix || (v == prefix && ((0x7FFFFFFFu - c.y) & earliestMask) >= earliest))
        atomic_fetch_or_explicit(&atomicBits[c.y >> 5], 1u << (c.y & 31u), memory_order_relaxed);
    }
    return;
  }

  // Fallback: exact BF16 scoring + radix select over all complete blocks (skipping certain winners/losers).
  const auto boundedScore = [&](uint blk) -> uint {
    const float v = float(rowS[blk]);
    if (v > most) return as_type<uint>(FLT_MAX);
    if (v < least) return 0u;
    return exactScore(blk);
  };
  uint wanted = kPqTopK;
  bool all = false;
  uint prefix = 0u, prefixMask = 0u;
  for (int high = 30; high >= 0 && !all; high -= int(kPqSelectBits)) {
    const uint width = min(kPqSelectBits, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += kPqSelectThreads) atomic_store_explicit(&x.hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = sg; b < complete; b += kSgs) {
      const uint v = boundedScore(b);
      if (lane == 0u && (v & prefixMask) == prefix)
        atomic_fetch_add_explicit(&x.hist[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pq_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold.bin << shift;
    prefixMask |= (bins - 1u) << shift;
    wanted = x.threshold.wanted;
    all = x.threshold.all != 0u;
  }
  const uint tieRun = (complete + kSgs - 1u) / kSgs;
  const uint tieFirst = min(sg * tieRun, complete), tieEnd = min(tieFirst + tieRun, complete);
  uint before = 0u;
  if (!all) {
    uint equal = 0u;
    for (uint b = tieFirst; b < tieEnd; ++b) {
      const uint v = boundedScore(b) & prefixMask;
      if (lane == 0u && v == prefix) ++equal;
    }
    if (lane == 0u) x.simdCounts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint run = 0u;
      for (uint g = 0u; g < kSgs; ++g) {
        const uint prev = x.simdCounts[g];
        x.simdCounts[g] = run;
        run += prev;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    before = x.simdCounts[sg];
  }
  for (uint w = 0u; w < words; ++w)
    if (tid == 0u) outBits[w] = 0u;
  threadgroup_barrier(mem_flags::mem_device);
  device atomic_uint *atomicBits = reinterpret_cast<device atomic_uint *>(outBits);
  for (uint b = tieFirst; b < tieEnd; ++b) {
    const uint v = boundedScore(b) & prefixMask;
    if (lane == 0u && (v > prefix || (v == prefix && (all || before++ < wanted))))
      atomic_fetch_or_explicit(&atomicBits[b >> 5], 1u << (b & 31u), memory_order_relaxed);
  }
}
