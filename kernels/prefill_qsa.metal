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

// Small-batch Q+K (or K-only) projection: 16x32 tile, 4 SGs (4x more TGs on short prompts).
// Grid: (needQ ? 20 : 4, ceil(rows / 16)), Group: (128).
kernel void prefill_qsa_proj_qk_16x32(device const bfloat *Wq [[buffer(0)]], device const bfloat *Wk [[buffer(1)]],
                                      device const bfloat *xBf [[buffer(2)]], device float *qOut [[buffer(3)]],
                                      device float *kOut [[buffer(4)]], constant PrefillQsaArgs &a [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]]) {
  prefill_qsa_proj_qk_impl<16, 32>(Wq, Wk, xBf, qOut, kOut, a, tg);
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

// 6. Exact deterministic 3-pass MSB radix select for top-512 blocks per row.
//    Grid: (rows), Group: (256). Output: selected[row][512] uint (ties broken by smaller block index).
kernel void prefill_qsa_select(device const float *scores [[buffer(0)]], device uint *selected [[buffer(1)]],
                               constant PrefillQsaArgs &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = a.pos0 + row;
  const uint complete = (pos + 1u) / kPqBlock;
  if (complete <= kPqTopK) return;

  device const float *rowS = scores + ulong(row) * a.scoreStride;
  device uint *out = selected + ulong(row) * kPqTopK;

  threadgroup atomic_uint hist[2048]; // 8 KB
  threadgroup uint sTot[8], eTot[8];
  threadgroup uint shNeed;
  threadgroup uint shPrefix;

  uint prefix = 0u;
  uint need = kPqTopK;
  // Pass 0: bits [31..21] (2048 bins); Pass 1: bits [20..10] (2048 bins); Pass 2: bits [9..0] (1024 bins).
  const uint shifts[3] = {21u, 10u, 0u};
  const uint nBins[3] = {2048u, 2048u, 1024u};
  const uint binMasks[3] = {2047u, 2047u, 1023u};
  const uint pMasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

  for (uint pass = 0; pass < 3u; ++pass) {
    const uint nb = nBins[pass];
    const uint sh = shifts[pass];
    const uint bm = binMasks[pass];
    const uint pm = pMasks[pass];
    for (uint i = tid; i < nb; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < complete; b += 256u) {
      const float s = rowS[b];
      const uint bits = s > 0.f ? as_type<uint>(s) : 0u;
      if ((bits & pm) == prefix) {
        const uint bin = (bits >> sh) & bm;
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single-thread scan from highest bin down to find threshold bin (nb <= 2048 -> ~1 us in L1 TG).
    if (tid == 0u) {
      uint acc = 0u;
      uint chosen = 0u;
      for (int i = int(nb) - 1; i >= 0; --i) {
        const uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
        if (acc + c >= need) {
          chosen = uint(i);
          need -= acc;
          break;
        }
        acc += c;
      }
      shPrefix = prefix | (chosen << sh);
      shNeed = need;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = shPrefix;
    need = shNeed;
  }

  // Exact 32-bit float threshold is `prefix`, and `need` blocks with bits == prefix must be selected.
  // Count strictly greater blocks (deterministic parallel sum).
  uint myGt = 0u;
  for (uint b = tid; b < complete; b += 256u) {
    const float s = rowS[b];
    const uint bits = s > 0.f ? as_type<uint>(s) : 0u;
    if (bits > prefix) ++myGt;
  }
  const uint sgGt = simd_sum(myGt);
  if (lane == 0u) sTot[sg] = sgGt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint gtTotal = 0u;
  for (uint i = 0; i < 8u; ++i) gtTotal += sTot[i];
  const uint eqNeed = kPqTopK - gtTotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Deterministic zero-atomic emission in strictly ascending block-index order
  // (all gtTotal strictly-greater blocks into [0..gtTotal), first eqNeed ties into [gtTotal..512)).
  uint gtDone = 0u, eqDone = 0u;
  for (uint base = 0u; base < complete; base += 256u) {
    const uint b = base + tid;
    const uint bits = b < complete ? (rowS[b] > 0.f ? as_type<uint>(rowS[b]) : 0u) : 0u;
    const bool isGt = b < complete && bits > prefix;
    const bool isEq = b < complete && bits == prefix;
    const uint gtLoc = simd_prefix_exclusive_sum(isGt ? 1u : 0u);
    const uint eqLoc = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
    if (lane == 31u) {
      sTot[sg] = gtLoc + (isGt ? 1u : 0u);
      eTot[sg] = eqLoc + (isEq ? 1u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sVal = lane < 8u ? sTot[lane] : 0u;
    const uint eVal = lane < 8u ? eTot[lane] : 0u;
    const uint gtBefore = simd_shuffle(simd_prefix_exclusive_sum(sVal), ushort(sg));
    const uint eqBefore = simd_shuffle(simd_prefix_exclusive_sum(eVal), ushort(sg));
    if (isGt) out[gtDone + gtBefore + gtLoc] = b;
    if (isEq && (eqDone + eqBefore + eqLoc) < eqNeed) out[gtTotal + eqDone + eqBefore + eqLoc] = b;
    gtDone += simd_sum(sVal);
    eqDone += simd_sum(eVal);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
