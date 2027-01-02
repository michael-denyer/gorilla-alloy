#include <metal_stdlib>
#include "../src/kernel_args.h"
using namespace metal;

// Exact multi-row vocab-split sampling kernels for temperature / min-p / top-k / top-p.
// Operated only when temperature > 0.
//
// Each row's vocab is partitioned into kSampleSplits (8) contiguous chunks so both single-row
// plain decoding and multi-row speculative verification execute the exact same reduction order
// (spec == plain bit-identically) while saturating all GPU cores in a single command buffer.

struct SampleRowOut {
  float zMax;
  float sumOut;    // sum of exp((z - zMax)/T) for tokens surviving minCut
  uint count;      // total tokens >= zMax + extractOffset (may exceed maxExtract)
  uint overflow;   // 1 if count > maxExtract
  uint sampled;    // sampled token id when needSample == 1 and sumOut > 0
  uint argmax;     // argmax token id (lowest id on tie)
};

struct SampleCand {
  uint id;
  float logit;
};

struct SampleSplitScratch {
  float maxVal[kSampleSplits];
  uint argmax[kSampleSplits];
  float sumOut[kSampleSplits];
  atomic_uint count;
  uint pad[3];
};
static_assert(sizeof(SampleSplitScratch) <= 256, "SampleSplitScratch fits in 256-byte slot");

// For d <= -36.0f, exp(d) <= 2.32e-16; even summed across all 248,320 tokens
// that is < 6e-11 (< 0.001 FP32 ULP of sumOut >= 1.0f), so skipping is exact in FP32.
constant constexpr float kExpSkip = -36.0f;
constant constexpr float kLog2e = 1.44269504089f;

static inline void split_bounds(uint split, uint n4, thread uint &begin4, thread uint &end4) {
  begin4 = uint((ulong(split) * n4) / kSampleSplits);
  end4 = uint((ulong(split + 1u) * n4) / kSampleSplits);
}

// The argmax is 0xFFFFFFFF, which no token has, if no logit of the row is a number.
static inline void global_max_from_splits(device const SampleSplitScratch &sc, thread float &zMax,
                                          thread uint &argmaxId) {
  float b = sc.maxVal[0];
  uint ii = sc.argmax[0];
#pragma unroll
  for (uint k = 1u; k < kSampleSplits; ++k) {
    const float v = sc.maxVal[k];
    const uint idx = sc.argmax[k];
    if (v > b || (v == b && idx < ii)) b = v, ii = idx;
  }
  zMax = b;
  argmaxId = ii;
}

// Pass 1: exact max and argmax per (split, row), and reset per-row extraction counter.
// Grid: (kSampleSplits, numRows, 1), Group: (256, 1, 1).
kernel void sampling_pass1_max(device const float *logits [[buffer(0)]],
                               device SampleSplitScratch *scratch [[buffer(1)]],
                               constant SampleArgs &a [[buffer(2)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sgl [[thread_index_in_simdgroup]],
                               uint sgi [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[8];
  threadgroup uint bi[8];

  const uint split = tg.x;
  const uint r = tg.y;
  if (split == 0u && tid == 0u) atomic_store_explicit(&scratch[r].count, 0u, memory_order_relaxed);

  const uint n4 = a.vocab >> 2;
  uint begin4, end4;
  split_bounds(split, n4, begin4, end4);
  device const float4 *x4 = (device const float4 *)(logits + ulong(a.row0 + r) * a.vocab);

  float best = -INFINITY;
  uint idx = 0xFFFFFFFFu;
  for (uint i = begin4 + tid; i < end4; i += 256u) {
    const float4 v = x4[i];
    const uint b = i << 2;
    if (v.x > best || (v.x == best && b < idx)) best = v.x, idx = b;
    if (v.y > best || (v.y == best && b + 1u < idx)) best = v.y, idx = b + 1u;
    if (v.z > best || (v.z == best && b + 2u < idx)) best = v.z, idx = b + 2u;
    if (v.w > best || (v.w == best && b + 3u < idx)) best = v.w, idx = b + 3u;
  }
  const float sm = simd_max(best);
  const uint si = simd_min(best == sm ? idx : 0xFFFFFFFFu);
  if (sgl == 0u) bv[sgi] = sm, bi[sgi] = si;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float b = bv[0];
    uint ii = bi[0];
#pragma unroll
    for (uint k = 1u; k < 8u; ++k) {
      if (bv[k] > b || (bv[k] == b && bi[k] < ii)) b = bv[k], ii = bi[k];
    }
    scratch[r].maxVal[split] = b;
    scratch[r].argmax[split] = ii;
  }
}

// Pass 2: fast::exp2 sum and optional candidate extraction per (split, row).
// Grid: (kSampleSplits, numRows, 1), Group: (256, 1, 1).
kernel void sampling_pass2_sum_extract(device const float *logits [[buffer(0)]],
                                       device SampleSplitScratch *scratch [[buffer(1)]],
                                       device SampleCand *cands [[buffer(2)]],
                                       constant SampleArgs &a [[buffer(3)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sgl [[thread_index_in_simdgroup]],
                                       uint sgi [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tgSumOut[8];

  const uint split = tg.x;
  const uint r = tg.y;
  float zMax;
  uint argmaxId;
  global_max_from_splits(scratch[r], zMax, argmaxId);

  const float minCut = isfinite(a.minLogitOffset) ? (zMax + a.minLogitOffset) : -INFINITY;
  const float extCut = isfinite(a.extractOffset) ? (zMax + a.extractOffset) : -INFINITY;
  const float expCut = max(minCut, zMax + kExpSkip * a.temperature);
  const float invTLog2e = a.invTemp * kLog2e;
  const bool doExtract = (a.maxExtract > 0u);
  const float fastSkipCut = doExtract ? min(expCut, extCut) : expCut;

  const uint n4 = a.vocab >> 2;
  uint begin4, end4;
  split_bounds(split, n4, begin4, end4);
  device const float4 *x4 = (device const float4 *)(logits + ulong(a.row0 + r) * a.vocab);
  device SampleCand *rowCands = cands + ulong(r) * a.maxExtract;

  float sOut = 0.0f;
  for (uint i = begin4 + tid; i < end4; i += 256u) {
    const float4 v = x4[i];
    const uint b = i << 2;
    const float vMax = max(max(v.x, v.y), max(v.z, v.w));
    if (vMax < fastSkipCut && (argmaxId < b || argmaxId >= b + 4u)) continue;
    const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint id = b + j;
      const float z = vals[j];
      if (z >= expCut || id == argmaxId) {
        sOut += (z == zMax) ? 1.0f : fast::exp2((z - zMax) * invTLog2e);
      }
      if (doExtract && (z >= extCut || id == argmaxId)) {
        const uint slot = atomic_fetch_add_explicit(&scratch[r].count, 1u, memory_order_relaxed);
        if (slot < a.maxExtract) {
          rowCands[slot].id = id;
          rowCands[slot].logit = z;
        }
      }
    }
  }

  const float sgOut = simd_sum(sOut);
  if (sgl == 0u) tgSumOut[sgi] = sgOut;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float totOut = 0.0f;
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) totOut += tgSumOut[k];
    scratch[r].sumOut[split] = totOut;
  }
}

// Pass 3: reduce the 8 splits into RowOut and (when needSample == 1) perform inverse-CDF
// sampling over only the single winning split (1/8 of vocab).
// Grid: (1, numRows, 1), Group: (256, 1, 1).
kernel void sampling_pass3_finish(device const float *logits [[buffer(0)]],
                                  device SampleSplitScratch *scratch [[buffer(1)]],
                                  device SampleRowOut *out [[buffer(2)]],
                                  device uint *outTokens [[buffer(3)]],
                                  constant SampleArgs &a [[buffer(4)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sgl [[thread_index_in_simdgroup]],
                                  uint sgi [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[8];
  threadgroup uint bi[8];
  threadgroup float tgSgPrefix[8];
  threadgroup float tgEnd[256];
  threadgroup uint tgWinSplit[1];
  threadgroup float tgRemTarget[1];
  threadgroup uint tgDoSample[1];
  threadgroup uint tgLastPos[1];

  const uint r = tg.y;
  float zMax;
  uint argmaxId;
  global_max_from_splits(scratch[r], zMax, argmaxId);

  if (tid == 0u) {
    float totOut = 0.0f;
    float spPrefix[kSampleSplits];
    float spTot[kSampleSplits];
    uint lastPosSplit = 0u;
#pragma unroll
    for (uint s = 0u; s < kSampleSplits; ++s) {
      spPrefix[s] = totOut;
      const float sv = scratch[r].sumOut[s];
      totOut += sv;
      spTot[s] = sv;
      if (sv > 0.0f) lastPosSplit = s;
    }
    const uint cnt = atomic_load_explicit(&scratch[r].count, memory_order_relaxed);
    const bool doExtract = (a.maxExtract > 0u);
    out[r].zMax = zMax;
    out[r].sumOut = totOut;
    out[r].count = cnt;
    out[r].overflow = (doExtract && cnt > a.maxExtract) ? 1u : 0u;
    out[r].argmax = argmaxId;
    out[r].sampled = argmaxId;
    if (a.writeArgmax != 0u) outTokens[r] = argmaxId;

    if (a.needSample != 0u && totOut > 0.0f) {
      const float target = a.u[r] * totOut;
      uint win = lastPosSplit;
#pragma unroll
      for (uint s = 0u; s < kSampleSplits; ++s) {
        if (spTot[s] > 0.0f && target < spPrefix[s] + spTot[s]) {
          win = s;
          break;
        }
      }
      tgWinSplit[0] = win;
      tgRemTarget[0] = max(0.0f, target - spPrefix[win]);
      tgDoSample[0] = 1u;
    } else {
      tgDoSample[0] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tgDoSample[0] == 0u) return;

  const uint winSplit = tgWinSplit[0];
  const float remTarget = tgRemTarget[0];
  const float minCut = isfinite(a.minLogitOffset) ? (zMax + a.minLogitOffset) : -INFINITY;
  const float expCut = max(minCut, zMax + kExpSkip * a.temperature);
  const float invTLog2e = a.invTemp * kLog2e;

  const uint n4 = a.vocab >> 2;
  uint begin4, end4;
  split_bounds(winSplit, n4, begin4, end4);
  device const float4 *x4 = (device const float4 *)(logits + ulong(a.row0 + r) * a.vocab);

  float myOut = 0.0f;
  for (uint i = begin4 + tid; i < end4; i += 256u) {
    const float4 v = x4[i];
    const uint b = i << 2;
    const float vMax = max(max(v.x, v.y), max(v.z, v.w));
    if (vMax < expCut && (argmaxId < b || argmaxId >= b + 4u)) continue;
    const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint id = b + j;
      const float z = vals[j];
      if (z >= expCut || id == argmaxId) {
        myOut += (z == zMax) ? 1.0f : fast::exp2((z - zMax) * invTLog2e);
      }
    }
  }

  const float sgInc = simd_prefix_inclusive_sum(myOut);
  if (sgl == 31u) bv[sgi] = sgInc;
  const uint myLast = (myOut > 0.0f) ? tid : 0u;
  const uint sgLast = simd_max(myLast);
  if (sgl == 0u) bi[sgi] = sgLast;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float pfx = 0.0f;
    uint last = 0u;
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      tgSgPrefix[k] = pfx;
      pfx += bv[k];
      last = max(last, bi[k]);
    }
    tgLastPos[0] = last;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Store each thread's cumulative end once in shared memory so adjacent intervals [prevEnd, myEnd)
  // share an exact boundary (zero gaps and zero double-writers for every remTarget >= 0).
  const float myEnd = tgSgPrefix[sgi] + sgInc;
  tgEnd[tid] = myEnd;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float prevEnd = (tid == 0u) ? 0.0f : tgEnd[tid - 1u];
  const bool inRange = (myOut > 0.0f) && (prevEnd <= remTarget) && (remTarget < myEnd);
  const bool fallback = (tid == tgLastPos[0]) && (remTarget >= myEnd);
  if (!inRange && !fallback) return;

  const float need = max(0.0f, remTarget - prevEnd);
  float acc = 0.0f;
  uint lastId = argmaxId;
  for (uint i = begin4 + tid; i < end4; i += 256u) {
    const float4 v = x4[i];
    const uint b = i << 2;
    const float vMax = max(max(v.x, v.y), max(v.z, v.w));
    if (vMax < expCut && (argmaxId < b || argmaxId >= b + 4u)) continue;
    const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint id = b + j;
      const float z = vals[j];
      if (z >= expCut || id == argmaxId) {
        lastId = id;
        acc += fast::exp2((z - zMax) * invTLog2e);
        if (acc > need) {
          out[r].sampled = id;
          if (a.writeArgmax != 0u) outTokens[r] = id;
          return;
        }
      }
    }
  }
  out[r].sampled = lastId;
  if (a.writeArgmax != 0u) outTokens[r] = lastId;
}
