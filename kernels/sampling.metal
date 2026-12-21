#include <metal_stdlib>
using namespace metal;

// Exact sampling helper kernels for temperature / min-p / top-k / top-p.
// Operated only when temperature > 0; temperature == 0 uses argmax_rows_v4 unchanged.

struct SampleArgs {
  uint vocab;
  float temperature;
  float invTemp;
  float minLogitOffset; // T * log(minP), or -INFINITY when minP == 0
  float extractOffset;  // extract all tokens with z >= zMax + extractOffset
  uint maxExtract;      // capacity of candidate buffer
  uint excludeCount;    // number of excluded token ids in exclude[]
  uint row;             // row index in logits
  uint exclude[16];     // child token ids excluded from bonus sampling
  float u;              // uniform draw in [0, 1) for single-pass sampling
  uint needSample;      // 1 to perform exact single-pass sample over non-excluded surviving set
  uint pad0;
  uint pad1;
};

struct SampleRowOut {
  float zMax;
  float sumIn;     // sum of exp((z - zMax)/T) for excluded tokens surviving minCut
  float sumOut;    // sum of exp((z - zMax)/T) for non-excluded tokens surviving minCut
  uint count;      // total tokens >= zMax + extractOffset (may exceed maxExtract)
  uint overflow;   // 1 if count > maxExtract
  uint sampled;    // sampled token id when needSample == 1 and sumOut > 0
  uint aboveMin;   // count of tokens >= zMax + minLogitOffset
  uint argmax;     // argmax token id (lowest id on tie)
};

struct SampleCand {
  uint id;
  float logit;
};

static inline bool is_excluded(uint id, constant SampleArgs &a) {
  for (uint i = 0; i < a.excludeCount; ++i) {
    if (a.exclude[i] == id) return true;
  }
  return false;
}

static inline void neumaier_add(thread float &sum, thread float &comp, float x) {
  const float t = sum + x;
  if (fabs(sum) >= fabs(x)) {
    comp += (sum - t) + x;
  } else {
    comp += (x - t) + sum;
  }
  sum = t;
}

// Single-threadgroup exact row stats + optional candidate extraction + optional
// single-pass inverse-CDF sampling (for pure temperature + optional min-p).
// Dispatch: grid = (1, 1, 1), threadgroup = (1024, 1, 1).
kernel void sampling_extract_sample_row(device const float *logits [[buffer(0)]],
                                        device SampleRowOut *out [[buffer(1)]],
                                        device SampleCand *cands [[buffer(2)]],
                                        constant SampleArgs &a [[buffer(3)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sgl [[thread_index_in_simdgroup]],
                                        uint sgi [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  threadgroup float tgSumOut[32];
  threadgroup float tgCompOut[32];
  threadgroup float tgSumIn[32];
  threadgroup uint tgAbove[32];
  threadgroup atomic_uint tgCount;
  threadgroup float tgSgPrefix[32];
  threadgroup float tgTotalOutArr[1];
  threadgroup uint tgLastPosArr[1];

  const uint vocab = a.vocab;
  device const float *rowPtr = logits + ulong(a.row) * vocab;
  device const float4 *x4 = (device const float4 *)rowPtr;
  const uint n4 = vocab >> 2;

  if (tid == 0) {
    atomic_store_explicit(&tgCount, 0u, memory_order_relaxed);
    tgTotalOutArr[0] = 0.0f;
    tgLastPosArr[0] = 0u;
  }

  // Pass 1: exact max and argmax (lowest id on tie).
  float best = -INFINITY;
  uint idx = 0xFFFFFFFFu;
  for (uint i = tid; i < n4; i += 1024) {
    const float4 v = x4[i];
    const uint b = i << 2;
    if (v.x > best || (v.x == best && b < idx)) best = v.x, idx = b;
    if (v.y > best || (v.y == best && b + 1 < idx)) best = v.y, idx = b + 1;
    if (v.z > best || (v.z == best && b + 2 < idx)) best = v.z, idx = b + 2;
    if (v.w > best || (v.w == best && b + 3 < idx)) best = v.w, idx = b + 3;
  }
  const float sm = simd_max(best);
  const uint si = simd_min(best == sm ? idx : 0xFFFFFFFFu);
  if (sgl == 0) bv[sgi] = sm, bi[sgi] = si;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0];
    uint ii = bi[0];
    for (uint k = 1; k < 32; ++k) {
      if (bv[k] > b || (bv[k] == b && bi[k] < ii)) b = bv[k], ii = bi[k];
    }
    bv[0] = b;
    bi[0] = ii;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float zMax = bv[0];
  const uint argmaxId = bi[0];
  const float minCut = isfinite(a.minLogitOffset) ? (zMax + a.minLogitOffset) : -INFINITY;
  const float extCut = isfinite(a.extractOffset) ? (zMax + a.extractOffset) : -INFINITY;
  const float invT = a.invTemp;
  const bool hasMinCut = isfinite(minCut);
  const bool doExtract = (a.maxExtract > 0u);
  const bool hasExcl = (a.excludeCount > 0u);

  // Pass 2: exact sums (Neumaier compensated), aboveMin count, and optional candidate extraction.
  float sOut = 0.0f, cOut = 0.0f;
  float sIn = 0.0f, cIn = 0.0f;
  uint above = 0u;
  for (uint i = tid; i < n4; i += 1024) {
    const float4 v = x4[i];
    const uint b = i << 2;
    const float vals[4] = {v.x, v.y, v.z, v.w};
    for (uint j = 0; j < 4; ++j) {
      const uint id = b + j;
      const float z = vals[j];
      const bool surv = (!hasMinCut) || (z >= minCut) || (id == argmaxId);
      if (surv) {
        ++above;
        const float w = precise::exp((z - zMax) * invT);
        if (hasExcl && is_excluded(id, a)) {
          neumaier_add(sIn, cIn, w);
        } else {
          neumaier_add(sOut, cOut, w);
        }
      }
      if (doExtract && (z >= extCut || id == argmaxId)) {
        const uint slot = atomic_fetch_add_explicit(&tgCount, 1u, memory_order_relaxed);
        if (slot < a.maxExtract) {
          cands[slot].id = id;
          cands[slot].logit = z;
        }
      }
    }
  }

  const float myOut = sOut + cOut;
  const float myIn = sIn + cIn;

  const float sgOut = simd_sum(sOut);
  const float sgCOut = simd_sum(cOut);
  const float sgIn = simd_sum(myIn);
  const uint sgAbove = simd_sum(above);
  if (sgl == 0) {
    tgSumOut[sgi] = sgOut;
    tgCompOut[sgi] = sgCOut;
    tgSumIn[sgi] = sgIn;
    tgAbove[sgi] = sgAbove;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float totOut = 0.0f, compOut = 0.0f;
    float totIn = 0.0f, compIn = 0.0f;
    uint totAbove = 0u;
    for (uint k = 0; k < 32; ++k) {
      neumaier_add(totOut, compOut, tgSumOut[k]);
      neumaier_add(totOut, compOut, tgCompOut[k]);
      neumaier_add(totIn, compIn, tgSumIn[k]);
      totAbove += tgAbove[k];
    }
    const float finalOut = totOut + compOut;
    const float finalIn = totIn + compIn;
    tgTotalOutArr[0] = finalOut;
    const uint cnt = atomic_load_explicit(&tgCount, memory_order_relaxed);
    out->zMax = zMax;
    out->sumIn = finalIn;
    out->sumOut = finalOut;
    out->count = cnt;
    out->overflow = (doExtract && cnt > a.maxExtract) ? 1u : 0u;
    out->aboveMin = totAbove;
    out->argmax = argmaxId;
    out->sampled = argmaxId;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float totalOut = tgTotalOutArr[0];
  if (a.needSample == 0u || !(totalOut > 0.0f)) return;

  // Pass 3: exact single-pass inverse-CDF sampling over non-excluded surviving tokens.
  // Prefix sum over the 1024 thread sums.
  const float sgInc = simd_prefix_inclusive_sum(myOut);
  const float sgExc = sgInc - myOut;
  if (sgl == 31) bv[sgi] = sgInc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 0) {
    const float sgTot = bv[sgl];
    tgSgPrefix[sgl] = simd_prefix_exclusive_sum(sgTot);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float prefix = tgSgPrefix[sgi] + sgExc;
  // Track the last thread with positive mass in case of float rounding at u ~= 1.
  const uint myLast = (myOut > 0.0f) ? tid : 0u;
  const uint sgLast = simd_max(myLast);
  if (sgl == 0) bi[sgi] = sgLast;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint last = 0u;
    for (uint k = 0; k < 32; ++k) last = max(last, bi[k]);
    tgLastPosArr[0] = last;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float target = a.u * totalOut;
  const bool inRange = (myOut > 0.0f) && (prefix <= target && target < prefix + myOut);
  const bool fallback = (tid == tgLastPosArr[0]) && (target >= prefix + myOut);
  if (!inRange && !fallback) return;

  // Winning thread scans only its ~243 elements in ascending order.
  float need = max(0.0f, target - prefix);
  float acc = 0.0f, accC = 0.0f;
  uint lastId = argmaxId;
  for (uint i = tid; i < n4; i += 1024) {
    const float4 v = x4[i];
    const uint b = i << 2;
    const float vals[4] = {v.x, v.y, v.z, v.w};
    for (uint j = 0; j < 4; ++j) {
      const uint id = b + j;
      const float z = vals[j];
      const bool surv = (!hasMinCut) || (z >= minCut) || (id == argmaxId);
      if (!surv || (hasExcl && is_excluded(id, a))) continue;
      lastId = id;
      const float w = precise::exp((z - zMax) * invT);
      neumaier_add(acc, accC, w);
      if (acc + accC > need) {
        out->sampled = id;
        return;
      }
    }
  }
  out->sampled = lastId;
}
