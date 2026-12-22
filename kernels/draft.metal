// DFlash2 draft kernels (docs/spec/quant_draft_verify.md §2). Activations are
// F32; the draft's own weights are BF16 and go through matmul.metal.
#include <metal_stdlib>
#include "../src/kernel_args.h"

using namespace metal;

constant constexpr uint kDraftHidden = 2048, kDraftDyn = 512, kDraftGroups = 128, kDraftDim = 128;
constant constexpr uint kDraftWindow = 2048, kDraftKv = 256;

// Sum over a threadgroup of 256 threads.
inline float group_sum256(float v, threadgroup float *partial, uint t) {
  v = simd_sum(v);
  if (t % 32 == 0) partial[t / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.0f;
  for (uint i = 0; i < 8; ++i) s += partial[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w; one threadgroup of 256 a row.
kernel void rms_rows(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *out [[buffer(2)]], constant RmsArgs &a [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[8];
  device const float *xr = x + ulong(row) * a.width;
  float s = 0.0f;
  for (uint i = t; i < a.width; i += 256) s += xr[i] * xr[i];
  const float inv = rsqrt(group_sum256(s, partial, t) / float(a.width) + a.eps);
  for (uint i = t; i < a.width; i += 256) out[ulong(row) * a.width + i] = xr[i] * inv * w[i];
}

// The dynamic two-tap convolution over the block's rows: tap 0 weighs the row,
// tap 1 the row before (none before row 0), each by base + the row's dynamic
// coefficient of its group of 16 channels. Stage 1 adds the residual.
kernel void draft_conv(device const float *in [[buffer(0)]], device const float *dyn [[buffer(1)]],
                       device const float *base [[buffer(2)]], device const float *res [[buffer(3)]],
                       device float *out [[buffer(4)]], constant DraftConvArgs &a [[buffer(5)]],
                       uint e [[thread_position_in_grid]]) {
  if (e >= a.rows * kDraftHidden) return;
  const uint r = e / kDraftHidden, ch = e % kDraftHidden, g = ch / 16, s = a.stage;
  device const float *d = dyn + r * kDraftDyn;
  float v = in[e] * (base[(s * 2) * kDraftHidden + ch] + d[(2 * s) * kDraftGroups + g]);
  if (r > 0) v += in[e - kDraftHidden] * (base[(s * 2 + 1) * kDraftHidden + ch] + d[(2 * s + 1) * kDraftGroups + g]);
  if (s == 1) v += res[e];
  out[e] = v;
}

// In place, each 128-wide head of each row: RMS norm with w, then NeoX RoPE on
// the pairs (i, i + 64) at the row's position. Threadgroups (row, head) of 64.
kernel void draft_head_prepare(device float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                               device const float *invFreq [[buffer(2)]], constant DraftHeadArgs &a [[buffer(3)]],
                               uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[2];
  device float *h = x + ulong(g.x) * a.stride + g.y * kDraftDim;
  const float v0 = h[t], v1 = h[t + 64];
  float s = simd_sum(v0 * v0 + v1 * v1);
  if (t % 32 == 0) partial[t / 32] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((partial[0] + partial[1]) / float(kDraftDim) + 1e-6f);
  const float n0 = v0 * inv * w[t], n1 = v1 * inv * w[t + 64];
  const float angle = float(a.position + g.x) * invFreq[t];
  const float c = precise::cos(angle), sn = precise::sin(angle);
  h[t] = n0 * c - n1 * sn;
  h[t + 64] = n1 * c + n0 * sn;
}

// Context rows' prepared keys and values into the ring slots of their positions.
kernel void draft_ring_store(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                             device float *ringK [[buffer(2)]], device float *ringV [[buffer(3)]],
                             constant DraftRingArgs &a [[buffer(4)]], uint e [[thread_position_in_grid]]) {
  if (e >= a.rows * kDraftKv) return;
  const uint r = e / kDraftKv, i = e % kDraftKv;
  const ulong slot = (a.position + r) % kDraftWindow;
  ringK[slot * kDraftKv + i] = k[e];
  ringV[slot * kDraftKv + i] = v[e];
}

kernel void silu_mul(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                     device float *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                     uint e [[thread_position_in_grid]]) {
  if (e >= n) return;
  const float x = gate[e];
  out[e] = x / (1.0f + exp(-x)) * up[e];
}

// The top 16 of 32 sorted lists, one a lane: each round the best head wins
// and its lane pops. Every lane gets the result.
inline void merge32(thread const float *lv, thread const uint *li, uint lane, thread float *outV, thread uint *outI) {
  uint head = 0;
  for (uint k = 0; k < 16; ++k) {
    const float v = head < 16 ? lv[head] : -INFINITY;
    const uint id = head < 16 ? li[head] : 0xFFFFFFFFu;
    const float best = simd_max(v);
    const uint bestId = simd_min(v == best ? id : 0xFFFFFFFFu);
    const uint winner = simd_min(v == best && id == bestId ? lane : 32u);
    if (lane == winner) ++head;
    outV[k] = best;
    outI[k] = bestId;
  }
}

// Pass 2 of the top 16, after draft_topk16_split_fast: merges a row's 32 lists.
// Grid: (rows, 1) of 32 threads (1 simdgroup).
kernel void topk16_merge(device const uint *tmpIds [[buffer(0)]], device const float *tmpVals [[buffer(1)]],
                         device uint *ids [[buffer(2)]], device float *vals [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float lv[16];
  uint li[16];
  const uint base = (row * 32 + lane) * 16;
  for (uint k = 0; k < 16; ++k) lv[k] = tmpVals[base + k], li[k] = tmpIds[base + k];
  float mv[16];
  uint mi[16];
  merge32(lv, li, lane, mv, mi);
  for (uint k = 0; k < 16; ++k)
    if (lane == k) ids[row * 16 + k] = mi[k], vals[row * 16 + k] = mv[k];
}

// edges[p][i][c] = sum_d pred[a][d] * sel[p][d] * succ[b][d] for candidate c
// at position p after predecessor i: the anchor (i = 0 only) at position 0, or
// position p - 1's candidate i. Codebooks are BF16 [vocab][256].
kernel void draft_edges(device const uint *ids [[buffer(0)]], device const float *sel [[buffer(1)]],
                        device const bfloat *pred [[buffer(2)]], device const bfloat *succ [[buffer(3)]],
                        device float *edges [[buffer(4)]], constant uint &anchor [[buffer(5)]],
                        uint3 e [[thread_position_in_grid]]) {
  const uint c = e.x, i = e.y, p = e.z;
  if (c >= 16 || i >= 16 || p >= 7) return;
  float s = 0.0f;
  if (p > 0 || i == 0) {
    const ulong a = p ? ids[(p - 1) * 16 + i] : anchor, b = ids[p * 16 + c];
    for (uint d = 0; d < 256; ++d) s += float(pred[a * 256 + d]) * sel[p * 256 + d] * float(succ[b * 256 + d]);
  }
  edges[(p * 16 + i) * 16 + c] = s;
}

// dst row r = src row a.rows[r]. Grid: (width, rows).
kernel void draft_gather(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                         constant GatherArgs &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  dst[ulong(gid.y) * a.width + gid.x] = src[ulong(a.rows[gid.y]) * a.width + gid.x];
}
