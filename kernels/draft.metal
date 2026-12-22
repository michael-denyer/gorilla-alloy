// DFlash2 draft kernels (docs/spec/quant_draft_verify.md §2). Activations are
// F32; the draft's own weights are BF16 and go through matmul.metal.
#include <metal_stdlib>
#include "../src/kernel_args.h"

using namespace metal;

constant constexpr uint kDraftHidden = 2048, kDraftDyn = 512, kDraftGroups = 128, kDraftDim = 128;
constant constexpr uint kDraftWindow = 2048, kDraftKv = 256;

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

// Fused draft_conv(stage=1) + RMS norm:
// Computes hOut[r] = conv1(in, dyn, base, res)[r], then normed[r] = rms(hOut[r], eps) * w.
// One threadgroup of 256 threads per row (handles width == 2048 = 256 * 2 float4s).
kernel void draft_conv1_rms(device const float *in [[buffer(0)]], device const float *dyn [[buffer(1)]],
                            device const float *base [[buffer(2)]], device const float *res [[buffer(3)]],
                            device const float *w [[buffer(4)]], device float *hOut [[buffer(5)]],
                            device float *normed [[buffer(6)]], constant uint &rows [[buffer(7)]],
                            uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[8];
  const uint W = 2048;
  float4 vals[2];
  float ss = 0.0f;
  for (uint p = 0; p < 2; ++p) {
    const uint ch4 = t + p * 256;
    const uint ch = ch4 * 4;
    const uint g = ch >> 4;
    const ulong idx = ulong(row) * W + ch;
    const float4 in0 = *(device const float4 *)(in + idx);
    const float4 b0 = *(device const float4 *)(base + 2 * W + ch);
    const float d0 = dyn[row * 512 + 2 * 128 + g];
    float4 v = in0 * (b0 + d0);
    if (row > 0) {
      const float4 in1 = *(device const float4 *)(in + idx - W);
      const float4 b1 = *(device const float4 *)(base + 3 * W + ch);
      const float d1 = dyn[row * 512 + 3 * 128 + g];
      v += in1 * (b1 + d1);
    }
    v += *(device const float4 *)(res + idx);
    vals[p] = v;
    *(device float4 *)(hOut + idx) = v;
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if ((t & 31u) == 0) partial[t >> 5] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += partial[i];
  const float inv = rsqrt(total / float(W) + 1e-6f);
  for (uint p = 0; p < 2; ++p) {
    const uint ch = (t + p * 256) * 4;
    const float4 ww = *(device const float4 *)(w + ch);
    *(device float4 *)(normed + ulong(row) * W + ch) = vals[p] * inv * ww;
  }
}

// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w, for a width that is a multiple of 4. A threadgroup of 256 a row.
kernel void draft_rms_rows_f4(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                              device float *out [[buffer(2)]], constant RmsArgs &a [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[8];
  const uint n4 = a.width >> 2;
  device const float4 *xr = (device const float4 *)(x + ulong(row) * a.width);
  device const float4 *wr = (device const float4 *)w;
  device float4 *orow = (device float4 *)(out + ulong(row) * a.width);
  float s = 0.0f;
  for (uint i = t; i < n4; i += 256) {
    const float4 v = xr[i];
    s += dot(v, v);
  }
  s = simd_sum(s);
  if ((t & 31u) == 0) partial[t >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += partial[i];
  const float inv = rsqrt(total / float(a.width) + a.eps);
  for (uint i = t; i < n4; i += 256) orow[i] = xr[i] * inv * wr[i];
}

// Pass 1 of the top 16: the 16 largest of a 32nd of the row's values, best first (ties to the smaller
// token), and their tokens. Grid: (32, rows) of 256 threads, at most 12 values each, so a.n is at most
// 98,304, and a multiple of 4.
// Each of 8 simdgroups finds its own top-16 in registers with 0 TG barriers inside the loop,
// then 1 TG barrier publishes gv/gi and lane 0 of sg 0 merges the 8 sorted lists.
inline bool r2_ranks_before(float va, uint ia, float vb, uint ib) { return va > vb || (va == vb && ia < ib); }

kernel void draft_topk16_split_fast(device const float *x [[buffer(0)]], device uint *tmpIds [[buffer(1)]],
                                    device float *tmpVals [[buffer(2)]], constant TopkArgs &a [[buffer(3)]],
                                    uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float gv[8][16];
  threadgroup uint gi[8][16];
  const uint s = g.x, row = g.y;
  const uint n4 = a.n / 4;
  const uint chunk4 = (n4 + 31) / 32;
  const uint begin4 = s * chunk4;
  const uint end4 = min(n4, begin4 + chunk4);
  device const float4 *xr4 = (device const float4 *)(x + ulong(row) * a.n);

  float4 v0 = float4(-INFINITY), v1 = float4(-INFINITY), v2 = float4(-INFINITY);
  const uint i0 = begin4 + t;
  const uint i1 = begin4 + t + 256;
  const uint i2 = begin4 + t + 512;
  if (i0 < end4) v0 = xr4[i0];
  if (i1 < end4) v1 = xr4[i1];
  if (i2 < end4) v2 = xr4[i2];

  const auto idFor = [&](uint idx4, uint e) -> uint {
    const uint c = idx4 * 4 + e;
    return c < a.split ? c : c + a.offset;
  };

  for (uint k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    uint bj = 0;
#define CHECK_L(VV, II, EE, JJ) \
    { const float cv = VV[EE]; if (cv > bv || (cv == bv && II != 0xFFFFFFFFu && idFor(II, EE) < bi)) { bv = cv; bi = (cv == -INFINITY) ? 0xFFFFFFFFu : idFor(II, EE); bj = JJ; } }
    if (i0 < end4) { CHECK_L(v0, i0, 0, 0) CHECK_L(v0, i0, 1, 1) CHECK_L(v0, i0, 2, 2) CHECK_L(v0, i0, 3, 3) }
    if (i1 < end4) { CHECK_L(v1, i1, 0, 4) CHECK_L(v1, i1, 1, 5) CHECK_L(v1, i1, 2, 6) CHECK_L(v1, i1, 3, 7) }
    if (i2 < end4) { CHECK_L(v2, i2, 0, 8) CHECK_L(v2, i2, 1, 9) CHECK_L(v2, i2, 2, 10) CHECK_L(v2, i2, 3, 11) }
#undef CHECK_L
    const float wv = simd_max(bv);
    const uint wi = simd_min(bv == wv ? bi : 0xFFFFFFFFu);
    if (lane == 0) gv[sg][k] = wv, gi[sg][k] = wi;
    if (bv == wv && bi == wi) {
      switch (bj) {
      case 0: v0.x = -INFINITY; break; case 1: v0.y = -INFINITY; break;
      case 2: v0.z = -INFINITY; break; case 3: v0.w = -INFINITY; break;
      case 4: v1.x = -INFINITY; break; case 5: v1.y = -INFINITY; break;
      case 6: v1.z = -INFINITY; break; case 7: v1.w = -INFINITY; break;
      case 8: v2.x = -INFINITY; break; case 9: v2.y = -INFINITY; break;
      case 10: v2.z = -INFINITY; break; case 11: v2.w = -INFINITY; break;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  // Lane l (0..7) reads simdgroup l's 16 values into registers? Even faster: lane 0..15 wait — 8 sorted lists in TG mem.
  if (lane != 0) return;
  uint head[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint outBase = (row * 32 + s) * 16;
  for (uint k = 0; k < 16; ++k) {
    uint bestG = 0;
    float bestV = head[0] < 16 ? gv[0][head[0]] : -INFINITY;
    uint bestI = head[0] < 16 ? gi[0][head[0]] : 0xFFFFFFFFu;
    for (uint gg = 1; gg < 8; ++gg) {
      const float cv = head[gg] < 16 ? gv[gg][head[gg]] : -INFINITY;
      const uint ci = head[gg] < 16 ? gi[gg][head[gg]] : 0xFFFFFFFFu;
      if (r2_ranks_before(cv, ci, bestV, bestI)) bestG = gg, bestV = cv, bestI = ci;
    }
    ++head[bestG];
    tmpIds[outBase + k] = bestI;
    tmpVals[outBase + k] = bestV;
  }
}

// Block row r, KV head kh = g.y / 2, query heads 4 * g.y .. 4 * g.y + 3: online softmax over the context
// positions in the window and block rows 0..r. Each of 8 simdgroups takes every eighth key, and each lane
// one float4 of the 128-dim head. Grid: (rows, 4) of 256 threads.
kernel void draft_attention_exp2(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                                 device const float *v [[buffer(2)]], device const float *ringK [[buffer(3)]],
                                 device const float *ringV [[buffer(4)]], device float *out [[buffer(5)]],
                                 constant DraftAttnArgs &a [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[8][4];
  threadgroup float sd[8][4];
  threadgroup float4 sacc[8][4][32];
  const uint r = g.x, hBase = g.y * 4, kh = g.y >> 1;
  const float scaleLog2 = rsqrt(128.0f) * 1.4426950408889634f;
  float4 qv[4], acc[4];
  float m[4], den[4];
  for (uint hh = 0; hh < 4; ++hh) {
    qv[hh] = ((device const float4 *)(q + r * 2048 + (hBase + hh) * 128))[lane] * scaleLog2;
    acc[hh] = float4(0.0f);
    m[hh] = -INFINITY;
    den[hh] = 0.0f;
  }
  const uint end = a.position + r + 1;
  const uint first = end > 2048 ? end - 2048 : 0;
  const uint context = a.position - first, total = context + r + 1;
  const uint kvOff = kh * 128;
  for (uint j = sg; j < total; j += 8) {
    const uint ringSlot = (first + j) & 2047u;
    device const float4 *kr = (device const float4 *)(j < context ? ringK + ulong(ringSlot) * 256 + kvOff
                                                                  : k + (j - context) * 256 + kvOff);
    device const float4 *vr = (device const float4 *)(j < context ? ringV + ulong(ringSlot) * 256 + kvOff
                                                                  : v + (j - context) * 256 + kvOff);
    const float4 kv = kr[lane];
    const float4 vv = vr[lane];
    for (uint hh = 0; hh < 4; ++hh) {
      const float s = simd_sum(dot(qv[hh], kv));
      if (s > m[hh]) {
        const float rescale = exp2(m[hh] - s);
        acc[hh] *= rescale;
        den[hh] *= rescale;
        m[hh] = s;
      }
      const float p = exp2(s - m[hh]);
      den[hh] += p;
      acc[hh] += p * vv;
    }
  }
  for (uint hh = 0; hh < 4; ++hh) {
    if (lane == 0) sm[sg][hh] = m[hh], sd[sg][hh] = den[hh];
    sacc[sg][hh][lane] = acc[hh];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4) {
    const uint hh = sg;
    float mx = -INFINITY;
    for (uint s = 0; s < 8; ++s) mx = max(mx, sm[s][hh]);
    float dsum = 0.0f;
    float4 sum = float4(0.0f);
    for (uint s = 0; s < 8; ++s) {
      if (sd[s][hh] > 0.0f) {
        const float ws = exp2(sm[s][hh] - mx);
        dsum += sd[s][hh] * ws;
        sum += sacc[s][hh][lane] * ws;
      }
    }
    ((device float4 *)(out + r * 2048 + (hBase + hh) * 128))[lane] = sum / dsum;
  }
}

// Fused prepare of Q (16 heads) and K (2 heads) in one dispatch: grid (rows, 18) of 64 threads.
kernel void draft_qk_prepare(device float *q [[buffer(0)]], device const float *qw [[buffer(1)]],
                             device float *k [[buffer(2)]], device const float *kw [[buffer(3)]],
                             device const float *invFreq [[buffer(4)]], constant uint &position [[buffer(5)]],
                             uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[2];
  const bool isK = g.y >= 16;
  const uint head = isK ? (g.y - 16) : g.y;
  const uint stride = isK ? 256u : 2048u;
  device float *h = (isK ? k : q) + ulong(g.x) * stride + head * 128u;
  device const float *w = isK ? kw : qw;
  const float v0 = h[t], v1 = h[t + 64];
  float s = simd_sum(v0 * v0 + v1 * v1);
  if ((t & 31u) == 0) partial[t >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((partial[0] + partial[1]) / 128.0f + 1e-6f);
  const float n0 = v0 * inv * w[t], n1 = v1 * inv * w[t + 64];
  const float angle = float(position + g.x) * invFreq[t];
  const float c = precise::cos(angle), sn = precise::sin(angle);
  h[t] = n0 * c - n1 * sn;
  h[t + 64] = n1 * c + n0 * sn;
}
