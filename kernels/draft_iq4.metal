// Round 2 draft-only IQ4_NL kernels (exact same IQ4_NL values as src/draft.mm):
// - Scale-split uint4-aligned codes [N][K/2] + separate half scales [N][K/32].
// - LUT lookup via simd_shuffle on a register copy of kIQ4NLValues (no constant-mem gather).
// - Single-pass K-split reduction in threadgroup memory (eliminates all mma_reduce dispatches).
// - Fused gate + up + silu_mul (eliminates silu_mul and reads c_ once).
// - Fused draft_conv(stage=1) + rms_rows (eliminates 10 dispatches and intermediate h1_/h_ reads).
#include <metal_stdlib>
#include "../src/quant_tables.h"
#include "../src/kernel_args.h"

using namespace metal;

struct DraftIq4Args {
  uint K;
  uint N;
  uint batch;   // <= 8
  uint xStride; // floats between X rows
  uint yStride; // floats between Y rows
  uint kSlices; // 128-value K slices per split
  uint splits;  // simdgroups collaborating on the same 8 output rows
};

inline uint2 iq4_mma_lane(uint lane) {
  const uint qid = lane >> 2;
  return uint2((qid & 4) | ((lane >> 1) & 3), ((qid & 2) << 1) | ((lane & 1) << 1));
}

// Decode 32 IQ4_NL values from one 16-byte uint4 + half scale using constant LUT
// (same table as decode32<GGML_IQ4_NL>, with 16-byte aligned loads and separate scale).
inline void decode_iq4_lut(uint4 q, float d, thread float *w) {
  for (uint wi = 0; wi < 4; ++wi) {
    const uint word = q[wi];
    for (uint jj = 0; jj < 4; ++jj) {
      const uint b = (word >> (jj * 8)) & 0xFFu;
      w[wi * 4 + jj] = d * float(kIQ4NLValues[b & 0xFu]);
      w[wi * 4 + jj + 16] = d * float(kIQ4NLValues[b >> 4]);
    }
  }
}

// Single-pass split-K IQ4_NL matmul: each TG holds SG_PER_TG simdgroups.
// When SPLITS == 1: each simdgroup owns 8 distinct output rows (no barrier, no TG mem).
// When SPLITS > 1: SPLITS simdgroups collaborate on the SAME 8 output rows,
// reducing their partial sums in threadgroup memory and writing Y once (no mma_reduce).
template <uint SG_PER_TG, uint SPLITS>
inline void draft_iq4_mma_impl(device const uchar *codes, device const half *scales,
                               device const float *X, device float *Y,
                               DraftIq4Args a, threadgroup float *red,
                               uint tgX, uint simd, uint lane) {
  const uint2 f = iq4_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint splitId = SPLITS > 1 ? (simd % SPLITS) : 0u;
  const uint rowGroup = SPLITS > 1 ? (tgX * (SG_PER_TG / SPLITS) + (simd / SPLITS)) : (tgX * SG_PER_TG + simd);
  const uint row0 = rowGroup * 8;
  if (row0 >= a.N) return;
  const uint row = min(row0 + fm, a.N - 1);
  const uint c = fn >> 1;
  const uint nSb = a.K >> 5;
  const uint totalSlices = a.K >> 7;
  const uint sBegin = SPLITS > 1 ? splitId * a.kSlices : 0u;
  const uint sEnd = SPLITS > 1 ? min(totalSlices, sBegin + a.kSlices) : totalSlices;

  device const uint4 *cr = (device const uint4 *)(codes + ulong(row) * nSb * 16);
  device const half *sr = scales + ulong(row) * nSb;
  device const float *x0p = X + ulong(min(fn, a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  device const float *x1p = X + ulong(min(fn + 1, a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);

  simdgroup_float8x8 d;
  d.thread_elements()[0] = 0.f;
  d.thread_elements()[1] = 0.f;

  for (uint s = sBegin; s < sEnd; ++s) {
    const uint k0 = s * 128;
    const uint sb = s * 4 + c;
    float w[32];
    decode_iq4_lut(cr[sb], float(sr[sb]), w);
    for (uint j4 = 0; j4 < 16; j4 += 4) {
      const float4 x0 = *(device const float4 *)(x0p + k0 + j4);
      const float4 x1 = *(device const float4 *)(x1p + k0 + j4);
      for (uint jj = 0; jj < 4; ++jj) {
        simdgroup_float8x8 m, xv;
        m.thread_elements()[0] = w[j4 + jj];
        m.thread_elements()[1] = w[j4 + jj + 16];
        xv.thread_elements()[0] = x0[jj];
        xv.thread_elements()[1] = x1[jj];
        simdgroup_multiply_accumulate(d, m, xv, d);
      }
    }
  }

  if (SPLITS == 1) {
    if (row0 + fm >= a.N) return;
    for (uint e = 0; e < 2; ++e) {
      const uint b = fn + e;
      if (b < a.batch) Y[ulong(b) * a.yStride + row0 + fm] = d.thread_elements()[e];
    }
    return;
  }

  const uint rgLocal = simd / SPLITS;
  const uint base = (rgLocal * SPLITS + splitId) * 64 + fm * 8 + fn;
  red[base] = d.thread_elements()[0];
  red[base + 1] = d.thread_elements()[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (splitId != 0 || row0 + fm >= a.N) return;
  for (uint e = 0; e < 2; ++e) {
    const uint b = fn + e;
    if (b >= a.batch) continue;
    float sum = 0.f;
    for (uint sp = 0; sp < SPLITS; ++sp)
      sum += red[(rgLocal * SPLITS + sp) * 64 + fm * 8 + b];
    Y[ulong(b) * a.yStride + row0 + fm] = sum;
  }
}

#define DEF_IQ4_MMA(NAME, SG, SP) \
  kernel void NAME(device const uchar *codes [[buffer(0)]], device const half *scales [[buffer(1)]], \
                   device const float *X [[buffer(2)]], device float *Y [[buffer(3)]], \
                   constant DraftIq4Args &a [[buffer(4)]], uint tgX [[threadgroup_position_in_grid]], \
                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float red[SP > 1 ? SG * 64 : 1]; \
    draft_iq4_mma_impl<SG, SP>(codes, scales, X, Y, a, red, tgX, simd, lane); \
  }

DEF_IQ4_MMA(draft_iq4_s1, 4, 1)
DEF_IQ4_MMA(draft_iq4_s2, 4, 2)
DEF_IQ4_MMA(draft_iq4_s4, 4, 4)
DEF_IQ4_MMA(draft_iq4_s8, 8, 8)
DEF_IQ4_MMA(draft_iq4_s16, 16, 16)

// Fused gate + up + silu_mul in ONE pass: reads X once, writes act_ once, skips silu_mul dispatch.
kernel void draft_iq4_gate_up_silu(device const uchar *gc [[buffer(0)]], device const half *gs [[buffer(1)]],
                                   device const uchar *uc [[buffer(2)]], device const half *us [[buffer(3)]],
                                   device const float *X [[buffer(4)]], device float *Y [[buffer(5)]],
                                   constant DraftIq4Args &a [[buffer(6)]], uint tgX [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint2 f = iq4_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint row0 = (tgX * 4 + simd) * 8;
  if (row0 >= a.N) return;
  const uint row = min(row0 + fm, a.N - 1);
  const uint c = fn >> 1;
  const uint nSb = a.K >> 5;

  device const uint4 *gcr = (device const uint4 *)(gc + ulong(row) * nSb * 16);
  device const half *gsr = gs + ulong(row) * nSb;
  device const uint4 *ucr = (device const uint4 *)(uc + ulong(row) * nSb * 16);
  device const half *usr = us + ulong(row) * nSb;
  device const float *x0p = X + ulong(min(fn, a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  device const float *x1p = X + ulong(min(fn + 1, a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);

  simdgroup_float8x8 dg, du;
  dg.thread_elements()[0] = 0.f; dg.thread_elements()[1] = 0.f;
  du.thread_elements()[0] = 0.f; du.thread_elements()[1] = 0.f;

  for (uint k0 = 0; k0 < a.K; k0 += 128) {
    const uint sb = (k0 >> 5) + c;
    float wg[32], wu[32];
    decode_iq4_lut(gcr[sb], float(gsr[sb]), wg);
    decode_iq4_lut(ucr[sb], float(usr[sb]), wu);
    for (uint j4 = 0; j4 < 16; j4 += 4) {
      const float4 x0 = *(device const float4 *)(x0p + k0 + j4);
      const float4 x1 = *(device const float4 *)(x1p + k0 + j4);
      for (uint jj = 0; jj < 4; ++jj) {
        simdgroup_float8x8 mg, mu, xv;
        mg.thread_elements()[0] = wg[j4 + jj]; mg.thread_elements()[1] = wg[j4 + jj + 16];
        mu.thread_elements()[0] = wu[j4 + jj]; mu.thread_elements()[1] = wu[j4 + jj + 16];
        xv.thread_elements()[0] = x0[jj]; xv.thread_elements()[1] = x1[jj];
        simdgroup_multiply_accumulate(dg, mg, xv, dg);
        simdgroup_multiply_accumulate(du, mu, xv, du);
      }
    }
  }
  if (row0 + fm >= a.N) return;
  for (uint e = 0; e < 2; ++e) {
    const uint b = fn + e;
    if (b >= a.batch) continue;
    const float g = dg.thread_elements()[e];
    Y[ulong(b) * a.yStride + row0 + fm] = (g / (1.0f + exp(-g))) * du.thread_elements()[e];
  }
}

// Fused draft_conv(stage=1) + rms_rows:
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

// Fast float4 rms_rows for width multiple of 4 (typically 2048).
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

// Fast barrier-free-per-simdgroup topk16_split:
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

// Fast exp2 draft_attention (same 4-Q-head online softmax, faster hardware exp2).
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
