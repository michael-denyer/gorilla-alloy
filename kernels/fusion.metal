// Kernels around the matrix products: the hyper-connection norms, attention decode and combine, the PLE hash and argmax.
#include <metal_stdlib>
#include "kv_layout.h"
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kFStreams = 4;
constant constexpr uint kFHidden = 2048;
constant constexpr uint kFWidth = kFStreams * kFHidden;
constant constexpr float kFEps = 1e-6f;
constant constexpr float kFLog2e = 1.44269504089f;

inline float f_bf16r(float x) { return float(bfloat(x)); }
inline float f_sigm(float x) { return 1.f / (1.f + fast::exp2(-kFLog2e * x)); }

// Finishes wNew deterministically across the 4 stream threadgroups of a row.
inline void hc_finish_wnew(threadgroup float (&scratch)[5][8], float scale, uint row, uint s,
                           device coherent(device) float4 *wPart, device atomic_uint *done,
                           device float *wNew) {
  float4 pv(0.f);
  for (uint k = 0; k < 8; ++k) {
    pv.x += scratch[1][k];
    pv.y += scratch[2][k];
    pv.z += scratch[3][k];
    pv.w += scratch[4][k];
  }
  wPart[row * kFStreams + s] = pv * scale;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  const uint prev = atomic_fetch_add_explicit(done + row, 1u, memory_order_relaxed);
  if (prev == kFStreams - 1u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const float4 tot =
        wPart[row * kFStreams + 0] + wPart[row * kFStreams + 1] + wPart[row * kFStreams + 2] + wPart[row * kFStreams + 3];
    for (uint j = 0; j < 4; ++j) wNew[row * kFStreams + j] = 2.f * f_sigm(tot[j] / float(kFStreams));
    atomic_store_explicit(done + row, 0u, memory_order_relaxed);
  }
}

// One mix's norm, with an optional combine first and optional injection weights:
//   n[row][c] = bf16(streams * rsqrt(mean sq + eps) * norm[c]), c = s * 2048 + d
//   wNew[row][j] = 2 sigma((inject[j] . v) / 4), v the unrounded normalized values
// Grid: (rows, 4), group: (256). One threadgroup per (row, stream) fills the GPU across small batches;
// issues all loads before the combine store, uses one barrier, and combines the 4 streams' wPart in the last TG.
kernel void hc_norm_f32_1bwl(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                             device const float *inject [[buffer(2)]], device bfloat *n [[buffer(3)]],
                             device float *wNew [[buffer(4)]], device const float *branch [[buffer(5)]],
                             device const float *wPrev [[buffer(6)]], device coherent(device) float4 *wPart [[buffer(7)]],
                             device atomic_uint *done [[buffer(8)]], constant HcNormArgs &a [[buffer(9)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[5][8];
  const uint row = tg.x;
  const uint s = tg.y;
  const uint sg = tid >> 5;
  const uint lane = tid & 31;
  const uint d0 = tid * 4;
  const uint d1 = d0 + 1024;
  const uint c0 = s * kFHidden + d0;
  const uint c1 = s * kFHidden + d1;

  device float4 *st4 = (device float4 *)(streams + ulong(row) * kFWidth);
  device const float4 *nm4 = (device const float4 *)norm;
  device bfloat4 *n4 = (device bfloat4 *)(n + ulong(row) * kFWidth);

  float4 x0 = st4[c0 >> 2];
  float4 x1 = st4[c1 >> 2];
  const float4 nm0 = nm4[c0 >> 2];
  const float4 nm1 = nm4[c1 >> 2];
  if (a.combine) {
    device const float4 *br4 = (device const float4 *)(branch + ulong(row) * kFHidden);
    const float wp = wPrev[row * kFStreams + s];
    x0 = x0 + br4[d0 >> 2] * wp;
    x1 = x1 + br4[d1 >> 2] * wp;
  }
  float4 xn0 = x0 * nm0;
  float4 xn1 = x1 * nm1;
  float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
  if (a.inject) {
    device const float4 *inj4 = (device const float4 *)inject;
    const uint wq = kFWidth >> 2;
    p0 = dot(xn0, inj4[0 * wq + (c0 >> 2)]) + dot(xn1, inj4[0 * wq + (c1 >> 2)]);
    p1 = dot(xn0, inj4[1 * wq + (c0 >> 2)]) + dot(xn1, inj4[1 * wq + (c1 >> 2)]);
    p2 = dot(xn0, inj4[2 * wq + (c0 >> 2)]) + dot(xn1, inj4[2 * wq + (c1 >> 2)]);
    p3 = dot(xn0, inj4[3 * wq + (c0 >> 2)]) + dot(xn1, inj4[3 * wq + (c1 >> 2)]);
  }
  if (a.combine) {
    st4[c0 >> 2] = x0;
    st4[c1 >> 2] = x1;
  }
  float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  if (a.inject) p0 = simd_sum(p0), p1 = simd_sum(p1), p2 = simd_sum(p2), p3 = simd_sum(p3);
  if (lane == 0) {
    scratch[0][sg] = ss;
    if (a.inject) scratch[1][sg] = p0, scratch[2][sg] = p1, scratch[3][sg] = p2, scratch[4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ssTot = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3] +
                scratch[0][4] + scratch[0][5] + scratch[0][6] + scratch[0][7];
  const float scale = rsqrt(ssTot / float(kFHidden) + kFEps);
  const bfloat4 nb0 = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  const bfloat4 nb1 = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  n4[c0 >> 2] = nb0;
  n4[c1 >> 2] = nb1;
  if (a.inject && tid == 0) hc_finish_wnew(scratch, scale, row, s, wPart, done, wNew);
}

// hc_norm_f32_1bwl with the same bits, reading lossless interleaved Q8_0 inject weights:
// inject layout: uint4 qs[2048] (4 char4s per 4-element group, 32768 B) | half4 scales[256] (2048 B).
// 3.76x smaller inject bandwidth (34.8 KB vs 128 KB) and 4x fewer inject load instructions.
kernel void hc_norm_q8_1bwl(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                            device const uchar *inject [[buffer(2)]], device bfloat *n [[buffer(3)]],
                            device float *wNew [[buffer(4)]], device const float *branch [[buffer(5)]],
                            device const float *wPrev [[buffer(6)]], device coherent(device) float4 *wPart [[buffer(7)]],
                            device atomic_uint *done [[buffer(8)]], constant HcNormArgs &a [[buffer(9)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[5][8];
  const uint row = tg.x;
  const uint s = tg.y;
  const uint sg = tid >> 5;
  const uint lane = tid & 31;
  const uint d0 = tid * 4;
  const uint d1 = d0 + 1024;
  const uint c0 = s * kFHidden + d0;
  const uint c1 = s * kFHidden + d1;

  device float4 *st4 = (device float4 *)(streams + ulong(row) * kFWidth);
  device const float4 *nm4 = (device const float4 *)norm;
  device bfloat4 *n4 = (device bfloat4 *)(n + ulong(row) * kFWidth);

  float4 x0 = st4[c0 >> 2];
  float4 x1 = st4[c1 >> 2];
  const float4 nm0 = nm4[c0 >> 2];
  const float4 nm1 = nm4[c1 >> 2];
  if (a.combine) {
    device const float4 *br4 = (device const float4 *)(branch + ulong(row) * kFHidden);
    const float wp = wPrev[row * kFStreams + s];
    x0 = x0 + br4[d0 >> 2] * wp;
    x1 = x1 + br4[d1 >> 2] * wp;
  }
  const float4 xn0 = x0 * nm0;
  const float4 xn1 = x1 * nm1;
  float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
  if (a.inject) {
    device const uint4 *iq = (device const uint4 *)inject;
    device const half4 *isc = (device const half4 *)(inject + 32768);
    const uint4 u0 = iq[c0 >> 2];
    const uint4 u1 = iq[c1 >> 2];
    const float4 sc0 = float4(isc[c0 >> 5]);
    const float4 sc1 = float4(isc[c1 >> 5]);
    p0 = dot(xn0, float4(as_type<char4>(u0.x)) * sc0.x) + dot(xn1, float4(as_type<char4>(u1.x)) * sc1.x);
    p1 = dot(xn0, float4(as_type<char4>(u0.y)) * sc0.y) + dot(xn1, float4(as_type<char4>(u1.y)) * sc1.y);
    p2 = dot(xn0, float4(as_type<char4>(u0.z)) * sc0.z) + dot(xn1, float4(as_type<char4>(u1.z)) * sc1.z);
    p3 = dot(xn0, float4(as_type<char4>(u0.w)) * sc0.w) + dot(xn1, float4(as_type<char4>(u1.w)) * sc1.w);
  }
  if (a.combine) {
    st4[c0 >> 2] = x0;
    st4[c1 >> 2] = x1;
  }
  const float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  if (a.inject) p0 = simd_sum(p0), p1 = simd_sum(p1), p2 = simd_sum(p2), p3 = simd_sum(p3);
  if (lane == 0) {
    scratch[0][sg] = ss;
    if (a.inject) scratch[1][sg] = p0, scratch[2][sg] = p1, scratch[3][sg] = p2, scratch[4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3] +
                      scratch[0][4] + scratch[0][5] + scratch[0][6] + scratch[0][7];
  const float scale = rsqrt(ssTot / float(kFHidden) + kFEps);
  const bfloat4 nb0 = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  const bfloat4 nb1 = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  n4[c0 >> 2] = nb0;
  n4[c1 >> 2] = nb1;
  if (a.inject && tid == 0) hc_finish_wnew(scratch, scale, row, s, wPart, done, wNew);
}

// Fused moe_combine_bf16 + hc_norm_q8_1bwl: combines the 9 routed+shared BF16 expert outputs directly
// into streams * wPrev without a separate branch DRAM round-trip (-39 dispatches in decode!).
// Exact bit-for-bit match to moe_combine_bf16 (bf16-rounded sum) followed by hc_norm_q8_1bwl.
kernel void moe_combine_hc_norm_q8_1bwl(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                                       device const uchar *inject [[buffer(2)]], device bfloat *n [[buffer(3)]],
                                       device float *wNew [[buffer(4)]], device const bfloat *expOut [[buffer(5)]],
                                       device const float *routeW [[buffer(6)]], device const float *wPrev [[buffer(7)]],
                                       device coherent(device) float4 *wPart [[buffer(8)]],
                                       device atomic_uint *done [[buffer(9)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[5][8];
  const uint row = tg.x;
  const uint s = tg.y;
  const uint sg = tid >> 5;
  const uint lane = tid & 31;
  const uint d0 = tid * 4;
  const uint d1 = d0 + 1024;
  const uint c0 = s * kFHidden + d0;
  const uint c1 = s * kFHidden + d1;

  device float4 *st4 = (device float4 *)(streams + ulong(row) * kFWidth);
  device const float4 *nm4 = (device const float4 *)norm;
  device bfloat4 *n4 = (device bfloat4 *)(n + ulong(row) * kFWidth);

  float4 b0 = float4(0.f), b1 = float4(0.f);
  for (uint r = 0; r < 9u; ++r) {
    const float rw = routeW[row * 9u + r];
    const ulong base = (ulong(row) * 9u + r) * kFHidden;
    b0 += rw * float4(*(device const bfloat4 *)(expOut + base + d0));
    b1 += rw * float4(*(device const bfloat4 *)(expOut + base + d1));
  }
  const float4 br0 = float4(bfloat(b0.x), bfloat(b0.y), bfloat(b0.z), bfloat(b0.w));
  const float4 br1 = float4(bfloat(b1.x), bfloat(b1.y), bfloat(b1.z), bfloat(b1.w));
  const float wp = wPrev[row * kFStreams + s];
  const float4 x0 = st4[c0 >> 2] + br0 * wp;
  const float4 x1 = st4[c1 >> 2] + br1 * wp;
  const float4 xn0 = x0 * nm4[c0 >> 2];
  const float4 xn1 = x1 * nm4[c1 >> 2];

  device const uint4 *iq = (device const uint4 *)inject;
  device const half4 *isc = (device const half4 *)(inject + 32768);
  const uint4 u0 = iq[c0 >> 2];
  const uint4 u1 = iq[c1 >> 2];
  const float4 sc0 = float4(isc[c0 >> 5]);
  const float4 sc1 = float4(isc[c1 >> 5]);
  float p0 = dot(xn0, float4(as_type<char4>(u0.x)) * sc0.x) + dot(xn1, float4(as_type<char4>(u1.x)) * sc1.x);
  float p1 = dot(xn0, float4(as_type<char4>(u0.y)) * sc0.y) + dot(xn1, float4(as_type<char4>(u1.y)) * sc1.y);
  float p2 = dot(xn0, float4(as_type<char4>(u0.z)) * sc0.z) + dot(xn1, float4(as_type<char4>(u1.z)) * sc1.z);
  float p3 = dot(xn0, float4(as_type<char4>(u0.w)) * sc0.w) + dot(xn1, float4(as_type<char4>(u1.w)) * sc1.w);

  st4[c0 >> 2] = x0;
  st4[c1 >> 2] = x1;
  const float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  p0 = simd_sum(p0), p1 = simd_sum(p1), p2 = simd_sum(p2), p3 = simd_sum(p3);
  if (lane == 0) {
    scratch[0][sg] = ss;
    scratch[1][sg] = p0, scratch[2][sg] = p1, scratch[3][sg] = p2, scratch[4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3] +
                      scratch[0][4] + scratch[0][5] + scratch[0][6] + scratch[0][7];
  const float scale = rsqrt(ssTot / float(kFHidden) + kFEps);
  n4[c0 >> 2] = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  n4[c1 >> 2] = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  if (tid == 0) hc_finish_wnew(scratch, scale, row, s, wPart, done, wNew);
}

// Coalesced GQA-8 attention decode: 1 threadgroup = (row r, KV head kh, split s),
// 256 threads = 8 simdgroups (the 8 query heads sharing kh).
// All 8 simdgroups cooperatively load 8 tokens of K and V (100% coalesced char4)
// into 4.1 KB TG memory once and reuse across all 8 query heads (8x less KV traffic).
// Split s takes the row's tokens (the committed ones, then the row's path) from s * kAttnSplit on, and
// writes its running max, sum and unnormalized outputs to part; a split past the last token writes nothing.
// When Direct==true (splits==1), fuses sigmoid(gate) and writes gOutBf directly.
template <bool Direct>
inline void attn_decode_gqa8_impl(device const float *qIn, device const char *kCodes, device const float *kScales,
                                  device const char *vCodes, device const float *vScales, device float *part,
                                  device const float *Q, device bfloat *gOutBf,
                                  constant StepTree &step, threadgroup char4 *kTile, threadgroup char4 *vTile,
                                  threadgroup float *kSc, threadgroup float *vSc, uint3 tg, uint sg, uint lane) {
  const uint r = tg.x, kh = tg.y, qh = kh * 8 + sg, first = tg.z * kAttnSplit;
  const uint last = step.position + step.depth[r];
  if (first > last) return;
  const uint end = min(last, first + kAttnSplit - 1);
  const auto slotOf = [&](uint p) -> ulong {
    return p < step.position ? p : step.position + step.path[r][p - step.position];
  };

  device const float4 *qr4 = (device const float4 *)(qIn + ulong(r) * 4096 + qh * 256);
  const float4 q0 = qr4[lane * 2];
  const float4 q1 = qr4[lane * 2 + 1];

  float m = -INFINITY, l = 0.f;
  float4 O0 = float4(0.f), O1 = float4(0.f);

  for (uint base = first; base <= end; base += 8) {
    const uint n = min(8u, end + 1 - base);
    if (sg < n) {
      const ulong slot = slotOf(base + sg);
      const ulong bBase = (ulong(slot >> 2) * 2u + kh) * 1024u + (lane >> 2) * 128u + (lane & 3u) * 4u + (slot & 3u);
      char kv[8], vv[8];
#pragma unroll
      for (uint y = 0u; y < 8u; ++y) {
        kv[y] = kCodes[bBase + y * 16u];
        vv[y] = vCodes[bBase + y * 16u];
      }
      kTile[sg * 64 + lane * 2] = char4(kv[0], kv[1], kv[2], kv[3]);
      kTile[sg * 64 + lane * 2 + 1] = char4(kv[4], kv[5], kv[6], kv[7]);
      vTile[sg * 64 + lane * 2] = char4(vv[0], vv[1], vv[2], vv[3]);
      vTile[sg * 64 + lane * 2 + 1] = char4(vv[4], vv[5], vv[6], vv[7]);
      if (lane == 0) {
        kSc[sg] = kScales[slot * 2 + kh] * 0.0625f;
        vSc[sg] = vScales[slot * 2 + kh];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[8];
    float tileMax = -INFINITY;
    for (uint t = 0; t < n; ++t) {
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
    for (uint t = 0; t < n; ++t) {
      const float p = fast::exp(sc[t] - mNew);
      l += p;
      const float pt = f_bf16r(p * vSc[t]);
      const char4 v0 = vTile[t * 64 + lane * 2];
      const char4 v1 = vTile[t * 64 + lane * 2 + 1];
      O0 = fma(float4(v0), pt, O0);
      O1 = fma(float4(v1), pt, O1);
    }
    m = mNew;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (Direct) {
    device const float4 *g4 = (device const float4 *)(Q + ulong(r) * 8192 + qh * 512 + 256);
    const float4 gate0 = g4[lane * 2];
    const float4 gate1 = g4[lane * 2 + 1];
    const float4 att0 = float4(f_bf16r(O0.x / l), f_bf16r(O0.y / l), f_bf16r(O0.z / l), f_bf16r(O0.w / l));
    const float4 att1 = float4(f_bf16r(O1.x / l), f_bf16r(O1.y / l), f_bf16r(O1.z / l), f_bf16r(O1.w / l));
    const bfloat4 b0 = bfloat4(bfloat(att0.x * f_sigm(gate0.x)), bfloat(att0.y * f_sigm(gate0.y)),
                               bfloat(att0.z * f_sigm(gate0.z)), bfloat(att0.w * f_sigm(gate0.w)));
    const bfloat4 b1 = bfloat4(bfloat(att1.x * f_sigm(gate1.x)), bfloat(att1.y * f_sigm(gate1.y)),
                               bfloat(att1.z * f_sigm(gate1.z)), bfloat(att1.w * f_sigm(gate1.w)));
    device bfloat4 *outBf4 = (device bfloat4 *)(gOutBf + ulong(r) * 4096 + qh * 256);
    outBf4[lane * 2] = b0;
    outBf4[lane * 2 + 1] = b1;
  } else {
    device float *out = part + ((ulong(r) * 16 + qh) * kAttnSplits + tg.z) * kAttnPart;
    if (lane == 0) out[0] = m, out[1] = l;
    device float4 *op4 = (device float4 *)(out + 2);
    op4[lane * 2] = O0;
    op4[lane * 2 + 1] = O1;
  }
}

kernel void attn_decode_gqa8(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                             device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                             device const float *vScales [[buffer(4)]], device float *part [[buffer(5)]],
                             constant StepTree &step [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup char4 kTile[8 * 64];
  threadgroup char4 vTile[8 * 64];
  threadgroup float kSc[8];
  threadgroup float vSc[8];
  attn_decode_gqa8_impl<false>(qIn, kCodes, kScales, vCodes, vScales, part, nullptr, nullptr, step,
                               kTile, vTile, kSc, vSc, tg, sg, lane);
}

kernel void attn_decode_gqa8_direct(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                                    device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                                    device const float *vScales [[buffer(4)]], device const float *Q [[buffer(5)]],
                                    device bfloat *gOutBf [[buffer(6)]], constant StepTree &step [[buffer(7)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup char4 kTile[8 * 64];
  threadgroup char4 vTile[8 * 64];
  threadgroup float kSc[8];
  threadgroup float vSc[8];
  attn_decode_gqa8_impl<true>(qIn, kCodes, kScales, vCodes, vScales, nullptr, Q, gOutBf, step,
                              kTile, vTile, kSc, vSc, tg, sg, lane);
}

// Merges a row's splits in order and writes bf16(bf16(O / l) * sigmoid(gate)) to gOutBf (BF16).
// Grid: (rows, 16), Group: 32.
kernel void attn_combine_f4(device const float *part [[buffer(0)]], device const float *Q [[buffer(1)]],
                            device bfloat *gOutBf [[buffer(2)]], constant StepTree &step [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, qh = tg.y;
  const uint splits = (step.position + step.depth[r]) / kAttnSplit + 1;
  device const float *in = part + (ulong(r) * 16 + qh) * kAttnSplits * kAttnPart;
  float M = -INFINITY;
  for (uint s = 0; s < splits; ++s) M = max(M, in[s * kAttnPart]);
  float l = 0.f;
  float4 O0 = float4(0.f), O1 = float4(0.f);
  for (uint s = 0; s < splits; ++s) {
    device const float *ps = in + s * kAttnPart;
    const float w = fast::exp(ps[0] - M);
    l += ps[1] * w;
    device const float4 *p4 = (device const float4 *)(ps + 2);
    O0 += p4[lane * 2] * w;
    O1 += p4[lane * 2 + 1] * w;
  }
  device const float4 *g4 = (device const float4 *)(Q + ulong(r) * 8192 + qh * 512 + 256);
  const float4 gate0 = g4[lane * 2];
  const float4 gate1 = g4[lane * 2 + 1];
  const float4 att0 = float4(f_bf16r(O0.x / l), f_bf16r(O0.y / l), f_bf16r(O0.z / l), f_bf16r(O0.w / l));
  const float4 att1 = float4(f_bf16r(O1.x / l), f_bf16r(O1.y / l), f_bf16r(O1.z / l), f_bf16r(O1.w / l));
  const bfloat4 b0 = bfloat4(bfloat(att0.x * f_sigm(gate0.x)), bfloat(att0.y * f_sigm(gate0.y)),
                             bfloat(att0.z * f_sigm(gate0.z)), bfloat(att0.w * f_sigm(gate0.w)));
  const bfloat4 b1 = bfloat4(bfloat(att1.x * f_sigm(gate1.x)), bfloat(att1.y * f_sigm(gate1.y)),
                             bfloat(att1.z * f_sigm(gate1.z)), bfloat(att1.w * f_sigm(gate1.w)));
  device bfloat4 *outBf4 = (device bfloat4 *)(gOutBf + ulong(r) * 4096 + qh * 256);
  outBf4[lane * 2] = b0;
  outBf4[lane * 2 + 1] = b1;
}

// 16 row ids per row from the token and the two before it, one 64-bit modulo a thread.
// Grid: (16, rows), threads (16, 1).
kernel void ple_hash_par(device const uint *tokens [[buffer(0)]], device const uint *before [[buffer(1)]],
                         device uint *idx [[buffer(2)]], constant PleArgs &a [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint g = gid.x, row = gid.y;
  ulong c[3];
  c[0] = tokens[row];
  bool cut = false;
  for (uint back = 1; back <= 2; ++back) {
    const uint prev = before[row * 2 + back - 1];
    cut = cut || prev == kPleNone || prev == a.eos;
    c[back] = cut ? a.eos : prev;
  }
  const ulong h2 = (c[0] * a.mult[0]) ^ (c[1] * a.mult[1]);
  const ulong h = g < 8 ? h2 : (h2 ^ (c[2] * a.mult[2]));
  idx[row * 16 + g] = uint(h % a.vocab[g]) + a.offset[g];
}

// Vectorized argmax over vocab (must be a multiple of 4), ties to lowest id.
kernel void argmax_rows_v4(device const float *logits [[buffer(0)]], device uint *out [[buffer(1)]],
                           constant uint &vocab [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  device const float4 *x4 = (device const float4 *)(logits + ulong(row) * vocab);
  const uint n4 = vocab >> 2;
  float best = -INFINITY;
  uint idx = 0xFFFFFFFFu;
  for (uint i = tid; i < n4; i += 1024) {
    const float4 v = x4[i];
    const uint b = i << 2;
    if (v.x > best) best = v.x, idx = b;
    if (v.y > best) best = v.y, idx = b + 1;
    if (v.z > best) best = v.z, idx = b + 2;
    if (v.w > best) best = v.w, idx = b + 3;
  }
  const float m = simd_max(best);
  const uint mi = simd_min(best == m ? idx : 0xFFFFFFFFu);
  if (tid % 32 == 0) bv[tid / 32] = m, bi[tid / 32] = mi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0];
    uint ii = bi[0];
    for (uint k = 1; k < 32; ++k)
      if (bv[k] > b || (bv[k] == b && bi[k] < ii)) b = bv[k], ii = bi[k];
    out[row] = ii;
  }
}
