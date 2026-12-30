// Chunked prefill elementwise, HyperConnection, PLE, and handoff kernels (bfloat16 activations and residual streams).
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include "prefill_args.h"
#include "../src/types.h"
using namespace metal;

constant constexpr uint kPStreams = 4u;
constant constexpr uint kPHidden = 2048u;
constant constexpr uint kPWidth = kPStreams * kPHidden;
constant constexpr float kPEps = 1e-6f;
constant constexpr float kPLog2e = 1.44269504089f;
constant constexpr uint kPleNoneP = 0xFFFFFFFFu;

inline float p_sigm(float x) { return 1.f / (1.f + fast::exp2(-kPLog2e * x)); }
inline float p_silu(float x) { return x / (1.f + fast::exp2(-kPLog2e * x)); }

inline float p_tg_sum(float v, threadgroup float *scratch, uint tid) {
  v = simd_sum(v);
  const uint sg = tid >> 5, lane = tid & 31u;
  if (lane == 0u) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.f;
  if (sg == 0u) {
    s = lane < 8u ? scratch[lane] : 0.f;
    s = simd_sum(s);
    if (lane == 0u) scratch[0] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = scratch[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

// Embed tokens[0..rows-1] into all 4 bf16 hyper-connection streams.
// Grid: (2048, rows), group: (256, 1).
kernel void prefill_hc_init(device const ushort *embd [[buffer(0)]], device const uint *tokens [[buffer(1)]],
                            device bfloat *streams [[buffer(2)]], constant uint &vocab [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, row = gid.y;
  const uint tok = tokens[row];
  const ushort bits = tok < vocab ? embd[ulong(tok) * kPHidden + d] : ushort(0);
  const bfloat v = as_type<bfloat>(bits);
  device bfloat *dst = streams + ulong(row) * kPWidth + d;
  dst[0] = v;
  dst[kPHidden] = v;
  dst[2u * kPHidden] = v;
  dst[3u * kPHidden] = v;
}

// Combine branchBf[row] * wPrev[row][s] into streams (layer 0 only).
// Grid: (2048, rows), group: (256, 1).
kernel void prefill_hc_combine(device bfloat *streams [[buffer(0)]], device const bfloat *branchBf [[buffer(1)]],
                               device const float *wPrev [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, row = gid.y;
  const float b = float(branchBf[ulong(row) * kPHidden + d]);
  device bfloat *st = streams + ulong(row) * kPWidth + d;
  device const float *wp = wPrev + ulong(row) * kPStreams;
  st[0] = bfloat(float(st[0]) + b * wp[0]);
  st[kPHidden] = bfloat(float(st[kPHidden]) + b * wp[1]);
  st[2u * kPHidden] = bfloat(float(st[2u * kPHidden]) + b * wp[2]);
  st[3u * kPHidden] = bfloat(float(st[3u * kPHidden]) + b * wp[3]);
}

// Single-pass fused hc_combine + RMS norm writing nBf [rows][8192] directly (Q8_0 interleaved inject weights).
// Grid: (rows), group: (1024).
kernel void prefill_hc_norm_q8(device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                               device const uchar *inject [[buffer(2)]], device bfloat *nBf [[buffer(3)]],
                               device float *wNew [[buffer(4)]], device const bfloat *branchBf [[buffer(5)]],
                               device const float *wPrev [[buffer(6)]], constant PrefillHcArgs &a [[buffer(7)]],
                               uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kPStreams][5][8];
  const uint s = tid >> 8;
  const uint lt = tid & 255u;
  const uint sg = lt >> 5;
  const uint lane = lt & 31u;
  const uint d0 = lt * 4u;
  const uint d1 = d0 + 1024u;
  const uint c0 = s * kPHidden + d0;
  const uint c1 = s * kPHidden + d1;

  device bfloat4 *st4 = (device bfloat4 *)(streams + ulong(row) * kPWidth);
  device const float4 *nm4 = (device const float4 *)norm;

  float4 x0 = float4(st4[c0 >> 2]);
  float4 x1 = float4(st4[c1 >> 2]);
  const float4 nm0 = nm4[c0 >> 2];
  const float4 nm1 = nm4[c1 >> 2];
  if (a.combine) {
    device const bfloat4 *br4 = (device const bfloat4 *)(branchBf + ulong(row) * kPHidden);
    const float wp = wPrev[row * kPStreams + s];
    x0 = x0 + float4(br4[d0 >> 2]) * wp;
    x1 = x1 + float4(br4[d1 >> 2]) * wp;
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
    st4[c0 >> 2] = bfloat4(x0);
    st4[c1 >> 2] = bfloat4(x1);
  }
  const float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  if (a.inject) p0 = simd_sum(p0), p1 = simd_sum(p1), p2 = simd_sum(p2), p3 = simd_sum(p3);
  if (lane == 0u) {
    scratch[s][0][sg] = ss;
    if (a.inject) scratch[s][1][sg] = p0, scratch[s][2][sg] = p1, scratch[s][3][sg] = p2, scratch[s][4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[s][0][0] + scratch[s][0][1] + scratch[s][0][2] + scratch[s][0][3] +
                      scratch[s][0][4] + scratch[s][0][5] + scratch[s][0][6] + scratch[s][0][7];
  const float scale = rsqrt(ssTot / float(kPHidden) + kPEps);
  const bfloat4 nb0 = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  const bfloat4 nb1 = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  device bfloat4 *nb4 = (device bfloat4 *)(nBf + ulong(row) * kPWidth);
  nb4[c0 >> 2] = nb0;
  nb4[c1 >> 2] = nb1;
  if (!a.inject || tid >= 32u) return;
  const uint st = tid >> 3;
  const uint k = tid & 7u;
  float sv = scratch[st][0][k];
  sv += simd_shuffle_xor(sv, 1);
  sv += simd_shuffle_xor(sv, 2);
  sv += simd_shuffle_xor(sv, 4);
  const float scs = rsqrt(sv / float(kPHidden) + kPEps);
  for (uint j = 0; j < 4u; ++j) {
    const float tot = simd_sum(scratch[st][1 + j][k] * scs);
    if (tid == 0u) wNew[row * kPStreams + j] = 2.f * p_sigm(tot / float(kPStreams));
  }
}

// INT8 HC norm (Q8_0 inject): writes ONLY int8 nCodes (half the bytes of nBf) + float nScales.
// Both hc_down_low_i8_8 and hc_up_mix_sg2_i8_8 consume nCodes/nScales directly — nBf is eliminated!
// Grid: (rows), Group: (1024).
kernel void prefill_hc_norm_q8_codes(device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                                     device const uchar *inject [[buffer(2)]], device char *nCodes [[buffer(3)]],
                                     device float *nScales [[buffer(4)]], device float *wNew [[buffer(5)]],
                                     device const bfloat *branchBf [[buffer(6)]],
                                     device const float *wPrev [[buffer(7)]], constant PrefillHcArgs &a [[buffer(8)]],
                                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kPStreams][5][8];
  if (row >= a.rows) return;
  const uint s = tid >> 8;
  const uint lt = tid & 255u;
  const uint sg = lt >> 5;
  const uint lane = lt & 31u;
  const uint d0 = lt * 4u;
  const uint d1 = d0 + 1024u;
  const uint c0 = s * kPHidden + d0;
  const uint c1 = s * kPHidden + d1;

  device bfloat4 *st4 = (device bfloat4 *)(streams + ulong(row) * kPWidth);
  device const float4 *nm4 = (device const float4 *)norm;

  float4 x0 = float4(st4[c0 >> 2]);
  float4 x1 = float4(st4[c1 >> 2]);
  const float4 nm0 = nm4[c0 >> 2];
  const float4 nm1 = nm4[c1 >> 2];
  if (a.combine) {
    device const bfloat4 *br4 = (device const bfloat4 *)(branchBf + ulong(row) * kPHidden);
    const float wp = wPrev[row * kPStreams + s];
    x0 = x0 + float4(br4[d0 >> 2]) * wp;
    x1 = x1 + float4(br4[d1 >> 2]) * wp;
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
    st4[c0 >> 2] = bfloat4(x0);
    st4[c1 >> 2] = bfloat4(x1);
  }
  const float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  if (a.inject) p0 = simd_sum(p0), p1 = simd_sum(p1), p2 = simd_sum(p2), p3 = simd_sum(p3);
  if (lane == 0u) {
    scratch[s][0][sg] = ss;
    if (a.inject) scratch[s][1][sg] = p0, scratch[s][2][sg] = p1, scratch[s][3][sg] = p2, scratch[s][4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[s][0][0] + scratch[s][0][1] + scratch[s][0][2] + scratch[s][0][3] +
                      scratch[s][0][4] + scratch[s][0][5] + scratch[s][0][6] + scratch[s][0][7];
  const float scale = rsqrt(ssTot / float(kPHidden) + kPEps);
  const float4 v0 = float4(bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale)));
  const float4 v1 = float4(bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale)));
  device char4 *nc4 = reinterpret_cast<device char4 *>(nCodes + ulong(row) * kPWidth);
  device float *ns = nScales + ulong(row) * (kPWidth >> 5);
  {
    const float4 ax = fabs(v0);
    float m = max(max(ax.x, ax.y), max(ax.z, ax.w));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    uint fin = (isfinite(ssTot) && all(isfinite(v0))) ? 1u : 0u;
    fin &= simd_shuffle_xor(fin, 1);
    fin &= simd_shuffle_xor(fin, 2);
    fin &= simd_shuffle_xor(fin, 4);
    const bool coded = (fin != 0u) && (m > 0.f);
    nc4[c0 >> 2] = char4(clamp(rint(v0 * (coded ? 127.f / m : 0.f)), -127.f, 127.f));
    if ((lane & 7u) == 0u) ns[c0 >> 5] = fin ? (m / 127.f) : as_type<float>(0x7fc00000u);
  }
  {
    const float4 ax = fabs(v1);
    float m = max(max(ax.x, ax.y), max(ax.z, ax.w));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    uint fin = (isfinite(ssTot) && all(isfinite(v1))) ? 1u : 0u;
    fin &= simd_shuffle_xor(fin, 1);
    fin &= simd_shuffle_xor(fin, 2);
    fin &= simd_shuffle_xor(fin, 4);
    const bool coded = (fin != 0u) && (m > 0.f);
    nc4[c1 >> 2] = char4(clamp(rint(v1 * (coded ? 127.f / m : 0.f)), -127.f, 127.f));
    if ((lane & 7u) == 0u) ns[c1 >> 5] = fin ? (m / 127.f) : as_type<float>(0x7fc00000u);
  }

  if (!a.inject || tid >= 32u) return;
  const uint st = tid >> 3;
  const uint k = tid & 7u;
  float sv = scratch[st][0][k];
  sv += simd_shuffle_xor(sv, 1);
  sv += simd_shuffle_xor(sv, 2);
  sv += simd_shuffle_xor(sv, 4);
  const float scs = rsqrt(sv / float(kPHidden) + kPEps);
  for (uint j = 0; j < 4u; ++j) {
    const float tot = simd_sum(scratch[st][1 + j][k] * scs);
    if (tid == 0u) wNew[row * kPStreams + j] = 2.f * p_sigm(tot / float(kPStreams));
  }
}

// Fused moe_combine + INT8 HC norm (mixerHyper, layers 2..39): eliminates branchBf DRAM round-trip
// (~7.05 GB at 22.6K) and 456 kernel dispatches/barriers!
// Grid: (rows), Group: (1024).
kernel void prefill_moe_combine_hc_norm_q8_codes(device bfloat *streams [[buffer(0)]],
                                                 device const float *norm [[buffer(1)]],
                                                 device const uchar *inject [[buffer(2)]],
                                                 device char *nCodes [[buffer(3)]],
                                                 device float *nScales [[buffer(4)]],
                                                 device float *wNew [[buffer(5)]],
                                                 device const float *wPrev [[buffer(6)]],
                                                 device const bfloat *expOutBf [[buffer(7)]],
                                                 device const float *routeW [[buffer(8)]],
                                                 device const bfloat *sharedOutBf [[buffer(9)]],
                                                 device const float *sharedGate [[buffer(10)]],
                                                 constant uint &rows [[buffer(11)]],
                                                 uint row [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kPStreams][5][8];
  threadgroup bfloat tgBr[kPHidden];
  if (row >= rows) return;
  {
    device const char *eI8 = reinterpret_cast<device const char *>(expOutBf);
    device const float *eSc = reinterpret_cast<device const float *>(eI8 + ulong(2048u) * 8u * kPHidden);
    device const char2 *eSrc = reinterpret_cast<device const char2 *>(eI8 + ulong(row) * 8u * kPHidden);
    device const float *sRow = eSc + ulong(row) * 8u * (kPHidden >> 5);
    const uint scIdx = tid >> 4; // 2 elements per tid -> 16 tids per 32-element Q8_0 group
    device const float *rw = routeW + ulong(row) * 8u;
    float2 brAcc = float2(reinterpret_cast<device const bfloat2 *>(sharedOutBf + ulong(row) * kPHidden)[tid]) *
                   sharedGate[row];
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      const float ws = rw[k] * sRow[k * (kPHidden >> 5) + scIdx];
      brAcc = fma(float2(eSrc[k * (kPHidden >> 1) + tid]), float2(ws), brAcc);
    }
    reinterpret_cast<threadgroup bfloat2 *>(tgBr)[tid] = bfloat2(brAcc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint s = tid >> 8;
  const uint lt = tid & 255u;
  const uint sg = lt >> 5;
  const uint lane = lt & 31u;
  const uint d0 = lt * 4u;
  const uint d1 = d0 + 1024u;
  const uint c0 = s * kPHidden + d0;
  const uint c1 = s * kPHidden + d1;

  device bfloat4 *st4 = (device bfloat4 *)(streams + ulong(row) * kPWidth);
  device const float4 *nm4 = (device const float4 *)norm;
  threadgroup const bfloat4 *br4 = reinterpret_cast<threadgroup const bfloat4 *>(tgBr);
  const float wp = wPrev[row * kPStreams + s];

  const float4 x0 = float4(st4[c0 >> 2]) + float4(br4[d0 >> 2]) * wp;
  const float4 x1 = float4(st4[c1 >> 2]) + float4(br4[d1 >> 2]) * wp;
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
  st4[c0 >> 2] = bfloat4(x0);
  st4[c1 >> 2] = bfloat4(x1);

  const float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  p0 = simd_sum(p0), p1 = simd_sum(p1), p2 = simd_sum(p2), p3 = simd_sum(p3);
  if (lane == 0u) {
    scratch[s][0][sg] = ss;
    scratch[s][1][sg] = p0, scratch[s][2][sg] = p1, scratch[s][3][sg] = p2, scratch[s][4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[s][0][0] + scratch[s][0][1] + scratch[s][0][2] + scratch[s][0][3] +
                      scratch[s][0][4] + scratch[s][0][5] + scratch[s][0][6] + scratch[s][0][7];
  const float scale = rsqrt(ssTot / float(kPHidden) + kPEps);
  const float4 v0 = float4(bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale)));
  const float4 v1 = float4(bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale)));
  device char4 *nc4 = reinterpret_cast<device char4 *>(nCodes + ulong(row) * kPWidth);
  device float *ns = nScales + ulong(row) * (kPWidth >> 5);
  {
    const float4 ax = fabs(v0);
    float m = max(max(ax.x, ax.y), max(ax.z, ax.w));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    uint fin = (isfinite(ssTot) && all(isfinite(v0))) ? 1u : 0u;
    fin &= simd_shuffle_xor(fin, 1);
    fin &= simd_shuffle_xor(fin, 2);
    fin &= simd_shuffle_xor(fin, 4);
    const bool coded = (fin != 0u) && (m > 0.f);
    nc4[c0 >> 2] = char4(clamp(rint(v0 * (coded ? 127.f / m : 0.f)), -127.f, 127.f));
    if ((lane & 7u) == 0u) ns[c0 >> 5] = fin ? (m / 127.f) : as_type<float>(0x7fc00000u);
  }
  {
    const float4 ax = fabs(v1);
    float m = max(max(ax.x, ax.y), max(ax.z, ax.w));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 2));
    m = max(m, simd_shuffle_xor(m, 4));
    uint fin = (isfinite(ssTot) && all(isfinite(v1))) ? 1u : 0u;
    fin &= simd_shuffle_xor(fin, 1);
    fin &= simd_shuffle_xor(fin, 2);
    fin &= simd_shuffle_xor(fin, 4);
    const bool coded = (fin != 0u) && (m > 0.f);
    nc4[c1 >> 2] = char4(clamp(rint(v1 * (coded ? 127.f / m : 0.f)), -127.f, 127.f));
    if ((lane & 7u) == 0u) ns[c1 >> 5] = fin ? (m / 127.f) : as_type<float>(0x7fc00000u);
  }

  if (tid >= 32u) return;
  const uint st = tid >> 3;
  const uint k = tid & 7u;
  float sv = scratch[st][0][k];
  sv += simd_shuffle_xor(sv, 1);
  sv += simd_shuffle_xor(sv, 2);
  sv += simd_shuffle_xor(sv, 4);
  const float scs = rsqrt(sv / float(kPHidden) + kPEps);
  for (uint j = 0; j < 4u; ++j) {
    const float tot = simd_sum(scratch[st][1 + j][k] * scs);
    if (tid == 0u) wNew[row * kPStreams + j] = 2.f * p_sigm(tot / float(kPStreams));
  }
}

// Fallback F32 inject variant (if any layer's down_inject is not Q8_0).
// Grid: (rows), group: (1024).
kernel void prefill_hc_norm_f32(device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                                device const float *inject [[buffer(2)]], device bfloat *nBf [[buffer(3)]],
                                device float *wNew [[buffer(4)]], device const bfloat *branchBf [[buffer(5)]],
                                device const float *wPrev [[buffer(6)]], constant PrefillHcArgs &a [[buffer(7)]],
                                uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kPStreams][5][8];
  const uint s = tid >> 8;
  const uint lt = tid & 255u;
  const uint sg = lt >> 5;
  const uint lane = lt & 31u;
  const uint d0 = lt * 4u;
  const uint d1 = d0 + 1024u;
  const uint c0 = s * kPHidden + d0;
  const uint c1 = s * kPHidden + d1;

  device bfloat4 *st4 = (device bfloat4 *)(streams + ulong(row) * kPWidth);
  device const float4 *nm4 = (device const float4 *)norm;

  float4 x0 = float4(st4[c0 >> 2]);
  float4 x1 = float4(st4[c1 >> 2]);
  const float4 nm0 = nm4[c0 >> 2];
  const float4 nm1 = nm4[c1 >> 2];
  if (a.combine) {
    device const bfloat4 *br4 = (device const bfloat4 *)(branchBf + ulong(row) * kPHidden);
    const float wp = wPrev[row * kPStreams + s];
    x0 = x0 + float4(br4[d0 >> 2]) * wp;
    x1 = x1 + float4(br4[d1 >> 2]) * wp;
    st4[c0 >> 2] = bfloat4(x0);
    st4[c1 >> 2] = bfloat4(x1);
  }
  const float4 xn0 = x0 * nm0;
  const float4 xn1 = x1 * nm1;
  float p[4] = {};
  if (a.inject) {
    device const float4 *inj4 = (device const float4 *)inject;
    for (uint j = 0; j < 4u; ++j)
      p[j] = dot(xn0, inj4[(j * kPWidth + c0) >> 2]) + dot(xn1, inj4[(j * kPWidth + c1) >> 2]);
  }
  const float ss = simd_sum(dot(x0, x0) + dot(x1, x1));
  if (a.inject)
    for (uint j = 0; j < 4u; ++j) p[j] = simd_sum(p[j]);
  if (lane == 0u) {
    scratch[s][0][sg] = ss;
    if (a.inject)
      for (uint j = 0; j < 4u; ++j) scratch[s][1 + j][sg] = p[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[s][0][0] + scratch[s][0][1] + scratch[s][0][2] + scratch[s][0][3] +
                      scratch[s][0][4] + scratch[s][0][5] + scratch[s][0][6] + scratch[s][0][7];
  const float scale = rsqrt(ssTot / float(kPHidden) + kPEps);
  device bfloat4 *nb4 = (device bfloat4 *)(nBf + ulong(row) * kPWidth);
  nb4[c0 >> 2] = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  nb4[c1 >> 2] = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  if (!a.inject || tid >= 32u) return;
  const uint st = tid >> 3;
  const uint k = tid & 7u;
  float sv = scratch[st][0][k];
  sv += simd_shuffle_xor(sv, 1);
  sv += simd_shuffle_xor(sv, 2);
  sv += simd_shuffle_xor(sv, 4);
  const float scs = rsqrt(sv / float(kPHidden) + kPEps);
  for (uint j = 0; j < 4u; ++j) {
    const float tot = simd_sum(scratch[st][1 + j][k] * scs);
    if (tid == 0u) wNew[row * kPStreams + j] = 2.f * p_sigm(tot / float(kPStreams));
  }
}

// Copy xBf [rows][2048] -> F32 captures [rows][5][2048] at slot `slot`.
// Grid: (512, rows), group: (256, 1).
kernel void prefill_capture_rows(device const bfloat *xBf [[buffer(0)]], device float *captures [[buffer(1)]],
                                 constant uint &slot [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, row = gid.y;
  const bfloat4 v = ((device const bfloat4 *)(xBf + ulong(row) * kPHidden))[d4];
  ((device float4 *)(captures + (ulong(row) * 5u + slot) * kPHidden))[d4] = float4(v);
}

// PLE hash for a contiguous chunk of `rows` tokens starting at position `pos0`.
// `allTokens` contains the entire prompt up to pos0 + rows.
// Grid: (16, rows), group: (16, 1).
kernel void prefill_ple_hash(device const uint *allTokens [[buffer(0)]], device uint *idx [[buffer(1)]],
                             constant PrefillPleArgs &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint g = gid.x, row = gid.y;
  const int p = int(a.pos0 + row);
  ulong c[3];
  c[0] = allTokens[p];
  bool cut = false;
  for (uint back = 1u; back <= 2u; ++back) {
    const int bp = p - int(back);
    const uint prev = bp >= 0 ? allTokens[bp] : kPleNoneP;
    cut = cut || prev == kPleNoneP || prev == a.eos;
    c[back] = cut ? a.eos : prev;
  }
  const ulong h2 = (c[0] * a.mult[0]) ^ (c[1] * a.mult[1]);
  const ulong h3 = h2 ^ (c[2] * a.mult[2]);
  idx[row * 16u + g] = uint((g < 8u ? h2 : h3) % a.vocab[g]) + a.offset[g];
}

// Gather IQ4_NL rows of 128 directly into bfloat pleRows [rows][2048].
// Grid: (64, rows), group: (64, 1).
kernel void prefill_ple_gather(device const uchar *table [[buffer(0)]], device const uint *idx [[buffer(1)]],
                               device bfloat *r [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint head = gid.x >> 2, blk = gid.x & 3u, row = gid.y;
  device const uchar *b = table + ulong(idx[row * 16u + head]) * 72u + 18u * blk;
  const float d = float(as_type<half>(ushort(b[0] | (b[1] << 8))));
  const char kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  device bfloat *o = r + ulong(row) * kPHidden + head * 128u + blk * 32u;
  for (uint j = 0; j < 16u; ++j) {
    o[j] = bfloat(d * float(kv[b[2u + j] & 0xFu]));
    o[j + 16u] = bfloat(d * float(kv[b[2u + j] >> 4]));
  }
}

// PLE gate reading bfloat pleK [rows][8192], pleV [rows][2048].
// Grid: (rows), group: (256).
kernel void prefill_ple_gate(device const bfloat *streams [[buffer(0)]], device const bfloat *k [[buffer(1)]],
                             device const bfloat *val [[buffer(2)]], device const float *keyNorm [[buffer(3)]],
                             device const float *queryNorm [[buffer(4)]], device const float *convNorm [[buffer(5)]],
                             device float *cin [[buffer(6)]], device float *gated [[buffer(7)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  device const bfloat *st = streams + ulong(row) * kPWidth;
  device const bfloat *kr = k + ulong(row) * kPWidth;
  device const bfloat *vr = val + ulong(row) * kPHidden;
  float gate[kPStreams];
  for (uint s = 0; s < kPStreams; ++s) {
    float kss = 0.f, xss = 0.f;
    for (uint i = 0; i < 8u; ++i) {
      const uint c = s * kPHidden + tid + 256u * i;
      const float kf = float(kr[c]), xf = float(st[c]);
      kss += kf * kf;
      xss += xf * xf;
    }
    const float ks = rsqrt(p_tg_sum(kss, scratch, tid) / float(kPHidden) + kPEps);
    const float qs = rsqrt(p_tg_sum(xss, scratch, tid) / float(kPHidden) + kPEps);
    float dotv = 0.f;
    for (uint i = 0; i < 8u; ++i) {
      const uint c = s * kPHidden + tid + 256u * i;
      dotv += (float(kr[c]) * ks * keyNorm[c]) * (float(st[c]) * qs * queryNorm[c]);
    }
    const float score = p_tg_sum(dotv, scratch, tid) / sqrt(float(kPHidden));
    gate[s] = p_sigm(sign(score) * sqrt(max(fabs(score), 1e-6f)));
  }
  float vss = 0.f;
  for (uint i = 0; i < 8u; ++i) {
    const float vf = float(vr[tid + 256u * i]);
    vss += vf * vf;
  }
  vss = p_tg_sum(vss, scratch, tid);
  for (uint s = 0; s < kPStreams; ++s) {
    const float cs = rsqrt(gate[s] * gate[s] * vss / float(kPHidden) + kPEps);
    for (uint i = 0; i < 8u; ++i) {
      const uint d = tid + 256u * i, c = s * kPHidden + d;
      const float gv = float(vr[d]) * gate[s];
      gated[ulong(row) * kPWidth + c] = gv;
      cin[ulong(row) * kPWidth + c] = float(bfloat(gv * cs * convNorm[c]));
    }
  }
}

// Dilated causal depthwise conv (4 taps, dilation 3) over the chunk, then update hist with last 9 rows.
// Grid: (8192), group: (256) — sequential over chunk per channel keeps hist update race-free in 1 dispatch!
kernel void prefill_ple_conv(device bfloat *streams [[buffer(0)]], device const float *cin [[buffer(1)]],
                             device const float *gated [[buffer(2)]], device const float *taps [[buffer(3)]],
                             device float *hist [[buffer(4)]], constant uint &rows [[buffer(5)]],
                             uint c [[thread_position_in_grid]]) {
  float h[9];
  for (uint j = 0; j < 9u; ++j) h[j] = hist[j * kPWidth + c];
  const float w0 = taps[c * 4u + 0u], w1 = taps[c * 4u + 1u], w2 = taps[c * 4u + 2u], w3 = taps[c * 4u + 3u];
  for (uint r = 0; r < rows; ++r) {
    const int i0 = int(r) - 9, i1 = int(r) - 6, i2 = int(r) - 3;
    const float v0 = i0 >= 0 ? cin[ulong(i0) * kPWidth + c] : h[uint(9 + i0)];
    const float v1 = i1 >= 0 ? cin[ulong(i1) * kPWidth + c] : h[uint(9 + i1)];
    const float v2 = i2 >= 0 ? cin[ulong(i2) * kPWidth + c] : h[uint(9 + i2)];
    const float v3 = cin[ulong(r) * kPWidth + c];
    const float sum = ((v0 * w0) + (v1 * w1)) + ((v2 * w2) + (v3 * w3));
    const ulong off = ulong(r) * kPWidth + c;
    streams[off] = bfloat(float(streams[off]) + gated[off] + p_silu(sum));
  }
  for (uint j = 0; j < 9u; ++j) {
    const int src = int(j) + int(rows) - 9;
    hist[j * kPWidth + c] = src >= 0 ? cin[ulong(src) * kPWidth + c] : h[uint(9 + src)];
  }
}

// Copy final prompt row into Engine::s.{streams, branch, w1} so Engine::head(enc, 1) predicts the first token.
// Grid: (2048), group: (256).
kernel void prefill_copy_last_row(device const bfloat *pStreams [[buffer(0)]], device const bfloat *pBranchBf [[buffer(1)]],
                                  device const float *pW1 [[buffer(2)]], device float *eStreams [[buffer(3)]],
                                  device float *eBranch [[buffer(4)]], device float *eW1 [[buffer(5)]],
                                  constant uint &lastRow [[buffer(6)]], uint d [[thread_position_in_grid]]) {
  device const bfloat *srcS = pStreams + ulong(lastRow) * kPWidth + d;
  eStreams[d] = float(srcS[0]);
  eStreams[kPHidden + d] = float(srcS[kPHidden]);
  eStreams[2u * kPHidden + d] = float(srcS[2u * kPHidden]);
  eStreams[3u * kPHidden + d] = float(srcS[3u * kPHidden]);
  eBranch[d] = float(pBranchBf[ulong(lastRow) * kPHidden + d]);
  if (d < 4u) eW1[d] = pW1[ulong(lastRow) * 4u + d];
}
