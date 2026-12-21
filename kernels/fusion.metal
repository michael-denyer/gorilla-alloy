// Optimized non-matmul kernels (hc_norm, gdn_conv_prep, gdn_delta, attn_decode, ple_hash, argmax_rows).
#include <metal_stdlib>
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kFStreams = 4;
constant constexpr uint kFHidden = 2048;
constant constexpr uint kFWidth = kFStreams * kFHidden;
constant constexpr float kFEps = 1e-6f;
constant constexpr float kFLog2e = 1.44269504089f;

inline float f_bf16r(float x) { return float(bfloat(x)); }
inline float f_sigm(float x) { return 1.f / (1.f + fast::exp2(-kFLog2e * x)); }
inline float f_silu(float x) { return x / (1.f + fast::exp2(-kFLog2e * x)); }

// Single-pass hc_norm: 1024 threads = 4 streams x 256 threads (2 float4s each).
// Issues all loads before the combine store, uses one barrier, and finishes wNew
// in a single warp (tid < 32) via xor+simd_sum.
kernel void hc_norm_f32_1bwl(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                             device const float *inject [[buffer(2)]], device float *n [[buffer(3)]],
                             device float *wNew [[buffer(4)]], device const float *branch [[buffer(5)]],
                             device const float *wPrev [[buffer(6)]], device bfloat *nBf [[buffer(7)]],
                             constant HcNormArgs &a [[buffer(8)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kFStreams][5][8];
  const uint s = tid >> 8;
  const uint lt = tid & 255;
  const uint sg = lt >> 5;
  const uint lane = lt & 31;
  const uint d0 = lt * 4;
  const uint d1 = d0 + 1024;
  const uint c0 = s * kFHidden + d0;
  const uint c1 = s * kFHidden + d1;

  device float4 *st4 = (device float4 *)(streams + ulong(row) * kFWidth);
  device const float4 *nm4 = (device const float4 *)norm;
  device float4 *n4 = (device float4 *)(n + ulong(row) * kFWidth);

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
    scratch[s][0][sg] = ss;
    if (a.inject) scratch[s][1][sg] = p0, scratch[s][2][sg] = p1, scratch[s][3][sg] = p2, scratch[s][4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ssTot = scratch[s][0][0] + scratch[s][0][1] + scratch[s][0][2] + scratch[s][0][3] +
                scratch[s][0][4] + scratch[s][0][5] + scratch[s][0][6] + scratch[s][0][7];
  const float scale = rsqrt(ssTot / float(kFHidden) + kFEps);
  const bfloat4 nb0 = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  const bfloat4 nb1 = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  n4[c0 >> 2] = float4(nb0);
  n4[c1 >> 2] = float4(nb1);
  device bfloat4 *nb4 = (device bfloat4 *)(nBf + ulong(row) * kFWidth);
  nb4[c0 >> 2] = nb0;
  nb4[c1 >> 2] = nb1;
  if (!a.inject || tid >= 32) return;
  const uint st = tid >> 3;
  const uint k = tid & 7;
  float sv = scratch[st][0][k];
  sv += simd_shuffle_xor(sv, 1);
  sv += simd_shuffle_xor(sv, 2);
  sv += simd_shuffle_xor(sv, 4);
  const float scs = rsqrt(sv / float(kFHidden) + kFEps);
  for (uint j = 0; j < 4; ++j) {
    const float tot = simd_sum(scratch[st][1 + j][k] * scs);
    if (tid == 0) wNew[row * kFStreams + j] = 2.f * f_sigm(tot / float(kFStreams));
  }
}

// Bit-exact single-pass hc_norm reading lossless interleaved Q8_0 inject weights:
// inject layout: uint4 qs[2048] (4 char4s per 4-element group, 32768 B) | half4 scales[256] (2048 B).
// 3.76x smaller inject bandwidth (34.8 KB vs 128 KB) and 4x fewer inject load instructions.
kernel void hc_norm_q8_1bwl(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                            device const uchar *inject [[buffer(2)]], device float *n [[buffer(3)]],
                            device float *wNew [[buffer(4)]], device const float *branch [[buffer(5)]],
                            device const float *wPrev [[buffer(6)]], device bfloat *nBf [[buffer(7)]],
                            constant HcNormArgs &a [[buffer(8)]],
                            uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kFStreams][5][8];
  const uint s = tid >> 8;
  const uint lt = tid & 255;
  const uint sg = lt >> 5;
  const uint lane = lt & 31;
  const uint d0 = lt * 4;
  const uint d1 = d0 + 1024;
  const uint c0 = s * kFHidden + d0;
  const uint c1 = s * kFHidden + d1;

  device float4 *st4 = (device float4 *)(streams + ulong(row) * kFWidth);
  device const float4 *nm4 = (device const float4 *)norm;
  device float4 *n4 = (device float4 *)(n + ulong(row) * kFWidth);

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
    scratch[s][0][sg] = ss;
    if (a.inject) scratch[s][1][sg] = p0, scratch[s][2][sg] = p1, scratch[s][3][sg] = p2, scratch[s][4][sg] = p3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ssTot = scratch[s][0][0] + scratch[s][0][1] + scratch[s][0][2] + scratch[s][0][3] +
                      scratch[s][0][4] + scratch[s][0][5] + scratch[s][0][6] + scratch[s][0][7];
  const float scale = rsqrt(ssTot / float(kFHidden) + kFEps);
  const bfloat4 nb0 = bfloat4(bfloat(xn0.x * scale), bfloat(xn0.y * scale), bfloat(xn0.z * scale), bfloat(xn0.w * scale));
  const bfloat4 nb1 = bfloat4(bfloat(xn1.x * scale), bfloat(xn1.y * scale), bfloat(xn1.z * scale), bfloat(xn1.w * scale));
  n4[c0 >> 2] = float4(nb0);
  n4[c1 >> 2] = float4(nb1);
  device bfloat4 *nb4 = (device bfloat4 *)(nBf + ulong(row) * kFWidth);
  nb4[c0 >> 2] = nb0;
  nb4[c1 >> 2] = nb1;
  if (!a.inject || tid >= 32) return;
  const uint st = tid >> 3;
  const uint k = tid & 7;
  float sv = scratch[st][0][k];
  sv += simd_shuffle_xor(sv, 1);
  sv += simd_shuffle_xor(sv, 2);
  sv += simd_shuffle_xor(sv, 4);
  const float scs = rsqrt(sv / float(kFHidden) + kFEps);
  for (uint j = 0; j < 4; ++j) {
    const float tot = simd_sum(scratch[st][1 + j][k] * scs);
    if (tid == 0) wNew[row * kFStreams + j] = 2.f * f_sigm(tot / float(kFStreams));
  }
}

// Compact-tape layout inside st.tape[0/1] (size 16 * 14400 floats, zero extra allocation):
//   [0 .. 16*8192 - 1]:  raw qkv for conv, row r at r * 8192
//   [16*8192 .. ]:       compact delta rows, stride 6208: k[2048] | v[4096] | decay[32] | beta[32]
constant constexpr uint kGdnMetaBase = 16 * 8192;
constant constexpr uint kGdnMetaK = 0;
constant constexpr uint kGdnMetaV = 2048;
constant constexpr uint kGdnMetaDecay = 2048 + 4096;
constant constexpr uint kGdnMetaBeta = 2048 + 4096 + 32;
constant constexpr uint kGdnMetaStride = 2048 + 4096 + 64;

// Fused gdn_conv + gdn_prepare writing the compact tape layout.
// Grid: (17, 1), Group: (128, 1) — tg 0..15 key heads (4 simdgroups: q, k, v[h], v[h+16]),
// tg 16 sg 0 gates. Eliminates s.u traffic and 30 dispatches.
kernel void gdn_conv_prep_c(device float *convState [[buffer(0)]], device const float *prevTape [[buffer(1)]],
                            device const float *P [[buffer(2)]], device const float *w [[buffer(3)]],
                            device const float *BA [[buffer(4)]], device const float *ssmA [[buffer(5)]],
                            device const float *dtBias [[buffer(6)]], device float *qOut [[buffer(7)]],
                            device float *tape [[buffer(8)]], constant StepTree &step [[buffer(9)]],
                            uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  if (tg == 16) {
    if (sg != 0) return;
    const uint t = lane;
    const float sa = ssmA[t], db = dtBias[t];
    for (uint r = 0; r < step.rows; ++r) {
      device float *tm = tape + kGdnMetaBase + ulong(r) * kGdnMetaStride;
      const float b = BA[r * 64 + t], al = BA[r * 64 + 32 + t];
      tm[kGdnMetaBeta + t] = f_bf16r(f_sigm(b));
      const float xa = f_bf16r(al + db);
      const float sp = f_bf16r(max(xa, 0.f) + fast::log2(1.f + fast::exp2(-kFLog2e * fabs(xa))) * 0.69314718056f);
      tm[kGdnMetaDecay + t] = fast::exp(sa * sp);
    }
    return;
  }
  const uint h = tg;
  const uint sec = sg;
  const uint baseC = sec == 0 ? h * 128 : (sec == 1 ? 2048 + h * 128 : (sec == 2 ? 4096 + h * 128 : 4096 + (h + 16) * 128));
  const uint c = baseC + lane * 4;
  const uint c4 = c >> 2;

  device float4 *cs4 = (device float4 *)convState;
  float4 h0 = cs4[c4], h1 = cs4[2048 + c4], h2 = cs4[4096 + c4];
  for (uint f = 0; f < step.fold; ++f) {
    h0 = h1;
    h1 = h2;
    h2 = ((device const float4 *)(prevTape + ulong(step.folded[f]) * 8192))[c4];
  }
  cs4[c4] = h0;
  cs4[2048 + c4] = h1;
  cs4[4096 + c4] = h2;

  const float4 wt0 = ((device const float4 *)(w + (c + 0) * 4))[0];
  const float4 wt1 = ((device const float4 *)(w + (c + 1) * 4))[0];
  const float4 wt2 = ((device const float4 *)(w + (c + 2) * 4))[0];
  const float4 wt3 = ((device const float4 *)(w + (c + 3) * 4))[0];
  const float4 w0 = float4(wt0.x, wt1.x, wt2.x, wt3.x);
  const float4 w1 = float4(wt0.y, wt1.y, wt2.y, wt3.y);
  const float4 w2 = float4(wt0.z, wt1.z, wt2.z, wt3.z);
  const float4 w3 = float4(wt0.w, wt1.w, wt2.w, wt3.w);

  float4 x0 = h0, x1 = h1, x2 = h2;
  int at = -1;
  for (uint r = 0; r < step.rows; ++r) {
    const float4 cur = ((device const float4 *)(P + ulong(r) * 12288))[c4];
    ((device float4 *)(tape + ulong(r) * 8192))[c4] = cur;
    const uint depth = step.depth[r];
    if ((depth ? int(step.path[r][depth - 1]) : -1) != at) {
      const int b1 = tree_back(step, r, 1), b2 = tree_back(step, r, 2), b3 = tree_back(step, r, 3);
      x2 = b1 >= 0 ? ((device const float4 *)(P + ulong(b1) * 12288))[c4] : (b1 == -1 ? h2 : (b1 == -2 ? h1 : h0));
      x1 = b2 >= 0 ? ((device const float4 *)(P + ulong(b2) * 12288))[c4] : (b2 == -1 ? h2 : (b2 == -2 ? h1 : h0));
      x0 = b3 >= 0 ? ((device const float4 *)(P + ulong(b3) * 12288))[c4] : (b3 == -1 ? h2 : (b3 == -2 ? h1 : h0));
    }
    const float4 acc = ((x0 * w0 + x1 * w1) + x2 * w2) + cur * w3;
    const float4 uv = float4(f_bf16r(f_silu(f_bf16r(acc.x))), f_bf16r(f_silu(f_bf16r(acc.y))),
                             f_bf16r(f_silu(f_bf16r(acc.z))), f_bf16r(f_silu(f_bf16r(acc.w))));
    x0 = x1;
    x1 = x2;
    x2 = cur;
    at = int(r);

    device float *tm = tape + kGdnMetaBase + ulong(r) * kGdnMetaStride;
    if (sec < 2) {
      const float ss = simd_sum(dot(uv, uv));
      const float inv = rsqrt(ss / 128.f + kFEps);
      const float sc = sec == 0 ? 0.0078125f : 0.08838834765f;
      const float4 out = float4(f_bf16r(f_bf16r(uv.x * inv) * sc), f_bf16r(f_bf16r(uv.y * inv) * sc),
                                f_bf16r(f_bf16r(uv.z * inv) * sc), f_bf16r(f_bf16r(uv.w * inv) * sc));
      if (sec == 0)
        ((device float4 *)(qOut + ulong(r) * 2048 + h * 128))[lane] = out;
      else
        ((device float4 *)(tm + kGdnMetaK + h * 128))[lane] = out;
    } else {
      const uint vt = sec == 2 ? h : (h + 16);
      ((device float4 *)(tm + kGdnMetaV + vt * 128))[lane] = uv;
    }
  }
}

// Compact-tape GDN delta rule: 4 lanes per row (8 rows per simdgroup, 32 dims/lane = 8 float4s),
// using hardware quad_sum for 8 rows in parallel and 2.32x smaller tape stride. Grid: 512 simdgroups.
kernel void gdn_delta_4l_c(device float *S [[buffer(0)]], device const float *prevTape [[buffer(1)]],
                           device const float *tape [[buffer(2)]], device const float *q [[buffer(3)]],
                           device float *o [[buffer(4)]], constant StepTree &step [[buffer(5)]],
                           uint sg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = sg / 16;
  const uint sub = lane >> 2;
  const uint sl = lane & 3;
  const uint i = (sg % 16) * 8 + sub;
  const uint h = t & 15;
  device const float *pm = prevTape + kGdnMetaBase;
  device const float *cm = tape + kGdnMetaBase;
  device float4 *row4 = (device float4 *)(S + (ulong(t) * 128 + i) * 128);
  float4 s[8];
  for (uint j = 0; j < 8; ++j) s[j] = row4[j * 4 + sl];
  for (uint f = 0; f < step.fold; ++f) {
    device const float *tr = pm + ulong(step.folded[f]) * kGdnMetaStride;
    const float d = tr[kGdnMetaDecay + t], beta = tr[kGdnMetaBeta + t];
    const float v = tr[kGdnMetaV + t * 128 + i];
    device const float4 *kp = (device const float4 *)(tr + kGdnMetaK + h * 128);
    float acc = 0.f;
    for (uint j = 0; j < 8; ++j) acc += dot(s[j], kp[j * 4 + sl]);
    const float dl = fma(-d, quad_sum(acc), v) * beta;
    for (uint j = 0; j < 8; ++j) s[j] = fma(s[j], d, kp[j * 4 + sl] * dl);
  }
  if (step.fold)
    for (uint j = 0; j < 8; ++j) row4[j * 4 + sl] = s[j];
  int at = -1;
  for (uint r = 0; r < step.rows; ++r) {
    const uint depth = step.depth[r];
    if ((depth ? int(step.path[r][depth - 1]) : -1) != at) {
      for (uint j = 0; j < 8; ++j) s[j] = row4[j * 4 + sl];
      for (uint pd = 0; pd < depth; ++pd) {
        device const float *tr = cm + ulong(step.path[r][pd]) * kGdnMetaStride;
        const float d = tr[kGdnMetaDecay + t], beta = tr[kGdnMetaBeta + t];
        const float v = tr[kGdnMetaV + t * 128 + i];
        device const float4 *kp = (device const float4 *)(tr + kGdnMetaK + h * 128);
        float acc = 0.f;
        for (uint j = 0; j < 8; ++j) acc += dot(s[j], kp[j * 4 + sl]);
        const float dl = fma(-d, quad_sum(acc), v) * beta;
        for (uint j = 0; j < 8; ++j) s[j] = fma(s[j], d, kp[j * 4 + sl] * dl);
      }
    }
    device const float *tr = cm + ulong(r) * kGdnMetaStride;
    const float d = tr[kGdnMetaDecay + t], beta = tr[kGdnMetaBeta + t];
    const float v = tr[kGdnMetaV + t * 128 + i];
    device const float4 *kp = (device const float4 *)(tr + kGdnMetaK + h * 128);
    float acc = 0.f;
    for (uint j = 0; j < 8; ++j) acc += dot(s[j], kp[j * 4 + sl]);
    const float dl = fma(-d, quad_sum(acc), v) * beta;
    for (uint j = 0; j < 8; ++j) s[j] = fma(s[j], d, kp[j * 4 + sl] * dl);
    at = int(r);
    device const float4 *qp = (device const float4 *)(q + ulong(r) * 2048 + h * 128);
    float oa = 0.f;
    for (uint j = 0; j < 8; ++j) oa += dot(s[j], qp[j * 4 + sl]);
    const float out = quad_sum(oa);
    if (sl == 0) o[ulong(r) * 4096 + t * 128 + i] = f_bf16r(out);
  }
}

// Vectorized char4 attn_decode: 64 char4 loads for Q.K and 2 contiguous char4 loads per token for P.V.
kernel void attn_decode_c4(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                           device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                           device const float *vScales [[buffer(4)]], device float *part [[buffer(5)]],
                           constant StepTree &step [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, qh = tg.y, kh = qh / 8, first = tg.z * kAttnSplit;
  const uint last = step.position + step.depth[r];
  if (first > last) return;
  const uint end = min(last, first + kAttnSplit - 1);
  const auto slotOf = [&](uint p) -> ulong {
    return p < step.position ? p : step.position + step.path[r][p - step.position];
  };
  threadgroup float4 qs4[64];
  device const float4 *qr4 = (device const float4 *)(qIn + ulong(r) * 4096 + qh * 256);
  qs4[lane] = qr4[lane];
  qs4[lane + 32] = qr4[lane + 32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY, l = 0.f;
  float4 O0 = float4(0.f), O1 = float4(0.f);
  for (uint base = first; base <= end; base += 32) {
    const uint tok = base + lane;
    const bool ok = tok <= end;
    float sc = -INFINITY;
    float vs = 0.f;
    if (ok) {
      const ulong slot = slotOf(tok);
      device const char4 *kc4 = (device const char4 *)(kCodes + (slot * 2 + kh) * 256);
      float dd = 0.f;
      for (uint d = 0; d < 64; ++d) {
        const char4 kv = kc4[d];
        dd += dot(qs4[d], float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w)));
      }
      sc = dd * kScales[slot * 2 + kh] * 0.0625f;
      vs = vScales[slot * 2 + kh];
    }
    const float mNew = max(m, simd_max(sc));
    const float p = ok ? fast::exp(sc - mNew) : 0.f;
    const float rs = (mNew == -INFINITY || mNew == m) ? 1.f : fast::exp(m - mNew);
    l = l * rs + simd_sum(p);
    O0 *= rs;
    O1 *= rs;
    const float P = f_bf16r(p * vs);
    const uint n = min(32u, end + 1 - base);
    for (uint t = 0; t < n; ++t) {
      const float pt = simd_shuffle(P, t);
      device const char4 *vc4 = (device const char4 *)(vCodes + (slotOf(base + t) * 2 + kh) * 256);
      const char4 v0 = vc4[lane * 2];
      const char4 v1 = vc4[lane * 2 + 1];
      O0 += pt * float4(float(v0.x), float(v0.y), float(v0.z), float(v0.w));
      O1 += pt * float4(float(v1.x), float(v1.y), float(v1.z), float(v1.w));
    }
    m = mNew;
  }
  device float *out = part + ((ulong(r) * 16 + qh) * kAttnSplits + tg.z) * kAttnPart;
  if (lane == 0) out[0] = m, out[1] = l;
  device float *op = out + 2 + lane * 8;
  op[0] = O0.x; op[1] = O0.y; op[2] = O0.z; op[3] = O0.w;
  op[4] = O1.x; op[5] = O1.y; op[6] = O1.z; op[7] = O1.w;
}

// Coalesced GQA-8 attention decode: 1 threadgroup = (row r, KV head kh, split s),
// 256 threads = 8 simdgroups (the 8 query heads sharing kh).
// All 8 simdgroups cooperatively load 8 tokens of K and V (100% coalesced char4)
// into 4.1 KB TG memory once and reuse across all 8 query heads (8x less KV traffic).
// When Direct==true (splits==1), fuses sigmoid(gate) and writes gOut + gOutBf16 directly.
template <bool Direct>
inline void attn_decode_gqa8_impl(device const float *qIn, device const char *kCodes, device const float *kScales,
                                  device const char *vCodes, device const float *vScales, device float *part,
                                  device const float *Q, device float *gOut, device bfloat *gOutBf,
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
      const ulong kvOff = (slot * 2 + kh) * 64;
      device const char4 *kc4 = (device const char4 *)kCodes + kvOff;
      device const char4 *vc4 = (device const char4 *)vCodes + kvOff;
      kTile[sg * 64 + lane * 2] = kc4[lane * 2];
      kTile[sg * 64 + lane * 2 + 1] = kc4[lane * 2 + 1];
      vTile[sg * 64 + lane * 2] = vc4[lane * 2];
      vTile[sg * 64 + lane * 2 + 1] = vc4[lane * 2 + 1];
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
    device float4 *out4 = (device float4 *)(gOut + ulong(r) * 4096 + qh * 256);
    device bfloat4 *outBf4 = (device bfloat4 *)(gOutBf + ulong(r) * 4096 + qh * 256);
    out4[lane * 2] = float4(b0);
    out4[lane * 2 + 1] = float4(b1);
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
  attn_decode_gqa8_impl<false>(qIn, kCodes, kScales, vCodes, vScales, part, nullptr, nullptr, nullptr, step,
                               kTile, vTile, kSc, vSc, tg, sg, lane);
}

kernel void attn_decode_gqa8_direct(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                                    device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                                    device const float *vScales [[buffer(4)]], device const float *Q [[buffer(5)]],
                                    device float *gOut [[buffer(6)]], device bfloat *gOutBf [[buffer(7)]],
                                    constant StepTree &step [[buffer(8)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup char4 kTile[8 * 64];
  threadgroup char4 vTile[8 * 64];
  threadgroup float kSc[8];
  threadgroup float vSc[8];
  attn_decode_gqa8_impl<true>(qIn, kCodes, kScales, vCodes, vScales, nullptr, Q, gOut, gOutBf, step,
                              kTile, vTile, kSc, vSc, tg, sg, lane);
}

// Vectorized float4 attn_combine writing both gOut (F32) and gOutBf (BF16). Grid: (rows, 16), Group: 32.
kernel void attn_combine_f4(device const float *part [[buffer(0)]], device const float *Q [[buffer(1)]],
                            device float *gOut [[buffer(2)]], device bfloat *gOutBf [[buffer(3)]],
                            constant StepTree &step [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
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
  device float4 *out4 = (device float4 *)(gOut + ulong(r) * 4096 + qh * 256);
  device bfloat4 *outBf4 = (device bfloat4 *)(gOutBf + ulong(r) * 4096 + qh * 256);
  out4[lane * 2] = float4(b0);
  out4[lane * 2 + 1] = float4(b1);
  outBf4[lane * 2] = b0;
  outBf4[lane * 2 + 1] = b1;
}

// Parallel ple_hash: 16 threads per row (one 64-bit modulo per thread instead of 16 serial).
// Same bits as ple_hash. Grid: (16, rows), threads (16, 1).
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
