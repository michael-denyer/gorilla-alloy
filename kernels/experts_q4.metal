// Lossless routed expert kernels:
//   - fused_gu_seq_16l_<TG>_<TU>: sequential 16-lane gate+up+swiglu in one dispatch
//       IQ3_S/IQ3_XXS: Q4 (134 B/256, ~250 GB/s)
//       IQ2_S/IQ2_XS:  IQ2_B216S (98 B/256, -29% bytes, scale in p2 top bits, 1.87 KB TG LUT)
//   - down_q4_16l_<T>:            16-lane-per-row ffn_down (single db lookup; B216S for IQ2)
//   - moe_route_fast_sw8:         moe_route_fast with slot-8 SwiGLU folded in (-40 dispatches)
//   - swiglu_slot8:               swiglu only for shared-expert slot 8 (fallback)
//   - moe_combine_f4:             float4 vectorized moe_combine (same bits)
//
// Operates on moe_group_fast's packed <=2-slot work items at groups[530..657]
// (count at groups[400]). Every slot computes in a fixed lane order independent
// of other slots sharing its expert, so speculative output equals greedy.
#include <metal_stdlib>
#include "quant.h"
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kQ4GroupNItems = 400;
constant constexpr uint kQ4GroupItems = 530;
constant constexpr float kQ4Log2e = 1.44269504089f;

inline float q4_bf16r(float x) { return float(bfloat(x)); }
inline float q4_silu(float x) { return x / (1.f + fast::exp2(-kQ4Log2e * x)); }

inline float q4_simd_sum16(float v) {
  v += simd_shuffle_xor(v, 8);
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

inline float q4_dot8(float4 wa, float4 wb, float4 xa, float4 xb) {
#pragma clang fp reassociate(off)
  return fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w,
         fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, wb.w * xb.w)))))));
}

inline float q4_nib(uint TYPE, uint q) {
  float v;
  if (TYPE == GGML_IQ3_S) {
    v = float(((q & 7u) << 1) | 1u);
  } else if (TYPE == GGML_IQ3_XXS) {
    const uint k = q & 7u;
    v = float(4u + 8u * k + ((k == 7u) ? 2u : 0u));
  } else { // canonical IQ2 (covers IQ2_S & IQ2_XS)
    const uint m = q & 3u;
    v = float(8u + 17u * m + (m >> 1));
  }
  return as_type<float>(as_type<uint>(v) ^ ((q & 8u) << 28));
}

inline float q4_db(uint TYPE, device const uint *se, device const half *de,
                   uint row, uint kb, uint blkPerRow, uint ib, uint l) {
  const ulong bi = ulong(row) * blkPerRow + kb;
  const float d = float(de[bi]);
  if (TYPE == GGML_IQ3_S) return d * float(1 + 2 * ((se[bi] >> (ib * 4)) & 0xF));
  if (TYPE == GGML_IQ3_XXS) return d * (0.5f + float((se[bi] >> (ib * 4)) & 0xF)) * 0.5f;
  const uint w = se[bi * 2 + (ib >> 2)];
  const uint sb = (w >> ((ib & 3) * 8)) & 0xFFu;
  return d * (0.5f + float((l < 2) ? (sb & 0xF) : (sb >> 4))) * 0.25f;
}

inline void load_b216_luts(uint tid, threadgroup half4 *lut3, threadgroup half2 *lut2) {
  const float vals[6] = {-43.f, -25.f, -8.f, 8.f, 25.f, 43.f};
  for (uint b = tid; b < 216; b += 128)
    lut3[b] = half4(half(vals[b % 6u]), half(vals[(b / 6u) % 6u]), half(vals[b / 36u]), 0.h);
  if (tid < 36) lut2[tid] = half2(half(vals[tid % 6u]), half(vals[tid / 6u]));
}

inline void load_sx2(uint tid, threadgroup uint2 *sx2) {
  if (tid < 16)
    sx2[tid] = uint2(((tid & 1u) << 15) | ((tid & 2u) << 30),
                     ((tid & 4u) << 13) | ((tid & 8u) << 28));
}

inline void load_grid_xxs(uint tid, threadgroup half4 *gX) {
  for (uint i = tid; i < 256; i += 128) {
    const uint v = kIQ3XXSGrid[i];
    gX[i] = half4(half(uchar(v)), half(uchar(v >> 8)), half(uchar(v >> 16)), half(uchar(v >> 24)));
  }
}

inline float dot4_sx2(half4 gh, float4 x, uint2 mask) {
#pragma clang fp reassociate(off)
  const float4 w = float4(as_type<half4>(as_type<uint2>(gh) ^ mask));
  return fma(w.x, x.x, fma(w.y, x.y, fma(w.z, x.z, w.w * x.w)));
}

// Adjacent-pair 16-lane lossless IQ3_XXS_98 (98 B/256, -26.9% vs Q4, zero sc buffer):
// Lane li (0..15) reads 1 uint of qs (4 grid bytes = 16 weights) and shares 1 aux uint
// across both 8-weight sub-blocks (1 scale, 14 sign bits + 2 parity bits).
// Uses NR=4 single kb pass + combined fma(db, (p0a+p0b)+(p0c+p0d), a0). New summation order.
template <bool TWO_SLOTS, bool INTERLEAVE_ROWS = false>
inline void acc_xxs98_16l(device const uchar *pe, device const half *de,
                          threadgroup const half4 *gX, threadgroup const uint2 *sx2,
                          device const float *x0p, device const float *x1p,
                          uint expert, uint row0, uint N, uint blkPerRow,
                          uint li, thread float acc0[4], thread float acc1[4]) {
#pragma clang fp reassociate(off)
  const uint bStride = blkPerRow * 96, ib = li >> 1, lshift = (li & 1u) * 14u;
  device const uchar *be = pe + ulong(expert) * N * bStride;
  device const half *dpe = de + ulong(expert) * N * blkPerRow;
  float a0[4] = {}, a1[TWO_SLOTS ? 4 : 1] = {};
  for (uint kb = 0; kb < blkPerRow; ++kb) {
    device const float4 *x0 = (device const float4 *)(x0p + kb * 256);
    const float4 x0a = x0[0], x0b = x0[1], x0c = x0[2], x0d = x0[3];
    float4 x1a = 0, x1b = 0, x1c = 0, x1d = 0;
    if constexpr (TWO_SLOTS) {
      device const float4 *x1 = (device const float4 *)(x1p + kb * 256);
      x1a = x1[0]; x1b = x1[1]; x1c = x1[2]; x1d = x1[3];
    }
    for (uint r = 0; r < 4; ++r) {
      const uint row = min(row0 + (INTERLEAVE_ROWS ? r * 2 : r), N - 1);
      const float d = float(dpe[ulong(row) * blkPerRow + kb]);
      device const uchar *pb = be + ulong(row) * bStride + kb * 96;
      const uint q = ((device const uint *)pb)[li];
      const uint aux = ((device const uint *)(pb + 64))[ib];
      const uint a14 = aux >> lshift;
      uint s0 = a14 & 127u; s0 |= uint(popcount(s0) & 1) << 7;
      uint s1 = (a14 >> 7) & 127u; s1 |= uint(popcount(s1) & 1) << 7;
      const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
      const half4 g0 = gX[q & 255u], g1 = gX[(q >> 8) & 255u];
      const half4 g2 = gX[(q >> 16) & 255u], g3 = gX[q >> 24];
      const uint2 m0 = sx2[s0 & 15u], m1 = sx2[s0 >> 4], m2 = sx2[s1 & 15u], m3 = sx2[s1 >> 4];
      const float p0a = dot4_sx2(g0, x0a, m0), p0b = dot4_sx2(g1, x0b, m1);
      const float p0c = dot4_sx2(g2, x0c, m2), p0d = dot4_sx2(g3, x0d, m3);
      a0[r] = fma(db, p0c + p0d, fma(db, p0a + p0b, a0[r]));
      if constexpr (TWO_SLOTS) {
        const float p1a = dot4_sx2(g0, x1a, m0), p1b = dot4_sx2(g1, x1b, m1);
        const float p1c = dot4_sx2(g2, x1c, m2), p1d = dot4_sx2(g3, x1d, m3);
        a1[r] = fma(db, p1c + p1d, fma(db, p1a + p1b, a1[r]));
      }
    }
  }
  for (uint r = 0; r < 4; ++r) {
    acc0[r] = a0[r];
    if constexpr (TWO_SLOTS) acc1[r] = a1[r];
  }
}

// Adjacent-pair 16-lane lossless IQ2_B216S (98 B/256, zero repack change, zero extra RAM):
// Each lane li (0..15) reads adjacent sub-blocks (2*li, 2*li+1) = 16 contiguous weights.
// Because both sub-blocks share the exact same 4-bit scale nibble in p[64 + 2*li .. +1],
// simd_shuffle_xor is completely eliminated and X loads are 64-byte contiguous (matching Q4).
// Uses NR=4 single kb pass for both 1-slot and 2-slot items. New summation order.
template <bool TWO_SLOTS, bool INTERLEAVE_ROWS = false>
inline void acc_b216s_16l(device const uchar *B, device const half *D,
                          threadgroup const half4 *lut3, threadgroup const half2 *lut2,
                          device const float *x0p, device const float *x1p,
                          uint expert, uint row0, uint N, uint blkPerRow,
                          uint li, thread float acc0[4], thread float acc1[4]) {
#pragma clang fp reassociate(off)
  const uint bStride = blkPerRow * 96;
  device const uchar *be = B + ulong(expert) * N * bStride;
  device const half *de = D + ulong(expert) * N * blkPerRow;
  float a0[4] = {}, a1[TWO_SLOTS ? 4 : 1] = {};
  for (uint kb = 0; kb < blkPerRow; ++kb) {
    device const float4 *x0 = (device const float4 *)(x0p + kb * 256);
    const float4 x0a = x0[0], x0b = x0[1], x0c = x0[2], x0d = x0[3];
    float4 x1a = 0, x1b = 0, x1c = 0, x1d = 0;
    if constexpr (TWO_SLOTS) {
      device const float4 *x1 = (device const float4 *)(x1p + kb * 256);
      x1a = x1[0]; x1b = x1[1]; x1c = x1[2]; x1d = x1[3];
    }
    for (uint r = 0; r < 4; ++r) {
      const uint row = min(row0 + (INTERLEAVE_ROWS ? r * 2 : r), N - 1);
      const float d = float(de[ulong(row) * blkPerRow + kb]);
      device const uchar *p = be + ulong(row) * bStride + kb * 96;
      const uint b0_0 = p[2 * li], b0_1 = p[2 * li + 1];
      const uint b1_0 = p[32 + 2 * li], b1_1 = p[32 + 2 * li + 1];
      const uint b2_0 = p[64 + 2 * li], b2_1 = p[64 + 2 * li + 1];
      const uint nib = (b2_0 >> 6) | ((b2_1 >> 6) << 2);
      const float db = d * (0.5f + float(nib)) * 0.25f;
      {
        const half4 ga0 = lut3[b0_0], gb0 = lut3[b1_0];
        const half2 gc0 = lut2[b2_0 & 63u];
        const float4 wa0 = float4(float(ga0.x), float(ga0.y), float(ga0.z), float(gb0.x));
        const float4 wb0 = float4(float(gb0.y), float(gb0.z), float(gc0.x), float(gc0.y));
        a0[r] = fma(db, q4_dot8(wa0, wb0, x0a, x0b), a0[r]);
        if constexpr (TWO_SLOTS) a1[r] = fma(db, q4_dot8(wa0, wb0, x1a, x1b), a1[r]);
      }
      {
        const half4 ga1 = lut3[b0_1], gb1 = lut3[b1_1];
        const half2 gc1 = lut2[b2_1 & 63u];
        const float4 wa1 = float4(float(ga1.x), float(ga1.y), float(ga1.z), float(gb1.x));
        const float4 wb1 = float4(float(gb1.y), float(gb1.z), float(gc1.x), float(gc1.y));
        a0[r] = fma(db, q4_dot8(wa1, wb1, x0c, x0d), a0[r]);
        if constexpr (TWO_SLOTS) a1[r] = fma(db, q4_dot8(wa1, wb1, x1c, x1d), a1[r]);
      }
    }
  }
  for (uint r = 0; r < 4; ++r) {
    acc0[r] = a0[r];
    if constexpr (TWO_SLOTS) acc1[r] = a1[r];
  }
}

template <uint TYPE, bool TWO_SLOTS>
inline void acc_q4_16l(device const uchar *Q4, device const uint *SC, device const half *D,
                       threadgroup const half2 *hlut,
                       device const float *x0p, device const float *x1p,
                       uint expert, uint row0, uint N, uint blkPerRow,
                       uint li, uint ib, thread float acc0[4], thread float acc1[4]) {
#pragma clang fp reassociate(off)
  const uint q4Stride = blkPerRow * 128;
  const uint scW = (TYPE == GGML_IQ2_S) ? 2u : 1u;
  device const uchar *qe = Q4 + ulong(expert) * N * q4Stride;
  device const uint *se = SC + ulong(expert) * N * blkPerRow * scW;
  device const half *de = D + ulong(expert) * N * blkPerRow;

  for (uint r = 0; r < 4; ++r) {
    acc0[r] = 0.f;
    if constexpr (TWO_SLOTS) acc1[r] = 0.f;
  }
  for (uint kb = 0; kb < blkPerRow; ++kb) {
    device const float4 *x0 = (device const float4 *)(x0p + kb * 256);
    const float4 x0a = x0[0], x0b = x0[1], x0c = x0[2], x0d = x0[3];
    float4 x1a, x1b, x1c, x1d;
    if constexpr (TWO_SLOTS) {
      device const float4 *x1 = (device const float4 *)(x1p + kb * 256);
      x1a = x1[0]; x1b = x1[1]; x1c = x1[2]; x1d = x1[3];
    }
    for (uint r = 0; r < 4; ++r) {
      const uint row = min(row0 + r * 2, N - 1);
      const uchar4 q0 = *((device const uchar4 *)(qe + ulong(row) * q4Stride + kb * 128) + li * 2);
      const uchar4 q1 = *((device const uchar4 *)(qe + ulong(row) * q4Stride + kb * 128) + li * 2 + 1);
      const float4 wa = float4(float2(hlut[q0.x]), float2(hlut[q0.y]));
      const float4 wb = float4(float2(hlut[q0.z]), float2(hlut[q0.w]));
      const float4 wc = float4(float2(hlut[q1.x]), float2(hlut[q1.y]));
      const float4 wd = float4(float2(hlut[q1.z]), float2(hlut[q1.w]));
      // In 16-lane mode, (li & 1)*2 and (li & 1)*2+1 share the exact same scale nibble for all IQ types.
      const float db = q4_db(TYPE, se, de, row, kb, blkPerRow, ib, (li & 1) * 2);
      acc0[r] = fma(db, q4_dot8(wc, wd, x0c, x0d), fma(db, q4_dot8(wa, wb, x0a, x0b), acc0[r]));
      if constexpr (TWO_SLOTS)
        acc1[r] = fma(db, q4_dot8(wc, wd, x1c, x1d), fma(db, q4_dot8(wa, wb, x1a, x1b), acc1[r]));
    }
  }
}

// Sequential 16-lane fused gate+up+swiglu: gate runs kb=0..blkPerRow-1, then up.
// IQ2 uses lossless IQ2_B216S (98 B/256, 1.87 KB TG LUT, zero sc buffer read);
// IQ3 uses direct-code Q4 (134 B/256, 1 KB TG LUT).
template <uint TYPE_G, uint TYPE_U>
kernel void fused_gu_seq_16l(device const uchar *Q4g [[buffer(0)]], device const uint *SCg [[buffer(1)]],
                             device const half *Dg [[buffer(2)]], device const uchar *Q4u [[buffer(3)]],
                             device const uint *SCu [[buffer(4)]], device const half *Du [[buffer(5)]],
                             device const float *X [[buffer(6)]], device float *Act [[buffer(7)]],
                             constant MatmulArgs &a [[buffer(8)]], device const uint *groups [[buffer(9)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  const uint nItems = groups[kQ4GroupNItems];
  if (tg.y >= nItems) return;
  constexpr bool HAS_B216 = (TYPE_G == GGML_IQ2_S || TYPE_U == GGML_IQ2_S);
  constexpr bool HAS_XXS = (TYPE_G == GGML_IQ3_XXS || TYPE_U == GGML_IQ3_XXS);
  constexpr bool HAS_Q4_G = (TYPE_G == GGML_IQ3_S);
  constexpr bool HAS_Q4_U = (TYPE_U == GGML_IQ3_S);
  threadgroup half4 lut3[HAS_B216 ? 216 : 1];
  threadgroup half2 lut2[HAS_B216 ? 36 : 1];
  threadgroup half4 gX[HAS_XXS ? 256 : 1];
  threadgroup uint2 sx2[HAS_XXS ? 16 : 1];
  threadgroup half2 lutG[HAS_Q4_G ? 256 : 1];
  threadgroup half2 lutU[(HAS_Q4_U && TYPE_G != TYPE_U) ? 256 : 1];
  if constexpr (HAS_B216) load_b216_luts(tid, lut3, lut2);
  if constexpr (HAS_XXS) { load_grid_xxs(tid, gX); load_sx2(tid, sx2); }
  if constexpr (HAS_Q4_G) {
    for (uint b = tid; b < 256; b += 128) {
      lutG[b] = half2(half(q4_nib(TYPE_G, b & 15u)), half(q4_nib(TYPE_G, b >> 4)));
      if constexpr (HAS_Q4_U && TYPE_G != TYPE_U)
        lutU[b] = half2(half(q4_nib(TYPE_U, b & 15u)), half(q4_nib(TYPE_U, b >> 4)));
    }
  } else if constexpr (HAS_Q4_U) {
    for (uint b = tid; b < 256; b += 128)
      lutU[b] = half2(half(q4_nib(TYPE_U, b & 15u)), half(q4_nib(TYPE_U, b >> 4)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half2 *pLutU = (HAS_Q4_G && TYPE_G == TYPE_U) ? lutG : lutU;

  const uint item = groups[kQ4GroupItems + tg.y];
  const uint expert = item & 0xFFu;
  const uint s0 = (item >> 8) & 0xFFu;
  const uint s1 = (item >> 16) & 0xFFu;
  const uint halfId = lane >> 4, li = lane & 15, ib = li >> 1;
  const uint blkPerRow = a.K / 256;
  constexpr bool PURE_98 = (!HAS_Q4_G && !HAS_Q4_U);
  const uint row0 = PURE_98 ? ((tg.x * 8 + simd * 2 + halfId) * 4) : ((tg.x * 4 + simd) * 8 + halfId);
  const uint rowStep = PURE_98 ? 1u : 2u;
  if ((tg.x * 4 + simd) * 8 >= a.N) return;
  device const float *x0p = X + ulong(s0 / a.slotsPerX) * a.xStride + 16 * li;
  if (s1 == 0xFFu) {
    float g0[4], u0[4], dummy[4];
    if constexpr (TYPE_G == GGML_IQ2_S)
      acc_b216s_16l<false, !PURE_98>(Q4g, Dg, lut3, lut2, x0p, x0p, expert, row0, a.N, blkPerRow, li, g0, dummy);
    else if constexpr (TYPE_G == GGML_IQ3_XXS)
      acc_xxs98_16l<false, !PURE_98>(Q4g, Dg, gX, sx2, x0p, x0p, expert, row0, a.N, blkPerRow, li, g0, dummy);
    else
      acc_q4_16l<TYPE_G, false>(Q4g, SCg, Dg, lutG, x0p, x0p, expert, row0, a.N, blkPerRow, li, ib, g0, dummy);
    if constexpr (TYPE_U == GGML_IQ2_S)
      acc_b216s_16l<false, !PURE_98>(Q4u, Du, lut3, lut2, x0p, x0p, expert, row0, a.N, blkPerRow, li, u0, dummy);
    else if constexpr (TYPE_U == GGML_IQ3_XXS)
      acc_xxs98_16l<false, !PURE_98>(Q4u, Du, gX, sx2, x0p, x0p, expert, row0, a.N, blkPerRow, li, u0, dummy);
    else
      acc_q4_16l<TYPE_U, false>(Q4u, SCu, Du, pLutU, x0p, x0p, expert, row0, a.N, blkPerRow, li, ib, u0, dummy);
    for (uint r = 0; r < 4; ++r) {
      const uint row = row0 + r * rowStep;
      if (row >= a.N) break;
      const float gv0 = q4_simd_sum16(g0[r]), uv0 = q4_simd_sum16(u0[r]);
      if (li == 0) Act[ulong(s0) * a.yStride + row] = q4_bf16r(q4_bf16r(uv0) * q4_silu(q4_bf16r(gv0)));
    }
  } else {
    device const float *x1p = X + ulong(s1 / a.slotsPerX) * a.xStride + 16 * li;
    float g0[4], g1[4], u0[4], u1[4];
    if constexpr (TYPE_G == GGML_IQ2_S)
      acc_b216s_16l<true, !PURE_98>(Q4g, Dg, lut3, lut2, x0p, x1p, expert, row0, a.N, blkPerRow, li, g0, g1);
    else if constexpr (TYPE_G == GGML_IQ3_XXS)
      acc_xxs98_16l<true, !PURE_98>(Q4g, Dg, gX, sx2, x0p, x1p, expert, row0, a.N, blkPerRow, li, g0, g1);
    else
      acc_q4_16l<TYPE_G, true>(Q4g, SCg, Dg, lutG, x0p, x1p, expert, row0, a.N, blkPerRow, li, ib, g0, g1);
    if constexpr (TYPE_U == GGML_IQ2_S)
      acc_b216s_16l<true, !PURE_98>(Q4u, Du, lut3, lut2, x0p, x1p, expert, row0, a.N, blkPerRow, li, u0, u1);
    else if constexpr (TYPE_U == GGML_IQ3_XXS)
      acc_xxs98_16l<true, !PURE_98>(Q4u, Du, gX, sx2, x0p, x1p, expert, row0, a.N, blkPerRow, li, u0, u1);
    else
      acc_q4_16l<TYPE_U, true>(Q4u, SCu, Du, pLutU, x0p, x1p, expert, row0, a.N, blkPerRow, li, ib, u0, u1);
    for (uint r = 0; r < 4; ++r) {
      const uint row = row0 + r * rowStep;
      if (row >= a.N) break;
      const float gv0 = q4_simd_sum16(g0[r]), uv0 = q4_simd_sum16(u0[r]);
      const float gv1 = q4_simd_sum16(g1[r]), uv1 = q4_simd_sum16(u1[r]);
      if (li == 0) {
        Act[ulong(s0) * a.yStride + row] = q4_bf16r(q4_bf16r(uv0) * q4_silu(q4_bf16r(gv0)));
        Act[ulong(s1) * a.yStride + row] = q4_bf16r(q4_bf16r(uv1) * q4_silu(q4_bf16r(gv1)));
      }
    }
  }
}

template <uint TYPE>
kernel void down_q4_16l(device const uchar *Q4 [[buffer(0)]], device const uint *SC [[buffer(1)]],
                        device const half *D [[buffer(2)]], device const float *X [[buffer(3)]],
                        device float *Y [[buffer(4)]], constant MatmulArgs &a [[buffer(5)]],
                        device const uint *groups [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  const uint nItems = groups[kQ4GroupNItems];
  if (tg.y >= nItems) return;
  if constexpr (TYPE == GGML_IQ2_S || TYPE == GGML_IQ3_XXS) {
    threadgroup half4 lut3[TYPE == GGML_IQ2_S ? 216 : 1];
    threadgroup half2 lut2[TYPE == GGML_IQ2_S ? 36 : 1];
    threadgroup half4 gX[TYPE == GGML_IQ3_XXS ? 256 : 1];
    threadgroup uint2 sx2[TYPE == GGML_IQ3_XXS ? 16 : 1];
    if constexpr (TYPE == GGML_IQ2_S) load_b216_luts(tid, lut3, lut2);
    else { load_grid_xxs(tid, gX); load_sx2(tid, sx2); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint item = groups[kQ4GroupItems + tg.y];
    const uint expert = item & 0xFFu;
    const uint s0 = (item >> 8) & 0xFFu;
    const uint s1 = (item >> 16) & 0xFFu;
    const uint halfId = lane >> 4, li = lane & 15;
    const uint blkPerRow = a.K / 256;
    device const float *x0p = X + ulong(a.xPerSlot ? s0 : s0 / a.slotsPerX) * a.xStride + 16 * li;
    device const float *x1p = (s1 == 0xFFu) ? x0p : (X + ulong(a.xPerSlot ? s1 : s1 / a.slotsPerX) * a.xStride + 16 * li);
    // 2 passes (64 rows/TG, grid.x=32) halves TG LUT init + barrier overhead on K=512 down.
    for (uint pass = 0; pass < 2; ++pass) {
      const uint row0 = ((tg.x * 2 + pass) * 8 + simd * 2 + halfId) * 4;
      if (row0 >= a.N) break;
      if (s1 == 0xFFu) {
        float acc0[4], dummy[4];
        if constexpr (TYPE == GGML_IQ2_S)
          acc_b216s_16l<false>(Q4, D, lut3, lut2, x0p, x0p, expert, row0, a.N, blkPerRow, li, acc0, dummy);
        else
          acc_xxs98_16l<false>(Q4, D, gX, sx2, x0p, x0p, expert, row0, a.N, blkPerRow, li, acc0, dummy);
        for (uint r = 0; r < 4; ++r) {
          const uint row = row0 + r;
          if (row >= a.N) break;
          const float v0 = q4_simd_sum16(acc0[r]);
          if (li == 0) Y[ulong(s0) * a.yStride + row] = q4_bf16r(v0);
        }
      } else {
        float acc0[4], acc1[4];
        if constexpr (TYPE == GGML_IQ2_S)
          acc_b216s_16l<true>(Q4, D, lut3, lut2, x0p, x1p, expert, row0, a.N, blkPerRow, li, acc0, acc1);
        else
          acc_xxs98_16l<true>(Q4, D, gX, sx2, x0p, x1p, expert, row0, a.N, blkPerRow, li, acc0, acc1);
        for (uint r = 0; r < 4; ++r) {
          const uint row = row0 + r;
          if (row >= a.N) break;
          const float v0 = q4_simd_sum16(acc0[r]), v1 = q4_simd_sum16(acc1[r]);
          if (li == 0) {
            Y[ulong(s0) * a.yStride + row] = q4_bf16r(v0);
            Y[ulong(s1) * a.yStride + row] = q4_bf16r(v1);
          }
        }
      }
    }
    return;
  }
  threadgroup half2 hlut[256];
  for (uint b = tid; b < 256; b += 128)
    hlut[b] = half2(half(q4_nib(TYPE, b & 15u)), half(q4_nib(TYPE, b >> 4)));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint item = groups[kQ4GroupItems + tg.y];
  const uint expert = item & 0xFFu;
  const uint s0 = (item >> 8) & 0xFFu;
  const uint s1 = (item >> 16) & 0xFFu;
  const uint halfId = lane >> 4;
  const uint li = lane & 15;
  const uint ib = li >> 1;
  const uint blkPerRow = a.K / 256, q4Stride = a.K / 2;
  const uint scW = (TYPE == GGML_IQ2_S) ? 2u : 1u;
  const uint row0 = (tg.x * 4 + simd) * 8 + halfId;
  if ((tg.x * 4 + simd) * 8 >= a.N) return;
  device const uchar *qe = Q4 + ulong(expert) * a.N * q4Stride;
  device const uint *se = SC + ulong(expert) * a.N * blkPerRow * scW;
  device const half *de = D + ulong(expert) * a.N * blkPerRow;
  device const float *x0p = X + ulong(a.xPerSlot ? s0 : s0 / a.slotsPerX) * a.xStride + li * 16;

  if (s1 == 0xFFu) {
    float acc0[4] = {};
    for (uint kb = 0; kb < blkPerRow; ++kb) {
      device const float4 *xp = (device const float4 *)(x0p + kb * 256);
      const float4 x0a = xp[0], x0b = xp[1], x0c = xp[2], x0d = xp[3];
      for (uint r = 0; r < 4; ++r) {
        const uint row = min(row0 + r * 2, a.N - 1);
        const uchar4 qb0 = *((device const uchar4 *)(qe + ulong(row) * q4Stride + kb * 128) + li * 2);
        const uchar4 qb1 = *((device const uchar4 *)(qe + ulong(row) * q4Stride + kb * 128) + li * 2 + 1);
        const float db = q4_db(TYPE, se, de, row, kb, blkPerRow, ib, (li & 1) * 2);
        const float p0 = q4_dot8(float4(float2(hlut[qb0.x]), float2(hlut[qb0.y])),
                                 float4(float2(hlut[qb0.z]), float2(hlut[qb0.w])), x0a, x0b);
        const float p1 = q4_dot8(float4(float2(hlut[qb1.x]), float2(hlut[qb1.y])),
                                 float4(float2(hlut[qb1.z]), float2(hlut[qb1.w])), x0c, x0d);
        acc0[r] = fma(db, p1, fma(db, p0, acc0[r]));
      }
    }
    for (uint r = 0; r < 4; ++r) {
      const uint row = row0 + r * 2;
      if (row >= a.N) break;
      const float v0 = q4_simd_sum16(acc0[r]);
      if (li == 0) Y[ulong(s0) * a.yStride + row] = q4_bf16r(v0);
    }
  } else {
    device const float *x1p = X + ulong(a.xPerSlot ? s1 : s1 / a.slotsPerX) * a.xStride + li * 16;
    float acc0[4] = {}, acc1[4] = {};
    for (uint kb = 0; kb < blkPerRow; ++kb) {
      device const float4 *x0 = (device const float4 *)(x0p + kb * 256);
      device const float4 *x1 = (device const float4 *)(x1p + kb * 256);
      const float4 x0a = x0[0], x0b = x0[1], x0c = x0[2], x0d = x0[3];
      const float4 x1a = x1[0], x1b = x1[1], x1c = x1[2], x1d = x1[3];
      for (uint r = 0; r < 4; ++r) {
        const uint row = min(row0 + r * 2, a.N - 1);
        const uchar4 qb0 = *((device const uchar4 *)(qe + ulong(row) * q4Stride + kb * 128) + li * 2);
        const uchar4 qb1 = *((device const uchar4 *)(qe + ulong(row) * q4Stride + kb * 128) + li * 2 + 1);
        const float db = q4_db(TYPE, se, de, row, kb, blkPerRow, ib, (li & 1) * 2);
        const float4 wa = float4(float2(hlut[qb0.x]), float2(hlut[qb0.y]));
        const float4 wb = float4(float2(hlut[qb0.z]), float2(hlut[qb0.w]));
        const float4 wc = float4(float2(hlut[qb1.x]), float2(hlut[qb1.y]));
        const float4 wd = float4(float2(hlut[qb1.z]), float2(hlut[qb1.w]));
        acc0[r] = fma(db, q4_dot8(wc, wd, x0c, x0d), fma(db, q4_dot8(wa, wb, x0a, x0b), acc0[r]));
        acc1[r] = fma(db, q4_dot8(wc, wd, x1c, x1d), fma(db, q4_dot8(wa, wb, x1a, x1b), acc1[r]));
      }
    }
    for (uint r = 0; r < 4; ++r) {
      const uint row = row0 + r * 2;
      if (row >= a.N) break;
      const float v0 = q4_simd_sum16(acc0[r]), v1 = q4_simd_sum16(acc1[r]);
      if (li == 0) {
        Y[ulong(s0) * a.yStride + row] = q4_bf16r(v0);
        Y[ulong(s1) * a.yStride + row] = q4_bf16r(v1);
      }
    }
  }
}

// moe_route_fast with shared-expert slot-8 SwiGLU AND moe_group_fast folded in
// (-80 dispatches vs baseline: eliminates both swiglu_slot8 and moe_group_fast).
// The last routing threadgroup to finish (via atomic counter `done`, reset to 0
// before exiting, zero spin-wait) executes moe_group_fast on all 256 threads.
// Grid: (rows), group: (256). Same bits.
kernel void moe_route_group_sw8(device const float *logits [[buffer(0)]], device const float *y [[buffer(1)]],
                                device const float *sharedGate [[buffer(2)]], device uint *ids [[buffer(3)]],
                                device float *weights [[buffer(4)]], device const float *expGate [[buffer(5)]],
                                device const float *expUp [[buffer(6)]], device float *expAct [[buffer(7)]],
                                device uint *groups [[buffer(8)]], device atomic_uint *done [[buffer(9)]],
                                constant uint &rows [[buffer(10)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[8];
  threadgroup float candV[64];
  threadgroup uint candI[64];
  threadgroup float chosenV[8];
  threadgroup uint chosenI[8];
  threadgroup uint isLast[1];

  const ulong s8 = (ulong(row) * 9 + 8) * 512 + tid;
  expAct[s8] = q4_bf16r(q4_bf16r(expUp[s8]) * q4_silu(q4_bf16r(expGate[s8])));
  expAct[s8 + 256] = q4_bf16r(q4_bf16r(expUp[s8 + 256]) * q4_silu(q4_bf16r(expGate[s8 + 256])));

  const float my = logits[row * 256 + tid];
  bool taken = false;
  for (uint r = 0; r < 8; ++r) {
    const float cand = taken ? -INFINITY : my;
    const float m = simd_max(cand);
    const uint idx = simd_min(cand == m && !taken ? tid : 0xFFFFFFFFu);
    if (lane == 0) {
      candV[simd * 8 + r] = m;
      candI[simd * 8 + r] = idx;
    }
    if (tid == idx) taken = true;
  }
  float part = 0.f;
  for (uint i = 0; i < 8; ++i) part += y[row * 2048 + tid + 256 * i] * sharedGate[tid + 256 * i];
  const float pv = simd_sum(part);
  if (lane == 0) scratch[simd] = pv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0) {
    const float v0 = candV[lane], v1 = candV[lane + 32];
    const uint i0 = candI[lane], i1 = candI[lane + 32];
    bool t0 = false, t1 = false;
    for (uint r = 0; r < 8; ++r) {
      const float c0 = t0 ? -INFINITY : v0;
      const float c1 = t1 ? -INFINITY : v1;
      const float best = c0 >= c1 ? c0 : c1;
      const uint bestIdx = (c0 > c1 || (c0 == c1 && i0 < i1)) ? i0 : i1;
      const float m = simd_max(best);
      const uint idx = simd_min(best == m ? bestIdx : 0xFFFFFFFFu);
      if (lane == 0) {
        chosenV[r] = m;
        chosenI[r] = idx;
      }
      if (i0 == idx) t0 = true;
      if (i1 == idx) t1 = true;
    }
    if (lane == 0) {
      float gate = 0.f;
      for (uint k = 0; k < 8; ++k) gate += scratch[k];
      const float lmax = chosenV[0];
      float e[8], sum = 0.f;
      for (uint r = 0; r < 8; ++r) e[r] = fast::exp2((chosenV[r] - lmax) * kQ4Log2e), sum += e[r];
      for (uint r = 0; r < 8; ++r) {
        ids[row * 9 + r] = chosenI[r];
        weights[row * 9 + r] = e[r] / sum;
      }
      ids[row * 9 + 8] = 256;
      weights[row * 9 + 8] = 1.f / (1.f + fast::exp2(-kQ4Log2e * gate));
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      const uint prev = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed);
      isLast[0] = (prev == rows - 1u) ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!isLast[0]) return;

  // Last threadgroup resets counter and runs moe_group_fast across all 256 threads.
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (tid == 0) atomic_store_explicit(done, 0u, memory_order_relaxed);

  threadgroup atomic_uint mask[256][5];
  threadgroup uint sFirst[8], sAct[8], sIt[8];
  const uint nWords = (rows <= 8) ? 3u : 5u;
  for (uint w = 0; w < nWords; ++w) atomic_store_explicit(&mask[tid][w], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint totalSlots = rows * 9;
  if (tid < totalSlots) {
    const uint id = ids[tid];
    if (id < 256) atomic_fetch_or_explicit(&mask[id][tid >> 5], 1u << (tid & 31), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint mw[5] = {};
  uint n = 0;
  for (uint w = 0; w < nWords; ++w) {
    mw[w] = atomic_load_explicit(&mask[tid][w], memory_order_relaxed);
    n += popcount(mw[w]);
  }
  const uint isAct = n != 0 ? 1u : 0u;
  const uint nIt = (n + 1u) >> 1;

  const uint pf = simd_prefix_exclusive_sum(n);
  const uint pa = simd_prefix_exclusive_sum(isAct);
  const uint pi = simd_prefix_exclusive_sum(nIt);
  if (lane == 31) {
    sFirst[simd] = pf + n;
    sAct[simd] = pa + isAct;
    sIt[simd] = pi + nIt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint bf = 0, ba = 0, bi = 0;
  for (uint i = 0; i < simd; ++i) bf += sFirst[i], ba += sAct[i], bi += sIt[i];
  const uint first = bf + pf;
  const uint rank = ba + pa;
  uint itAt = bi + pi;
  groups[tid] = first;
  if (isAct) groups[401 + 1 + rank] = tid;
  if (tid == 255) {
    groups[256] = first + n;
    groups[401] = rank + isAct;
    groups[kQ4GroupNItems] = itAt + nIt;
  }
  if (n) {
    uint at = 257 + first;
    uint have = 0, prevSlot = 0;
    for (uint w = 0; w < nWords; ++w) {
      uint bits = mw[w];
      while (bits) {
        const uint b = ctz(bits);
        const uint sl = w * 32 + b;
        groups[at++] = sl;
        if (have) {
          groups[kQ4GroupItems + itAt++] = tid | (prevSlot << 8) | (sl << 16);
          have = 0;
        } else {
          prevSlot = sl;
          have = 1;
        }
        bits &= bits - 1;
      }
    }
    if (have) groups[kQ4GroupItems + itAt++] = tid | (prevSlot << 8) | (0xFFu << 16);
  }
}

// moe_route_fast with shared-expert slot-8 SwiGLU folded in (when fuseMoeIn already
// produced expGate[:,8] and expUp[:,8]). Grid: (rows), group: (256). Same bits.
kernel void moe_route_fast_sw8(device const float *logits [[buffer(0)]], device const float *y [[buffer(1)]],
                               device const float *sharedGate [[buffer(2)]], device uint *ids [[buffer(3)]],
                               device float *weights [[buffer(4)]], device const float *expGate [[buffer(5)]],
                               device const float *expUp [[buffer(6)]], device float *expAct [[buffer(7)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[8];
  threadgroup float candV[64];
  threadgroup uint candI[64];
  threadgroup float chosenV[8];
  threadgroup uint chosenI[8];

  const ulong s8 = (ulong(row) * 9 + 8) * 512 + tid;
  expAct[s8] = q4_bf16r(q4_bf16r(expUp[s8]) * q4_silu(q4_bf16r(expGate[s8])));
  expAct[s8 + 256] = q4_bf16r(q4_bf16r(expUp[s8 + 256]) * q4_silu(q4_bf16r(expGate[s8 + 256])));

  const float my = logits[row * 256 + tid];
  bool taken = false;
  for (uint r = 0; r < 8; ++r) {
    const float cand = taken ? -INFINITY : my;
    const float m = simd_max(cand);
    const uint idx = simd_min(cand == m && !taken ? tid : 0xFFFFFFFFu);
    if (lane == 0) {
      candV[simd * 8 + r] = m;
      candI[simd * 8 + r] = idx;
    }
    if (tid == idx) taken = true;
  }
  float part = 0.f;
  for (uint i = 0; i < 8; ++i) part += y[row * 2048 + tid + 256 * i] * sharedGate[tid + 256 * i];
  const float pv = simd_sum(part);
  if (lane == 0) scratch[simd] = pv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0) {
    const float v0 = candV[lane], v1 = candV[lane + 32];
    const uint i0 = candI[lane], i1 = candI[lane + 32];
    bool t0 = false, t1 = false;
    for (uint r = 0; r < 8; ++r) {
      const float c0 = t0 ? -INFINITY : v0;
      const float c1 = t1 ? -INFINITY : v1;
      const float best = c0 >= c1 ? c0 : c1;
      const uint bestIdx = (c0 > c1 || (c0 == c1 && i0 < i1)) ? i0 : i1;
      const float m = simd_max(best);
      const uint idx = simd_min(best == m ? bestIdx : 0xFFFFFFFFu);
      if (lane == 0) {
        chosenV[r] = m;
        chosenI[r] = idx;
      }
      if (i0 == idx) t0 = true;
      if (i1 == idx) t1 = true;
    }
    if (lane == 0) {
      float gate = 0.f;
      for (uint k = 0; k < 8; ++k) gate += scratch[k];
      const float lmax = chosenV[0];
      float e[8], sum = 0.f;
      for (uint r = 0; r < 8; ++r) e[r] = fast::exp2((chosenV[r] - lmax) * kQ4Log2e), sum += e[r];
      for (uint r = 0; r < 8; ++r) {
        ids[row * 9 + r] = chosenI[r];
        weights[row * 9 + r] = e[r] / sum;
      }
      ids[row * 9 + 8] = 256;
      weights[row * 9 + 8] = 1.f / (1.f + fast::exp2(-kQ4Log2e * gate));
    }
  }
}

// SwiGLU for the shared expert slot (slot 8 of each row) when not folded into moe_route_fast_sw8.
kernel void swiglu_slot8(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                         device float *act [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const ulong i = (ulong(gid.y) * 9 + 8) * 512 + gid.x;
  act[i] = q4_bf16r(q4_bf16r(up[i]) * q4_silu(q4_bf16r(gate[i])));
}

// Vectorized moe_combine (same bits as moe_combine). Grid: (512, rows).
kernel void moe_combine_f4(device const float *out [[buffer(0)]], device const float *weights [[buffer(1)]],
                           device float *branch [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, row = gid.y;
  float4 s = float4(0.f);
  for (uint r = 0; r < 9; ++r) {
    const float w = weights[row * 9 + r];
    const float4 v = *(device const float4 *)(out + (ulong(row) * 9 + r) * 2048 + d4 * 4);
    s += w * float4(q4_bf16r(v.x), q4_bf16r(v.y), q4_bf16r(v.z), q4_bf16r(v.w));
  }
  *(device float4 *)(branch + ulong(row) * 2048 + d4 * 4) =
      float4(q4_bf16r(s.x), q4_bf16r(s.y), q4_bf16r(s.z), q4_bf16r(s.w));
}

#define INST_GU(TG, TU) \
  template [[host_name("fused_gu_seq_16l_" #TG "_" #TU)]] kernel void fused_gu_seq_16l<TG, TU>( \
      device const uchar *, device const uint *, device const half *, \
      device const uchar *, device const uint *, device const half *, \
      device const float *, device float *, constant MatmulArgs &, device const uint *, uint2, uint, uint, uint);
#define INST_GU_H(TG, TU) INST_GU(TG, TU)

INST_GU_H(GGML_IQ2_S, GGML_IQ2_S)
INST_GU_H(GGML_IQ3_S, GGML_IQ3_S)
INST_GU_H(GGML_IQ3_XXS, GGML_IQ3_S)
INST_GU_H(GGML_IQ3_XXS, GGML_IQ2_S)
INST_GU_H(GGML_IQ2_S, GGML_IQ3_XXS)

#define INST_DOWN(T) \
  template [[host_name("down_q4_16l_" #T)]] kernel void down_q4_16l<T>( \
      device const uchar *, device const uint *, device const half *, \
      device const float *, device float *, constant MatmulArgs &, device const uint *, uint2, uint, uint, uint);
#define INST_DOWN_H(T) INST_DOWN(T)

INST_DOWN_H(GGML_IQ2_S)
INST_DOWN_H(GGML_IQ3_XXS)
INST_DOWN_H(GGML_IQ3_S)
