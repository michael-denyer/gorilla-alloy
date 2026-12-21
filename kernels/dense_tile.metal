// Tile-major lossless dense matmul kernels for Q8_0, Q5_K, and IQ4_XS.
// Each 8-row x 128-value (Q8_0) or 8-row x 256-value (Q5_K, IQ4_XS) tile is
// packed contiguously in exact simdgroup lane order (from tile_mma_lane),
// giving coalesced loads, zero stride across rows, and exact same bits as
// GGUF row-major decode32.
#include <metal_stdlib>
#include "quant.h"
#include "../src/kernel_args.h"
using namespace metal;

inline uint2 tile_mma_lane(uint lane) {
  const uint qid = lane >> 2;
  return uint2((qid & 4) | ((lane >> 1) & 3), ((qid & 2) << 1) | ((lane & 1) << 1));
}

template <uint TYPE>
inline void decode32_tile(device const uchar *W, uint rg, uint s128, uint numS128, uint fm, uint c, uint lane,
                          thread float *y);

template <>
inline void decode32_tile<GGML_Q8_0>(device const uchar *W, uint rg, uint s128, uint numS128, uint fm, uint c,
                                     uint lane, thread float *y) {
  device const uchar *tile = W + (ulong(rg) * numS128 + s128) * 1088;
  const float d = float(((device const half *)tile)[lane]);
  device const uint *qs = (device const uint *)(tile + 64);
  for (uint w = 0; w < 8; ++w) {
    const char4 q = as_type<char4>(qs[w * 32 + lane]);
    y[4 * w + 0] = d * float(q.x);
    y[4 * w + 1] = d * float(q.y);
    y[4 * w + 2] = d * float(q.z);
    y[4 * w + 3] = d * float(q.w);
  }
}

template <>
inline void decode32_tile<GGML_IQ4_XS>(device const uchar *W, uint rg, uint s128, uint numS128, uint fm, uint c,
                                       uint lane, thread float *y) {
  const uint numS256 = numS128 >> 1, sb = s128 >> 1, h = s128 & 1;
  device const uchar *tile = W + (ulong(rg) * numS256 + sb) * 1104;
  const float d = float(((device const half *)tile)[fm]);
  const float dl = d * float(int(tile[16 + h * 32 + lane]) - 32);
  device const uint *qs = (device const uint *)(tile + 80 + h * 512);
  for (uint w = 0; w < 4; ++w) {
    const uint q = qs[w * 32 + lane];
    y[4 * w + 0] = dl * float(kIQ4NLValues[q & 0xFu]);
    y[4 * w + 1] = dl * float(kIQ4NLValues[(q >> 8) & 0xFu]);
    y[4 * w + 2] = dl * float(kIQ4NLValues[(q >> 16) & 0xFu]);
    y[4 * w + 3] = dl * float(kIQ4NLValues[(q >> 24) & 0xFu]);
    y[16 + 4 * w + 0] = dl * float(kIQ4NLValues[(q >> 4) & 0xFu]);
    y[16 + 4 * w + 1] = dl * float(kIQ4NLValues[(q >> 12) & 0xFu]);
    y[16 + 4 * w + 2] = dl * float(kIQ4NLValues[(q >> 20) & 0xFu]);
    y[16 + 4 * w + 3] = dl * float(kIQ4NLValues[(q >> 28) & 0xFu]);
  }
}

template <>
inline void decode32_tile<GGML_Q5_K>(device const uchar *W, uint rg, uint s128, uint numS128, uint fm, uint c,
                                     uint lane, thread float *y) {
  const uint numS256 = numS128 >> 1, sb = s128 >> 1, h = s128 & 1;
  device const uchar *tile = W + (ulong(rg) * numS256 + sb) * 1408;
  const uint ib = h * 4 + c;
  uint s, m;
  scale_min_k4(ib, tile + 32 + fm * 12, s, m);
  const float d = float(((device const half *)tile)[fm]) * float(s);
  const float mn = float(((device const half *)(tile + 16))[fm]) * float(m);
  device const uint *qh = (device const uint *)(tile + 128);
  device const uint *ql = (device const uint *)(tile + 384 + h * 512);
  const uint nib = ib & 1;
  const uint qli = fm * 2 + (c >> 1);
  for (uint w = 0; w < 8; ++w) {
    const uint q = ((ql[w * 16 + qli] >> (4 * nib)) & 0x0F0F0F0Fu) | (((qh[w * 8 + fm] >> ib) & 0x01010101u) << 4);
    for (uint e = 0; e < 4; ++e) y[4 * w + e] = d * float((q >> (8 * e)) & 0xFFu) - mn;
  }
}

inline float dense_tile_hc_low(float v) {
  const float x = float(bfloat(v)) * 0.25f;
  return float(bfloat(x / (1.f + fast::exp2(-1.44269504089f * x))));
}

template <>
inline void decode32_tile<GGML_Q6_K>(device const uchar *W, uint rg, uint s128, uint numS128, uint fm, uint c,
                                     uint lane, thread float *y) {
  const uint numS256 = numS128 >> 1, sb = s128 >> 1, n = s128 & 1;
  device const uchar *tile = W + (ulong(rg) * numS256 + sb) * 1680;
  const float d = float(((device const half *)tile)[fm]);
  device const char *sc = (device const char *)(tile + 16 + fm * 16 + n * 8 + c * 2);
  const float d0 = d * float(sc[0]), d1 = d * float(sc[1]);
  device const uint *qh = (device const uint *)(tile + 144 + n * 256);
  device const uint *ql = (device const uint *)(tile + 656 + n * 512);
  const uint shift = 2 * c, nib = c < 2 ? 0 : 4, qli = fm * 2 + (c & 1);
  for (uint w = 0; w < 8; ++w) {
    const uint lw = ql[w * 16 + qli] >> nib, hw = qh[w * 8 + fm] >> shift;
    const float ds = w < 4 ? d0 : d1;
    for (uint e = 0; e < 4; ++e) {
      const int v = int(((lw >> (8 * e)) & 0xFu) | (((hw >> (8 * e)) & 3u) << 4)) - 32;
      y[4 * w + e] = ds * float(v);
    }
  }
}

// 256-entry exact float2 LUT for IQ4_XS byte -> (lo, hi) table values (2 KB TG memory).
// Avoids 32 divergent constant-memory lookups + half->float conversions per slice; exact same bits.
inline void init_iq4_lut256(threadgroup float2 *lut, uint tid, uint threads) {
  for (uint i = tid; i < 256; i += threads)
    lut[i] = float2(float(kIQ4NLValues[i & 0xFu]), float(kIQ4NLValues[i >> 4]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void mma_slice_1(thread float2 &acc, thread const float *w, device const float *xr0, device const float *xr1) {
  simdgroup_float8x8 d;
  d.thread_elements()[0] = acc.x;
  d.thread_elements()[1] = acc.y;
  for (uint j4 = 0; j4 < 16; j4 += 4) {
    const float4 x0 = float4(*(device const packed_float4 *)(xr0 + j4));
    const float4 x1 = float4(*(device const packed_float4 *)(xr1 + j4));
    for (uint jj = 0; jj < 4; ++jj) {
      simdgroup_float8x8 m, x;
      m.thread_elements()[0] = w[j4 + jj];
      m.thread_elements()[1] = w[j4 + jj + 16];
      x.thread_elements()[0] = x0[jj];
      x.thread_elements()[1] = x1[jj];
      simdgroup_multiply_accumulate(d, m, x, d);
    }
  }
  acc = float2(d.thread_elements()[0], d.thread_elements()[1]);
}

template <uint TYPE, uint T>
inline void tile_mma_chain_iq4(device const uchar *W, uint rg, uint numS128, thread device const float **xr,
                               uint kBegin, uint kEnd, uint fm, uint fn, uint lane, thread float2 *acc,
                               threadgroup const float2 *iq4Lut) {
  const uint numS256 = numS128 >> 1;
  if (T == 2) {
    float2 acc0 = 0.f, acc1 = 0.f;
    device const float *xr0 = xr[0], *xr1 = xr[1], *xr2 = xr[2], *xr3 = xr[3];
    for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
      const uint s128 = k0 >> 7, sb = s128 >> 1, h = s128 & 1;
      device const uchar *tile = W + (ulong(rg) * numS256 + sb) * 1104;
      const float d = float(((device const half *)tile)[fm]);
      const float dl = d * float(int(tile[16 + h * 32 + lane]) - 32);
      device const uint *qs = (device const uint *)(tile + 80 + h * 512);
      float w[32];
      for (uint wi = 0; wi < 4; ++wi) {
        const uchar4 qb = as_type<uchar4>(qs[wi * 32 + lane]);
        const float2 p0 = iq4Lut[qb.x], p1 = iq4Lut[qb.y], p2 = iq4Lut[qb.z], p3 = iq4Lut[qb.w];
        w[4 * wi + 0] = dl * p0.x; w[16 + 4 * wi + 0] = dl * p0.y;
        w[4 * wi + 1] = dl * p1.x; w[16 + 4 * wi + 1] = dl * p1.y;
        w[4 * wi + 2] = dl * p2.x; w[16 + 4 * wi + 2] = dl * p2.y;
        w[4 * wi + 3] = dl * p3.x; w[16 + 4 * wi + 3] = dl * p3.y;
      }
      mma_slice_1(acc0, w, xr0 + k0, xr1 + k0);
      mma_slice_1(acc1, w, xr2 + k0, xr3 + k0);
    }
    acc[0] = acc0;
    acc[1] = acc1;
    return;
  }
  for (uint t = 0; t < T; ++t) acc[t] = 0.f;
  for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
    const uint s128 = k0 >> 7, sb = s128 >> 1, h = s128 & 1;
    device const uchar *tile = W + (ulong(rg) * numS256 + sb) * 1104;
    const float d = float(((device const half *)tile)[fm]);
    const float dl = d * float(int(tile[16 + h * 32 + lane]) - 32);
    device const uint *qs = (device const uint *)(tile + 80 + h * 512);
    float w[32];
    for (uint wi = 0; wi < 4; ++wi) {
      const uchar4 qb = as_type<uchar4>(qs[wi * 32 + lane]);
      const float2 p0 = iq4Lut[qb.x], p1 = iq4Lut[qb.y], p2 = iq4Lut[qb.z], p3 = iq4Lut[qb.w];
      w[4 * wi + 0] = dl * p0.x; w[16 + 4 * wi + 0] = dl * p0.y;
      w[4 * wi + 1] = dl * p1.x; w[16 + 4 * wi + 1] = dl * p1.y;
      w[4 * wi + 2] = dl * p2.x; w[16 + 4 * wi + 2] = dl * p2.y;
      w[4 * wi + 3] = dl * p3.x; w[16 + 4 * wi + 3] = dl * p3.y;
    }
    for (uint t = 0; t < T; ++t) mma_slice_1(acc[t], w, xr[t * 2] + k0, xr[t * 2 + 1] + k0);
  }
}

template <uint TYPE, uint T>
inline void tile_mma_chain(device const uchar *W, uint rg, uint numS128, thread device const float **xr,
                           uint kBegin, uint kEnd, uint fm, uint fn, uint lane, thread float2 *acc) {
  const uint c = fn >> 1;
  if (T == 2) {
    float2 acc0 = 0.f, acc1 = 0.f;
    device const float *xr0 = xr[0], *xr1 = xr[1], *xr2 = xr[2], *xr3 = xr[3];
    for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
      float w[32];
      decode32_tile<TYPE>(W, rg, k0 >> 7, numS128, fm, c, lane, w);
      mma_slice_1(acc0, w, xr0 + k0, xr1 + k0);
      mma_slice_1(acc1, w, xr2 + k0, xr3 + k0);
    }
    acc[0] = acc0;
    acc[1] = acc1;
    return;
  }
  for (uint t = 0; t < T; ++t) acc[t] = 0.f;
  for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
    float w[32];
    decode32_tile<TYPE>(W, rg, k0 >> 7, numS128, fm, c, lane, w);
    for (uint t = 0; t < T; ++t) mma_slice_1(acc[t], w, xr[t * 2] + k0, xr[t * 2 + 1] + k0);
  }
}

// Dispatches tile-major chain for {8, 13, 14, 23}, row-major decode32 chain for {30}.
template <uint TYPE, uint T>
inline void mixed_mma_chain(device const uchar *W, uint rg, uint N, ulong rowBytes, uint K,
                            thread device const float **xr, uint kBegin, uint kEnd, uint fm, uint fn, uint lane,
                            thread float2 *acc, threadgroup const float2 *iq4Lut) {
  if (TYPE == GGML_IQ4_XS && iq4Lut)
    tile_mma_chain_iq4<TYPE, T>(W, rg, K >> 7, xr, kBegin, kEnd, fm, fn, lane, acc, iq4Lut);
  else
    tile_mma_chain<TYPE, T>(W, rg, K >> 7, xr, kBegin, kEnd, fm, fn, lane, acc);
}

template <uint TYPE, uint T>
inline void row_mma_chain(device const uchar *W, uint rg, uint N, ulong rowBytes,
                          thread device const float **xr, uint kBegin, uint kEnd, uint fm, uint fn,
                          thread float2 *acc) {
  const uint row = min(rg * 8 + fm, N - 1);
  device const uchar *wr = W + ulong(row) * rowBytes;
  for (uint t = 0; t < T; ++t) acc[t] = 0.f;
  const uint c = fn >> 1;
  for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
    float w[32];
    decode32<TYPE>(wr, k0 / 32 + c, w);
    for (uint t = 0; t < T; ++t) {
      simdgroup_float8x8 d;
      d.thread_elements()[0] = acc[t].x;
      d.thread_elements()[1] = acc[t].y;
      for (uint j4 = 0; j4 < 16; j4 += 4) {
        const float4 x0 = float4(*(device const packed_float4 *)(xr[t * 2] + k0 + j4));
        const float4 x1 = float4(*(device const packed_float4 *)(xr[t * 2 + 1] + k0 + j4));
        for (uint jj = 0; jj < 4; ++jj) {
          simdgroup_float8x8 m, x;
          m.thread_elements()[0] = w[j4 + jj];
          m.thread_elements()[1] = w[j4 + jj + 16];
          x.thread_elements()[0] = x0[jj];
          x.thread_elements()[1] = x1[jj];
          simdgroup_multiply_accumulate(d, m, x, d);
        }
      }
      acc[t] = float2(d.thread_elements()[0], d.thread_elements()[1]);
    }
  }
}

template <>
inline void mixed_mma_chain<30, 1>(device const uchar *W, uint rg, uint N, ulong rowBytes, uint K,
                                   thread device const float **xr, uint kBegin, uint kEnd, uint fm, uint fn, uint lane,
                                   thread float2 *acc, threadgroup const float2 *) {
  row_mma_chain<30, 1>(W, rg, N, rowBytes, xr, kBegin, kEnd, fm, fn, acc);
}
template <>
inline void mixed_mma_chain<30, 2>(device const uchar *W, uint rg, uint N, ulong rowBytes, uint K,
                                   thread device const float **xr, uint kBegin, uint kEnd, uint fm, uint fn, uint lane,
                                   thread float2 *acc, threadgroup const float2 *) {
  row_mma_chain<30, 2>(W, rg, N, rowBytes, xr, kBegin, kEnd, fm, fn, acc);
}

template <uint TYPE, uint T>
kernel void dense_tile_mma(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 iq4Lut[TYPE == GGML_IQ4_XS ? 256 : 1];
  if (TYPE == GGML_IQ4_XS) init_iq4_lut256(iq4Lut, simd * 32 + lane, 128);
  const uint2 f = tile_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint rg = tg * 4 + simd;
  const uint row0 = rg * 8;
  if (row0 >= a.N) return;
  device const float *xr[T * 2];
  for (uint i = 0; i < T * 2; ++i)
    xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  float2 acc[T];
  if (TYPE == GGML_IQ4_XS)
    tile_mma_chain_iq4<TYPE, T>(W, rg, a.K >> 7, xr, 0, a.K, fm, fn, lane, acc, iq4Lut);
  else
    tile_mma_chain<TYPE, T>(W, rg, a.K >> 7, xr, 0, a.K, fm, fn, lane, acc);
  if (row0 + fm >= a.N) return;
  for (uint t = 0; t < T; ++t)
    for (uint e = 0; e < 2; ++e) {
      const uint b = t * 8 + fn + e;
      if (b >= a.batch) continue;
      device float *y = Y + ulong(b) * a.yStride + row0 + fm;
      const float v = e ? acc[t].y : acc[t].x;
      const float o = a.accumulate ? *y + v : v;
      *y = a.round ? float(bfloat(o)) : o;
    }
}

template <uint TYPE, uint T, uint SPLITS, uint ROWS_PER_TG>
kernel void dense_tile_split(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                             device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[ROWS_PER_TG][SPLITS][T * 32];
  threadgroup float2 iq4Lut[TYPE == GGML_IQ4_XS ? 256 : 1];
  if (TYPE == GGML_IQ4_XS) init_iq4_lut256(iq4Lut, simd * 32 + lane, ROWS_PER_TG * SPLITS * 32);
  const uint r = simd / SPLITS;
  const uint s = simd % SPLITS;
  const uint2 f = tile_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint rg = tg * ROWS_PER_TG + r;
  const uint row0 = rg * 8;
  const uint kBegin = s * a.kSlices * 128;
  const uint kEnd = min(a.K, kBegin + a.kSlices * 128);
  if (row0 < a.N) {
    device const float *xr[T * 2];
    for (uint i = 0; i < T * 2; ++i)
      xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
    float2 acc[T];
    if (TYPE == GGML_IQ4_XS)
      tile_mma_chain_iq4<TYPE, T>(W, rg, a.K >> 7, xr, kBegin, kEnd, fm, fn, lane, acc, iq4Lut);
    else
      tile_mma_chain<TYPE, T>(W, rg, a.K >> 7, xr, kBegin, kEnd, fm, fn, lane, acc);
    for (uint t = 0; t < T; ++t) part[r][s][t * 32 + lane] = acc[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s != 0 || row0 + fm >= a.N) return;
  {
#pragma clang fp reassociate(off)
    for (uint t = 0; t < T; ++t) {
      float sx = 0.f, sy = 0.f;
      for (uint i = 0; i < SPLITS; ++i) {
        const float2 p = part[r][i][t * 32 + lane];
        sx += p.x;
        sy += p.y;
      }
      for (uint e = 0; e < 2; ++e) {
        const uint b = t * 8 + fn + e;
        if (b >= a.batch) continue;
        device float *y = Y + ulong(b) * a.yStride + row0 + fm;
        const float v = e ? sy : sx;
        const float o = a.accumulate ? *y + v : v;
        *y = a.round == 2 ? dense_tile_hc_low(o) : (a.round ? float(bfloat(o)) : o);
      }
    }
  }
}

template <uint TYPE, uint T>
inline void mixed_nosplit_tile(device const uchar *W, device const float *X, device float *Y, uint K,
                               uint N, ulong rowBytes, uint batch, uint xStride, uint yStride, uint round,
                               uint rg, uint lane, threadgroup const float2 *iq4Lut) {
  const uint row0 = rg * 8;
  if (row0 >= N) return;
  const uint2 f = tile_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  device const float *xr[T * 2];
  for (uint i = 0; i < T * 2; ++i)
    xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), batch - 1)) * xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  float2 acc[T];
  mixed_mma_chain<TYPE, T>(W, rg, N, rowBytes, K, xr, 0, K, fm, fn, lane, acc, iq4Lut);
  if (row0 + fm >= N) return;
  for (uint t = 0; t < T; ++t)
    for (uint e = 0; e < 2; ++e) {
      const uint b = t * 8 + fn + e;
      if (b >= batch) continue;
      const float v = e ? acc[t].y : acc[t].x;
      Y[ulong(b) * yStride + row0 + fm] = round ? float(bfloat(v)) : v;
    }
}

// Helper: runs one 8-row tile split into `SPLITS` exact-order K-splits across 4 simdgroups.
// `kSlices` is the exact slice count per split (matching Encoder::matmul: (K/128 + SPLITS - 1)/SPLITS).
template <uint TYPE, uint T, uint SPLITS>
inline void mixed_exact_split_tile(device const uchar *W, device const float *X, device float *Y, uint K,
                                   uint N, ulong rowBytes, uint batch, uint xStride, uint yStride, uint round,
                                   uint rg, uint simd, uint lane, threadgroup float2 *part,
                                   threadgroup const float2 *iq4Lut) {
  const uint row0 = rg * 8;
  const uint slices = K >> 7;
  const uint kSlices = (slices + SPLITS - 1) / SPLITS;
  const uint perSimd = SPLITS / 4;
  if (row0 < N) {
    const uint2 f = tile_mma_lane(lane);
    const uint fm = f.x, fn = f.y;
    device const float *xr[T * 2];
    for (uint i = 0; i < T * 2; ++i)
      xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), batch - 1)) * xStride + 32 * (fm >> 1) + 16 * (fm & 1);
    for (uint p = 0; p < perSimd; ++p) {
      const uint sp = simd * perSimd + p;
      const uint kBegin = sp * kSlices * 128;
      const uint kEnd = min(K, kBegin + kSlices * 128);
      float2 acc[T];
      mixed_mma_chain<TYPE, T>(W, rg, N, rowBytes, K, xr, kBegin, kEnd, fm, fn, lane, acc, iq4Lut);
      for (uint t = 0; t < T; ++t) part[sp * (T * 32) + t * 32 + lane] = acc[t];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 f = tile_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  if (simd != 0 || row0 + fm >= N) return;
  {
#pragma clang fp reassociate(off)
    for (uint t = 0; t < T; ++t) {
      float sx = 0.f, sy = 0.f;
      for (uint i = 0; i < SPLITS; ++i) {
        const float2 pv = part[i * (T * 32) + t * 32 + lane];
        sx += pv.x;
        sy += pv.y;
      }
      for (uint e = 0; e < 2; ++e) {
        const uint b = t * 8 + fn + e;
        if (b >= batch) continue;
        const float v = e ? sy : sx;
        Y[ulong(b) * yStride + row0 + fm] = round ? float(bfloat(v)) : v;
      }
    }
  }
}

template <uint T0, uint T1, uint NT>
kernel void dense_tile_pair(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                            device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                            device const float *X [[buffer(4)]], constant MultiMatmulArgs &a [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[16 * NT * 32];
  threadgroup float2 iq4Lut[(T0 == GGML_IQ4_XS || T1 == GGML_IQ4_XS) ? 256 : 1];
  if (T0 == GGML_IQ4_XS || T1 == GGML_IQ4_XS) init_iq4_lut256(iq4Lut, simd * 32 + lane, 128);
  const uint tgs0 = (a.N[0] + 31) / 32;
  if (tg < tgs0)
    mixed_nosplit_tile<T0, NT>(W0, X, Y0, a.K, a.N[0], a.rowBytes[0], a.batch, a.xStride, a.yStride[0], a.round[0],
                               tg * 4 + simd, lane, iq4Lut);
  else
    mixed_exact_split_tile<T1, NT, 16>(W1, X, Y1, a.K, a.N[1], a.rowBytes[1], a.batch, a.xStride, a.yStride[1],
                                       a.round[1], tg - tgs0, simd, lane, part, iq4Lut);
}

// Exact-order fused triple:
//   MODE == 0 (attn q+k+v): q splits=1 (4 row-tiles/TG), k splits=8 (1/TG), v splits=8 (1/TG)
//   MODE == 1 (moe router+gateShared+upShared): router splits=16 (1/TG), gate splits=8 (1/TG), up splits=8 (1/TG)
template <uint T0, uint T1, uint T2, uint NT, uint MODE>
kernel void dense_tile_triple_exact(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                                    device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                                    device const uchar *W2 [[buffer(4)]], device float *Y2 [[buffer(5)]],
                                    device const float *X [[buffer(6)]], constant MultiMatmulArgs &a [[buffer(7)]],
                                    uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[(MODE == 0 ? 8 : 16) * NT * 32];
  threadgroup float2 iq4Lut[(T0 == GGML_IQ4_XS || T1 == GGML_IQ4_XS || T2 == GGML_IQ4_XS) ? 256 : 1];
  if (T0 == GGML_IQ4_XS || T1 == GGML_IQ4_XS || T2 == GGML_IQ4_XS)
    init_iq4_lut256(iq4Lut, simd * 32 + lane, 128);
  const uint tgs0 = MODE == 0 ? (a.N[0] + 31) / 32 : (a.N[0] + 7) / 8;
  const uint tgs1 = (a.N[1] + 7) / 8;
  if (tg < tgs0) {
    if (MODE == 0)
      mixed_nosplit_tile<T0, NT>(W0, X, Y0, a.K, a.N[0], a.rowBytes[0], a.batch, a.xStride, a.yStride[0], a.round[0],
                                 tg * 4 + simd, lane, iq4Lut);
    else
      mixed_exact_split_tile<T0, NT, 16>(W0, X, Y0, a.K, a.N[0], a.rowBytes[0], a.batch, a.xStride, a.yStride[0],
                                         a.round[0], tg, simd, lane, part, iq4Lut);
  } else if (tg < tgs0 + tgs1) {
    mixed_exact_split_tile<T1, NT, 8>(W1, X, Y1, a.K, a.N[1], a.rowBytes[1], a.batch, a.xStride, a.yStride[1],
                                      a.round[1], tg - tgs0, simd, lane, part, iq4Lut);
  } else {
    mixed_exact_split_tile<T2, NT, 8>(W2, X, Y2, a.K, a.N[2], a.rowBytes[2], a.batch, a.xStride, a.yStride[2],
                                      a.round[2], tg - tgs0 - tgs1, simd, lane, part, iq4Lut);
  }
}

#define INST_TILE_MMA_(T, NT)                                                                          \
  template [[host_name("dense_tile_mma_" #T "_" #NT)]] kernel void dense_tile_mma<T, NT>(              \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, uint, uint, uint);
#define INST_TILE_SPLIT_(T, NT, S, R)                                                                      \
  template [[host_name("dense_tile_split_" #T "_" #NT "_" #S)]] kernel void dense_tile_split<T, NT, S, R>( \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, uint, uint, uint);
#define INST_TILE_TYPE(T)         \
  INST_TILE_MMA_(T, 1)            \
  INST_TILE_MMA_(T, 2)            \
  INST_TILE_SPLIT_(T, 1, 2, 1)    \
  INST_TILE_SPLIT_(T, 2, 2, 1)    \
  INST_TILE_SPLIT_(T, 1, 4, 1)    \
  INST_TILE_SPLIT_(T, 2, 4, 1)    \
  INST_TILE_SPLIT_(T, 1, 8, 1)    \
  INST_TILE_SPLIT_(T, 2, 8, 1)    \
  INST_TILE_SPLIT_(T, 1, 16, 1)   \
  INST_TILE_SPLIT_(T, 2, 16, 1)

INST_TILE_TYPE(8)
INST_TILE_TYPE(13)
INST_TILE_TYPE(14)
INST_TILE_TYPE(23)

#define INST_TPAIR_(A, B, NT)                                                                             \
  template [[host_name("dense_tile_pair_" #A "_" #B "_" #NT)]] kernel void dense_tile_pair<A, B, NT>(     \
      device const uchar *, device float *, device const uchar *, device float *, device const float *,   \
      constant MultiMatmulArgs &, uint, uint, uint);
#define INST_TPAIR(A, B) INST_TPAIR_(A, B, 1) INST_TPAIR_(A, B, 2)

#define INST_TTRIPLE_(A, B, C, NT, M)                                                                          \
  template [[host_name("dense_tile_triple_exact_" #A "_" #B "_" #C "_" #NT "_" #M)]] kernel void               \
  dense_tile_triple_exact<A, B, C, NT, M>(device const uchar *, device float *, device const uchar *,          \
                                          device float *, device const uchar *, device float *,                \
                                          device const float *, constant MultiMatmulArgs &, uint, uint, uint);
#define INST_TTRIPLE(A, B, C, M) INST_TTRIPLE_(A, B, C, 1, M) INST_TTRIPLE_(A, B, C, 2, M)

// qkvGate + betaAlpha
INST_TPAIR(13, 8)
INST_TPAIR(23, 8)

// attn q + k + v (exact splits: q=1, k=8, v=8)
INST_TTRIPLE(13, 14, 8, 0)
INST_TTRIPLE(23, 14, 8, 0)
INST_TTRIPLE(23, 13, 14, 0)
INST_TTRIPLE(23, 14, 14, 0)

// router (BF16) + gateShared + upShared (exact splits: router=16, gate=8, up=8)
INST_TTRIPLE(30, 13, 13, 1)
INST_TTRIPLE(30, 13, 23, 1)
INST_TTRIPLE(30, 14, 13, 1)

// Fused h.up (N=8192, K=256, 4 streams x 2048) + hc_mix:
//   x[row][d] = bf16(sum_{k=0..3} n[row][k*2048 + d] * sigm(bf16(g[row][k*2048 + d])) * 0.25)
// Grid: 256 TGs (dTile = tg), 4 simds/TG (stream k = simd), exact same tile order & bits.
// Also writes bfloat xBf[row][d] for direct matmul2d device-tensor reads.
template <uint TYPE, uint T>
kernel void dense_tile_hc_up_mix(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                                 device const float *N_in [[buffer(2)]], device float *Y [[buffer(3)]],
                                 device bfloat *Ybf [[buffer(4)]], constant MatmulArgs &a [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[4][T * 32];
  const uint2 f = tile_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint rg = simd * 256 + tg;
  device const float *xr[T * 2];
  for (uint i = 0; i < T * 2; ++i)
    xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  float2 acc[T];
  mixed_mma_chain<TYPE, T>(W, rg, a.N, a.rowBytes, a.K, xr, 0, a.K, fm, fn, lane, acc, nullptr);
  for (uint t = 0; t < T; ++t) part[simd][t * 32 + lane] = acc[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd != 0) return;
  const uint d = tg * 8 + fm;
  for (uint t = 0; t < T; ++t)
    for (uint e = 0; e < 2; ++e) {
      const uint b = t * 8 + fn + e;
      if (b >= a.batch) continue;
      float s = 0.f;
      const ulong nBase = ulong(b) * 8192 + d;
      for (uint k = 0; k < 4; ++k) {
        const float g = float(bfloat(e ? part[k][t * 32 + lane].y : part[k][t * 32 + lane].x));
        s += N_in[nBase + k * 2048] * (1.f / (1.f + fast::exp2(-1.44269504089f * g)));
      }
      const bfloat bv = bfloat(s / 4.f);
      Y[ulong(b) * 2048 + d] = float(bv);
      Ybf[ulong(b) * 2048 + d] = bv;
    }
}

#define INST_HC_UP_MIX_(T, NT)                                                                                  \
  template [[host_name("dense_tile_hc_up_mix_" #T "_" #NT)]] kernel void dense_tile_hc_up_mix<T, NT>(           \
      device const uchar *, device const float *, device const float *, device float *, device bfloat *,        \
      constant MatmulArgs &, uint, uint, uint);
#define INST_HC_UP_MIX(T) INST_HC_UP_MIX_(T, 1) INST_HC_UP_MIX_(T, 2)

INST_HC_UP_MIX(8)
INST_HC_UP_MIX(30)
