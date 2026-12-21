// Dense matmul kernels with single-pass deterministic K-split reduction.
// Each threadgroup owns ROWS_PER_TG tiles of 8 weight rows and runs all SPLITS
// K-splits of a row tile inside the same threadgroup, then simdgroup s==0 sums
// the split partials in exact order 0..SPLITS-1 (reassociation off).
// Eliminates mma_reduce dispatches and partial-sum DRAM traffic while matching
// mma + mma_reduce bit for bit.
#include <metal_stdlib>
#include "quant.h"
#include "../src/kernel_args.h"
using namespace metal;

inline uint2 dense_mma_lane(uint lane) {
  const uint qid = lane >> 2;
  return uint2((qid & 4) | ((lane >> 1) & 3), ((qid & 2) << 1) | ((lane & 1) << 1));
}

template <uint TYPE, uint T>
inline void dense_mma_chain(device const uchar *wr, thread device const float **xr, uint kBegin, uint kEnd, uint fn,
                            thread float2 *acc) {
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

inline float dense_hc_low(float v) {
  const float x = float(bfloat(v)) * 0.25f;
  return float(bfloat(x / (1.f + fast::exp2(-1.44269504089f * x))));
}

template <uint TYPE, uint T, uint SPLITS, uint ROWS_PER_TG>
kernel void dense_mma_split(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                            device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[ROWS_PER_TG][SPLITS][T * 32];
  const uint rg = simd / SPLITS;
  const uint s = simd % SPLITS;
  const uint2 f = dense_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint row0 = (tg * ROWS_PER_TG + rg) * 8;
  const uint kBegin = s * a.kSlices * 128;
  const uint kEnd = min(a.K, kBegin + a.kSlices * 128);

  if (row0 < a.N) {
    const uint row = min(row0 + fm, a.N - 1);
    device const float *xr[T * 2];
    for (uint i = 0; i < T * 2; ++i)
      xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
    float2 acc[T];
    dense_mma_chain<TYPE, T>(W + ulong(row) * a.rowBytes, xr, kBegin, kEnd, fn, acc);
    for (uint t = 0; t < T; ++t) part[rg][s][t * 32 + lane] = acc[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s != 0 || row0 + fm >= a.N) return;

  {
#pragma clang fp reassociate(off)
    for (uint t = 0; t < T; ++t) {
      float sx = 0.f, sy = 0.f;
      for (uint i = 0; i < SPLITS; ++i) {
        const float2 p = part[rg][i][t * 32 + lane];
        sx += p.x;
        sy += p.y;
      }
      for (uint e = 0; e < 2; ++e) {
        const uint b = t * 8 + fn + e;
        if (b >= a.batch) continue;
        device float *y = Y + ulong(b) * a.yStride + row0 + fm;
        const float v = e ? sy : sx;
        const float o = a.accumulate ? *y + v : v;
        *y = a.round == 2 ? dense_hc_low(o) : (a.round ? float(bfloat(o)) : o);
      }
    }
  }
}

#define INSTANTIATE_SPLIT_(T, NT, S, R)                                                                 \
  template [[host_name("dense_mma_split_" #T "_" #NT "_" #S)]] kernel void dense_mma_split<T, NT, S, R>( \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, uint, uint, uint);
#define INSTANTIATE_SPLIT(T, NT, S, R) INSTANTIATE_SPLIT_(T, NT, S, R)

#define INSTANTIATE_SPLIT_TYPE(T)     \
  INSTANTIATE_SPLIT(T, 1, 2, 1)       \
  INSTANTIATE_SPLIT(T, 2, 2, 1)       \
  INSTANTIATE_SPLIT(T, 1, 4, 1)       \
  INSTANTIATE_SPLIT(T, 2, 4, 1)       \
  INSTANTIATE_SPLIT(T, 1, 8, 1)       \
  INSTANTIATE_SPLIT(T, 2, 8, 1)       \
  INSTANTIATE_SPLIT(T, 1, 16, 1)      \
  INSTANTIATE_SPLIT(T, 2, 16, 1)

INSTANTIATE_SPLIT_TYPE(GGML_F32)
INSTANTIATE_SPLIT_TYPE(GGML_BF16)
INSTANTIATE_SPLIT_TYPE(GGML_Q8_0)
INSTANTIATE_SPLIT_TYPE(GGML_Q4_K)
INSTANTIATE_SPLIT_TYPE(GGML_Q5_K)
INSTANTIATE_SPLIT_TYPE(GGML_Q6_K)
INSTANTIATE_SPLIT_TYPE(GGML_IQ4_XS)

// Fused helper: runs one 8-row tile of matrix `W` (no split) or with SPLITS in-TG.
template <uint TYPE, uint T>
inline void dense_mma_nosplit_tile(device const uchar *W, device const float *X, device float *Y, uint K,
                                   uint N, ulong rowBytes, uint batch, uint xStride, uint yStride, uint round,
                                   uint row0, uint lane) {
  if (row0 >= N) return;
  const uint2 f = dense_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint row = min(row0 + fm, N - 1);
  device const float *xr[T * 2];
  for (uint i = 0; i < T * 2; ++i)
    xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), batch - 1)) * xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  float2 acc[T];
  dense_mma_chain<TYPE, T>(W + ulong(row) * rowBytes, xr, 0, K, fn, acc);
  if (row0 + fm >= N) return;
  for (uint t = 0; t < T; ++t)
    for (uint e = 0; e < 2; ++e) {
      const uint b = t * 8 + fn + e;
      if (b >= batch) continue;
      const float v = e ? acc[t].y : acc[t].x;
      Y[ulong(b) * yStride + row0 + fm] = round ? float(bfloat(v)) : v;
    }
}

// Fused 2-matrix dense matmul sharing X and K (4 simdgroups/TG, 32 rows/TG, no split).
template <uint T0, uint T1, uint NT>
kernel void dense_mma_pair(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                           device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                           device const float *X [[buffer(4)]], constant MultiMatmulArgs &a [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint tgs0 = (a.N[0] + 31) / 32;
  if (tg < tgs0) {
    dense_mma_nosplit_tile<T0, NT>(W0, X, Y0, a.K, a.N[0], a.rowBytes[0], a.batch, a.xStride, a.yStride[0],
                                   a.round[0], (tg * 4 + simd) * 8, lane);
  } else {
    dense_mma_nosplit_tile<T1, NT>(W1, X, Y1, a.K, a.N[1], a.rowBytes[1], a.batch, a.xStride, a.yStride[1],
                                   a.round[1], ((tg - tgs0) * 4 + simd) * 8, lane);
  }
}

// Fused 3-matrix dense matmul sharing X and K (4 simdgroups/TG, SPLITS in {1,2,4}).
template <uint T0, uint T1, uint T2, uint NT, uint SPLITS, uint ROWS_PER_TG>
kernel void dense_mma_triple(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                             device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                             device const uchar *W2 [[buffer(4)]], device float *Y2 [[buffer(5)]],
                             device const float *X [[buffer(6)]], constant MultiMatmulArgs &a [[buffer(7)]],
                             uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint tileStride = 8 * ROWS_PER_TG;
  const uint tgs0 = (a.N[0] + tileStride - 1) / tileStride;
  const uint tgs1 = (a.N[1] + tileStride - 1) / tileStride;
  const uint which = tg < tgs0 ? 0 : (tg < tgs0 + tgs1 ? 1 : 2);
  const uint localTg = which == 0 ? tg : (which == 1 ? tg - tgs0 : tg - tgs0 - tgs1);
  device const uchar *W = which == 0 ? W0 : (which == 1 ? W1 : W2);
  device float *Y = which == 0 ? Y0 : (which == 1 ? Y1 : Y2);
  const uint N = a.N[which], yStride = a.yStride[which], rnd = a.round[which];
  const ulong rb = a.rowBytes[which];

  if (SPLITS == 1) {
    const uint row0 = (localTg * 4 + simd) * 8;
    if (which == 0)
      dense_mma_nosplit_tile<T0, NT>(W, X, Y, a.K, N, rb, a.batch, a.xStride, yStride, rnd, row0, lane);
    else if (which == 1)
      dense_mma_nosplit_tile<T1, NT>(W, X, Y, a.K, N, rb, a.batch, a.xStride, yStride, rnd, row0, lane);
    else
      dense_mma_nosplit_tile<T2, NT>(W, X, Y, a.K, N, rb, a.batch, a.xStride, yStride, rnd, row0, lane);
    return;
  }

  threadgroup float2 part[ROWS_PER_TG][SPLITS][NT * 32];
  const uint rg = simd / SPLITS, s = simd % SPLITS;
  const uint2 f = dense_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint row0 = (localTg * ROWS_PER_TG + rg) * 8;
  const uint kBegin = s * a.kSlices * 128;
  const uint kEnd = min(a.K, kBegin + a.kSlices * 128);
  if (row0 < N) {
    const uint row = min(row0 + fm, N - 1);
    device const float *xr[NT * 2];
    for (uint i = 0; i < NT * 2; ++i)
      xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
    float2 acc[NT];
    if (which == 0)
      dense_mma_chain<T0, NT>(W + ulong(row) * rb, xr, kBegin, kEnd, fn, acc);
    else if (which == 1)
      dense_mma_chain<T1, NT>(W + ulong(row) * rb, xr, kBegin, kEnd, fn, acc);
    else
      dense_mma_chain<T2, NT>(W + ulong(row) * rb, xr, kBegin, kEnd, fn, acc);
    for (uint t = 0; t < NT; ++t) part[rg][s][t * 32 + lane] = acc[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (s != 0 || row0 + fm >= N) return;
  {
#pragma clang fp reassociate(off)
    for (uint t = 0; t < NT; ++t) {
      float sx = 0.f, sy = 0.f;
      for (uint i = 0; i < SPLITS; ++i) {
        const float2 p = part[rg][i][t * 32 + lane];
        sx += p.x;
        sy += p.y;
      }
      for (uint e = 0; e < 2; ++e) {
        const uint b = t * 8 + fn + e;
        if (b >= a.batch) continue;
        const float v = e ? sy : sx;
        Y[ulong(b) * yStride + row0 + fm] = rnd ? float(bfloat(v)) : v;
      }
    }
  }
}

#define INST_PAIR_(A, B, NT)                                                                             \
  template [[host_name("dense_mma_pair_" #A "_" #B "_" #NT)]] kernel void dense_mma_pair<A, B, NT>(      \
      device const uchar *, device float *, device const uchar *, device float *, device const float *,  \
      constant MultiMatmulArgs &, uint, uint, uint);
#define INST_PAIR(A, B) INST_PAIR_(A, B, 1) INST_PAIR_(A, B, 2)

#define INST_TRIPLE_(A, B, C, NT, S, R)                                                                        \
  template [[host_name("dense_mma_triple_" #A "_" #B "_" #C "_" #NT "_" #S)]] kernel void                      \
  dense_mma_triple<A, B, C, NT, S, R>(device const uchar *, device float *, device const uchar *,              \
                                      device float *, device const uchar *, device float *,                    \
                                      device const float *, constant MultiMatmulArgs &, uint, uint, uint);
#define INST_TRIPLE(A, B, C, S, R) INST_TRIPLE_(A, B, C, 1, S, R) INST_TRIPLE_(A, B, C, 2, S, R)

// qkvGate + betaAlpha
INST_PAIR(13, 8)
INST_PAIR(23, 8)

// attn q + k + v (no split, piggybacks k/v onto q's 256 TGs)
INST_TRIPLE(13, 14, 8, 1, 4)
INST_TRIPLE(23, 14, 8, 1, 4)
INST_TRIPLE(23, 13, 14, 1, 4)
INST_TRIPLE(23, 14, 14, 1, 4)

// router (BF16) + gateShared + upShared (SPLITS = 1, 2, 4)
INST_TRIPLE(30, 13, 13, 1, 4)
INST_TRIPLE(30, 13, 23, 1, 4)
INST_TRIPLE(30, 14, 13, 1, 4)
INST_TRIPLE(30, 13, 13, 2, 2)
INST_TRIPLE(30, 13, 23, 2, 2)
INST_TRIPLE(30, 14, 13, 2, 2)
INST_TRIPLE(30, 13, 13, 4, 1)
INST_TRIPLE(30, 13, 23, 4, 1)
INST_TRIPLE(30, 14, 13, 4, 1)
