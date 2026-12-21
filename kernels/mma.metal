// Quantized matrix times up to 16 activation vectors on the simdgroup matrix
// units: Y[b][n] = sum_k W[n][k] X[b][k], with X and Y F32. Each simdgroup
// owns 8 weight rows and works alone, with no threadgroup memory: for each
// 128-value slice of K, lane (row fm, quarter c) decodes sub-block c of the
// slice of row fm into registers, and the slice's 128 products run as 16
// 8x8x8 steps, step j taking positions j and j + 16 of each of the four
// sub-blocks (the matrix's k index 2c + e is sub-block c, position j + 16e).
// X tiles are loaded to match, T tiles of 8 vectors: a lane's X positions
// are 16 consecutive floats a vector, loaded four at a time.
//
// A matrix with few rows splits K (grid y, a.kSlices slices each) into
// partial sums at Y + split * a.partStride, which mma_reduce adds in split
// order. The split depends on the matrix's shape alone, every vector's sum
// runs over the same slices, steps and splits whatever the batch, and the
// matrix unit gives every column the same bits (tools/matmul_bench.mm
// checks), so a row's result does not depend on how many rows share the step.
#include <metal_stdlib>
#include "quant.h"
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kMmaSimds = 4;

// Lane (fm, fn)'s share of a simdgroup's 8 rows times T tiles of 8 vectors
// over K values [kBegin, kEnd): wr is the lane's weight row, xr[t * 2 + e]
// the X row of vector fn + e of tile t, offset to the lane's first k position.
inline void mma_step_1(thread float2 &acc, thread const float *w, device const float *xr0, device const float *xr1) {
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
inline void mma_chain(device const uchar *wr, thread device const float **xr, uint kBegin, uint kEnd, uint fn,
                      thread float2 *acc) {
  const uint c = fn >> 1;
  // A tile's 16 steps run together, its accumulator held in a matrix
  // across them: 9-16% faster at two tiles than alternating tiles a step.
  // Scalar acc0/acc1 + xr0..xr3 at T==2 avoids array-indexed register spills.
  if (T == 2) {
    float2 acc0 = 0.f, acc1 = 0.f;
    device const float *xr0 = xr[0], *xr1 = xr[1], *xr2 = xr[2], *xr3 = xr[3];
    for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
      float w[32];
      decode32<TYPE>(wr, k0 / 32 + c, w);
      mma_step_1(acc0, w, xr0 + k0, xr1 + k0);
      mma_step_1(acc1, w, xr2 + k0, xr3 + k0);
    }
    acc[0] = acc0;
    acc[1] = acc1;
    return;
  }
  for (uint t = 0; t < T; ++t) acc[t] = 0.f;
  for (uint k0 = kBegin; k0 < kEnd; k0 += 128) {
    float w[32];
    decode32<TYPE>(wr, k0 / 32 + c, w);
    for (uint t = 0; t < T; ++t) mma_step_1(acc[t], w, xr[t * 2] + k0, xr[t * 2 + 1] + k0);
  }
}

// The lane's position in the simdgroup matrices: it holds elements (fm, fn) and (fm, fn + 1).
inline uint2 mma_lane(uint lane) {
  const uint qid = lane >> 2;
  return uint2((qid & 4) | ((lane >> 1) & 3), ((qid & 2) << 1) | ((lane & 1) << 1));
}

template <uint TYPE, uint T>
kernel void mma(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                uint2 tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
  const uint2 f = mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint row0 = (tg.x * kMmaSimds + simd) * 8;
  if (row0 >= a.N) return;
  const uint row = min(row0 + fm, a.N - 1); // rows past N compute a copy and are not written
  const uint kBegin = a.kSlices ? tg.y * a.kSlices * 128 : 0;
  const uint kEnd = a.kSlices ? min(a.K, kBegin + a.kSlices * 128) : a.K;

  // As the right operand this lane holds (k = fm, vectors fn and fn + 1) of each tile. A vector past
  // the batch reads the last one: a column of the product depends on its own column of X alone, and
  // its outputs are not written.
  device const float *xr[T * 2];
  for (uint i = 0; i < T * 2; ++i)
    xr[i] = X + ulong(min((i >> 1) * 8 + fn + (i & 1), a.batch - 1)) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
  float2 acc[T];
  mma_chain<TYPE, T>(W + ulong(row) * a.rowBytes, xr, kBegin, kEnd, fn, acc);

  // acc[t] holds (row fm, vectors fn and fn + 1) of tile t.
  if (row0 + fm >= a.N) return;
  device float *part = Y + (a.kSlices ? ulong(tg.y) * a.partStride : 0);
  for (uint t = 0; t < T; ++t)
    for (uint e = 0; e < 2; ++e) {
      const uint b = t * 8 + fn + e;
      if (b >= a.batch) continue;
      device float *y = part + ulong(b) * a.yStride + row0 + fm;
      const float v = e ? acc[t].y : acc[t].x;
      if (a.kSlices) {
        *y = v;
      } else {
        const float o = a.accumulate ? *y + v : v;
        *y = a.round ? float(bfloat(o)) : o;
      }
    }
}

// Routed experts grouped by expert (moe_group), on the matrix units: grid y
// is the index of an expert with slots, whose slots go through mma_chain 8
// or 16 at a time, so its weights are decoded once for up to 16 slots and a
// slot's result does not depend on which or how many slots share the expert.
// Slot s multiplies X row s / slotsPerX (or s when xPerSlot) into Y row s,
// rounded to bf16.
template <uint TYPE>
kernel void mma_grouped(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                        device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                        device const uint *groups [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= groups[kGroupActive]) return;
  const uint expert = groups[kGroupActive + 1 + tg.y], first = groups[expert], count = groups[expert + 1] - first;
  device const uint *slots = groups + 257 + first;
  const uint2 f = mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint row0 = (tg.x * kMmaSimds + simd) * 8;
  if (row0 >= a.N) return;
  device const uchar *wr = W + ulong(expert) * a.expertBytes + ulong(min(row0 + fm, a.N - 1)) * a.rowBytes;
  for (uint t0 = 0; t0 < count; t0 += 16) {
    const uint n = min(16u, count - t0);
    device const float *xr[4];
    for (uint i = 0; i < 4; ++i) {
      const uint slot = slots[t0 + min((i >> 1) * 8 + fn + (i & 1), n - 1)];
      xr[i] = X + ulong(a.xPerSlot ? slot : slot / a.slotsPerX) * a.xStride + 32 * (fm >> 1) + 16 * (fm & 1);
    }
    float2 acc[2];
    if (n > 8)
      mma_chain<TYPE, 2>(wr, xr, 0, a.K, fn, acc);
    else
      mma_chain<TYPE, 1>(wr, xr, 0, a.K, fn, acc);
    if (row0 + fm >= a.N) continue;
    for (uint i = 0; i < 4; ++i) {
      const uint j = (i >> 1) * 8 + fn + (i & 1);
      if (j >= n) continue;
      const float v = (i & 1) ? acc[i >> 1].y : acc[i >> 1].x;
      Y[ulong(slots[t0 + j]) * a.yStride + row0 + fm] = float(bfloat(v));
    }
  }
}

// Y[b][n] (+)= the sum over splits s, in order, of P[s][b][n] (P = mma's
// partial sums, rows a.N apart, splits a.partStride apart).
kernel void mma_reduce(device const float *P [[buffer(0)]], device float *Y [[buffer(1)]],
                       constant MatmulArgs &a [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off)
  const uint n = id.x, b = id.y;
  if (n >= a.N || b >= a.batch) return;
  float s = 0.f;
  for (uint i = 0; i < a.splits; ++i) s += P[ulong(i) * a.partStride + ulong(b) * a.N + n];
  device float *y = Y + ulong(b) * a.yStride + n;
  const float o = a.accumulate ? *y + s : s;
  *y = a.round ? float(bfloat(o)) : o;
}

#define INSTANTIATE_MMA(T, NT) \
  template [[host_name("mma_" #T "_" #NT)]] kernel void mma<T, NT>( \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, uint2, uint, uint);
#define INSTANTIATE_GROUPED(T) \
  template [[host_name("mma_grouped_" #T)]] kernel void mma_grouped<T>( \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, device const uint *, uint2, \
      uint, uint);
#define INSTANTIATE(T) INSTANTIATE_MMA(T, 1) INSTANTIATE_MMA(T, 2) INSTANTIATE_GROUPED(T)

INSTANTIATE(GGML_F32)
INSTANTIATE(GGML_BF16)
INSTANTIATE(GGML_Q8_0)
INSTANTIATE(GGML_Q4_K)
INSTANTIATE(GGML_Q5_K)
INSTANTIATE(GGML_Q6_K)
INSTANTIATE(GGML_IQ2_XS)
INSTANTIATE(GGML_IQ2_S)
INSTANTIATE(GGML_IQ3_XXS)
INSTANTIATE(GGML_IQ3_S)
INSTANTIATE(GGML_IQ4_NL)
INSTANTIATE(GGML_IQ4_XS)
