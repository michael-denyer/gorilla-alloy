// Quantized matrix times a few activation vectors: Y[b][n] = sum_k W[n][k] X[b][k].
// W rows are GGUF rows of K elements; X and Y are F32. One simdgroup owns
// kRowsPerSimd groups of rows; within a group, L lanes split a row's 32-value
// sub-blocks and reduce with simd shuffles. Each weight sub-block is decoded
// once and applied to all B vectors, so a verify step of B tokens reads every
// weight once.
#include "quant.h"
#include "../src/kernel_args.h"

constant constexpr uint kRowsPerSimd = 4;

// The vectors of a matmul: `count` X rows and the Y rows they go to.
struct Strided {
  device const float *X;
  device float *Y;
  uint xStride, yStride, count;
  device const float *x(uint b) const { return X + ulong(b) * xStride; }
  device float *y(uint b) const { return Y + ulong(b) * yStride; }
};

template <uint TYPE, uint B, class Rows>
inline void matmul_rows(device const uchar *W, Rows vecs, constant MatmulArgs &a, uint simd, uint lane) {
  // Every B sums a vector's products in the same order, so a row's result
  // does not depend on how many rows share the step.
#pragma clang fp reassociate(off)
  const uint subs = a.K / 32;
  const uint L = min(32u, subs);
  const uint G = 32 / L;
  const uint gi = lane / L, li = lane % L;
  const uint rowStart = simd * kRowsPerSimd * G;
  float acc[kRowsPerSimd][B];
  for (uint r = 0; r < kRowsPerSimd; ++r)
    for (uint b = 0; b < B; ++b) acc[r][b] = 0.f;
  for (uint r = 0; r < kRowsPerSimd; ++r) {
    const uint row = rowStart + r * G + gi;
    if (row >= a.N) break;
    device const uchar *wr = W + ulong(row) * a.rowBytes;
    for (uint sb = li; sb < subs; sb += L) {
      float w[32];
      decode32<TYPE>(wr, sb, w);
      for (uint b = 0; b < B; ++b) {
        if (b >= vecs.count) break;
        device const float4 *x = (device const float4 *)(vecs.x(b) + 32 * sb);
        float s = 0.f;
        for (uint j = 0; j < 8; ++j) {
          const float4 v = x[j];
          s += w[4 * j] * v.x + w[4 * j + 1] * v.y + w[4 * j + 2] * v.z + w[4 * j + 3] * v.w;
        }
        acc[r][b] += s;
      }
    }
  }
  for (uint r = 0; r < kRowsPerSimd; ++r) {
    const uint row = rowStart + r * G + gi;
    for (uint b = 0; b < B; ++b) {
      float v = acc[r][b];
      for (uint off = L / 2; off > 0; off /= 2) v += simd_shuffle_xor(v, off);
      if (li == 0 && row < a.N && b < vecs.count) {
        device float *y = vecs.y(b) + row;
        const float o = a.accumulate ? *y + v : v;
        *y = a.round ? float(bfloat(o)) : o;
      }
    }
  }
}

template <uint TYPE, uint B>
kernel void matmul(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                   device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                   uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  matmul_rows<TYPE, B>(W, Strided{X, Y, a.xStride, a.yStride, a.batch}, a, tg * simds + simd, lane);
}

#define INSTANTIATE_B(T, B) \
  template [[host_name("matmul_" #T "_" #B)]] kernel void matmul<T, B>( \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, uint, uint, uint, uint);
#define INSTANTIATE(T) \
  INSTANTIATE_B(T, 1) INSTANTIATE_B(T, 2) INSTANTIATE_B(T, 4) INSTANTIATE_B(T, 8) INSTANTIATE_B(T, 16)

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
