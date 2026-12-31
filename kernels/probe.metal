// Probes for the bandwidth check and tools/matmul_bench.mm: streaming read,
// the matrix unit's and plain FMA's peak rates, weight decode alone, and the
// word decoders checked against the byte decoders they replaced.
#include <metal_stdlib>
#include "iq_entry.h"
#include "quant.h"
#include "../src/kernel_args.h"
using namespace metal;

// Streaming-read probe: each thread sums a strided slice of a large buffer.
kernel void stream_read(device const float4 *src [[buffer(0)]], device float *dst [[buffer(1)]],
                        constant uint &count [[buffer(2)]], uint tid [[thread_position_in_grid]],
                        uint threads [[threads_per_grid]]) {
  float4 s = 0;
  for (uint i = tid; i < count; i += threads) s += src[i];
  dst[tid] = s.x + s.y + s.z + s.w;
}

// 4 independent chains of `iters` 8x8x8 steps a simdgroup.
kernel void mma_peak(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                     uint gid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
  simdgroup_float8x8 a = make_filled_simdgroup_matrix<float, 8, 8>(1.0001f);
  simdgroup_float8x8 b = make_filled_simdgroup_matrix<float, 8, 8>(0.9999f);
  simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.f), c1 = c0, c2 = c0, c3 = c0;
  for (uint i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    simdgroup_multiply_accumulate(c1, b, a, c1);
    simdgroup_multiply_accumulate(c2, a, a, c2);
    simdgroup_multiply_accumulate(c3, b, b, c3);
  }
  device float *o = out + (gid * 4 + simd) * 256;
  simdgroup_store(c0, o, 8);
  simdgroup_store(c1, o + 64, 8);
  simdgroup_store(c2, o + 128, 8);
  simdgroup_store(c3, o + 192, 8);
}

// 8 independent FMA chains a thread, on values the compiler cannot fold.
kernel void fma_peak(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                     uint id [[thread_position_in_grid]]) {
  const float a = 1.f + float(iters) * 1e-9f, b = float(id & 7) * 1e-3f;
  float c[8];
  for (uint j = 0; j < 8; ++j) c[j] = float(j) + float(id) * 1e-6f;
  for (uint i = 0; i < iters; ++i)
    for (uint j = 0; j < 8; ++j) c[j] = fma(c[j], a, b);
  float s = 0;
  for (uint j = 0; j < 8; ++j) s += c[j];
  out[id] = s;
}

// mma's weight decode without the multiplies: the same lanes decode the same
// sub-blocks of a.N rows of a.K values, summed so the decode is not dropped.
template <uint TYPE>
kernel void decode_probe(device const uchar *W [[buffer(0)]], device float *out [[buffer(1)]],
                         constant MatmulArgs &a [[buffer(2)]], uint gid [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint qid = lane >> 2;
  const uint fm = (qid & 4) | ((lane >> 1) & 3), c = (qid & 2) | (lane & 1);
  const uint row = (gid * 4 + simd) * 8 + fm;
  if (row >= a.N) return;
  device const uchar *wr = W + ulong(row) * a.rowBytes;
  float s = 0;
  for (uint k0 = 0; k0 < a.K; k0 += 128) {
    float w[32];
    decode32<TYPE>(wr, k0 / 32 + c, w);
    for (uint j = 0; j < 32; ++j) s += w[j];
  }
  out[(gid * 4 + simd) * 32 + lane] = s;
}

#define INSTANTIATE_DECODE_(T)                                                                       \
  template [[host_name("decode_probe_" #T)]] kernel void decode_probe<T>(                           \
      device const uchar *, device float *, constant MatmulArgs &, uint, uint, uint);
#define INSTANTIATE_DECODE(T) INSTANTIATE_DECODE_(T) // expands T to its number first
INSTANTIATE_DECODE(GGML_F32)
INSTANTIATE_DECODE(GGML_BF16)
INSTANTIATE_DECODE(GGML_Q8_0)
INSTANTIATE_DECODE(GGML_Q4_K)
INSTANTIATE_DECODE(GGML_Q5_K)
INSTANTIATE_DECODE(GGML_Q6_K)
INSTANTIATE_DECODE(GGML_IQ2_XS)
INSTANTIATE_DECODE(GGML_IQ2_S)
INSTANTIATE_DECODE(GGML_IQ3_XXS)
INSTANTIATE_DECODE(GGML_IQ3_S)
INSTANTIATE_DECODE(GGML_IQ4_NL)
INSTANTIATE_DECODE(GGML_IQ4_XS)

// The byte-at-a-time decoders that quant.h's word decoders replaced, as the
// reference for decode_diff.
template <uint TYPE> inline void decode32_bytes(device const uchar *row, uint sb, thread float *y);

template <> inline void decode32_bytes<GGML_Q5_K>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 176 * (sb / 8);
  const uint ib = sb % 8, g = ib / 2, h = ib % 2;
  uint s, m;
  scale_min_k4(ib, b + 4, s, m);
  const float d = rdh(b) * float(s), mn = rdh(b + 2) * float(m);
  device const uchar *qh = b + 16, *ql = b + 48 + 32 * g;
  const uint u = 1u << ib;
  for (uint l = 0; l < 32; ++l) y[l] = d * float((h ? (ql[l] >> 4) : (ql[l] & 0xF)) + (qh[l] & u ? 16 : 0)) - mn;
}

template <> inline void decode32_bytes<GGML_Q6_K>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 210 * (sb / 8);
  const uint ib = sb % 8, n = ib / 4, q = ib % 4;
  device const uchar *ql = b + 64 * n + (q & 1) * 32, *qh = b + 128 + 32 * n;
  device const char *sc = (device const char *)(b + 192) + 8 * n + 2 * q;
  const float d = rdh(b + 208);
  const uint shift = 2 * q;
  for (uint l = 0; l < 32; ++l) {
    const uint lo = q < 2 ? (ql[l] & 0xF) : (ql[l] >> 4);
    const int v = int(lo | (((qh[l] >> shift) & 3) << 4)) - 32;
    y[l] = d * float(sc[l / 16]) * float(v);
  }
}

// Counts into out[0] the values where decode32 and decode32_bytes differ in
// any bit, over a.N rows of a.K values: one thread a sub-block.
template <uint TYPE>
kernel void decode_diff(device const uchar *W [[buffer(0)]], device atomic_uint *out [[buffer(1)]],
                        constant MatmulArgs &a [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  const uint perRow = a.K / 32, row = id / perRow, sb = id % perRow;
  if (row >= a.N) return;
  device const uchar *wr = W + ulong(row) * a.rowBytes;
  float x[32], r[32];
  decode32<TYPE>(wr, sb, x);
  decode32_bytes<TYPE>(wr, sb, r);
  uint differ = 0;
  for (uint j = 0; j < 32; ++j) differ += as_type<uint>(x[j]) != as_type<uint>(r[j]);
  if (differ) atomic_fetch_add_explicit(out, differ, memory_order_relaxed);
}

#define INSTANTIATE_DIFF_(T)                                                                         \
  template [[host_name("decode_diff_" #T)]] kernel void decode_diff<T>(device const uchar *,         \
                                                                       device atomic_uint *,         \
                                                                       constant MatmulArgs &, uint);
#define INSTANTIATE_DIFF(T) INSTANTIATE_DIFF_(T)
INSTANTIATE_DIFF(GGML_Q5_K)
INSTANTIATE_DIFF(GGML_Q6_K)

// Direct decoder probe for tools/moe_decode_test.mm: covers IqFmtTraits<TYPE>::decodeEntry
// shared by moe_m2d.metal and prefill_moe.metal (not address arithmetic in moe_m2d_walk).
// Grid: (K / 256, N, 1), Group: (32, 1, 1) where tid = jg * 4 + l.
template <uint TYPE>
kernel void moe_m2d_decode_probe(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                 device const uchar *meta [[buffer(2)]], device half *out [[buffer(3)]],
                                 constant uint4 &dims [[buffer(4)]], // x=N, y=K, z=expert, w=0
                                 texture2d<half, access::read> grids [[texture(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  using F = IqFmtTraits<TYPE>;
  const uint N = dims.x, K = dims.y, expert = dims.z;
  const uint u = tg.x, row = tg.y;
  const uint jg = tid >> 2;
  const ushort l = ushort(tid & 3u);
  const uint G = K >> 5, U = K >> 8;
  const uint tilesPerExp = N >> 6;
  const ulong tileIdx = ulong(expert) * tilesPerExp + (row >> 6);
  const uint rowInTile = row & 63u;
  const uint g = u * 8u + jg;
  const typename F::SuperMeta sm = F::loadMeta(meta + (tileIdx * U * kIqTileRows + rowInTile + u * kIqTileRows) * F::MB);
  half4 lo, hi;
  F::decodeEntry(IqGridTexture{grids}, p0 + (tileIdx * G * kIqTileRows + g * kIqTileRows + rowInTile) * F::P0,
                 p1 + (tileIdx * G * kIqTileRows + g * kIqTileRows + rowInTile) * F::P1,
                 sm, jg, l, lo, hi);
  device half *dst = out + ulong(row) * K + ulong(g) * 32u + ulong(l) * 8u;
  dst[0] = lo.x;
  dst[1] = lo.y;
  dst[2] = lo.z;
  dst[3] = lo.w;
  dst[4] = hi.x;
  dst[5] = hi.y;
  dst[6] = hi.z;
  dst[7] = hi.w;
}

#define INST_M2D_DEC_PROBE_(T)                                                                    \
  template [[host_name("moe_m2d_decode_probe_" #T)]] kernel void moe_m2d_decode_probe<T>(         \
      device const uchar *, device const uchar *, device const uchar *, device half *,            \
      constant uint4 &, texture2d<half, access::read>, uint2, uint);
#define INST_M2D_DEC_PROBE(T) INST_M2D_DEC_PROBE_(T)

INST_M2D_DEC_PROBE(GGML_IQ2_XS)
INST_M2D_DEC_PROBE(GGML_IQ2_S)
INST_M2D_DEC_PROBE(GGML_IQ3_XXS)
INST_M2D_DEC_PROBE(GGML_IQ3_S)
