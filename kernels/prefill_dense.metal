// Chunked prefill Metal 4 matmul2d(64, 64, 32) execution_simdgroups<4> dense kernels.
//
// Reuses existing DenseM2d / shared MoeNativePlanes plane-of-64 layouts (zero extra weight RAM).
// Each threadgroup (128 threads = 4 cooperating simdgroups) decodes one 64x32 weight tile into
// 4 KB threadgroup half memory (16 weights/thread) and streams activations directly from device
// memory — hitting ~12-15.8 TMAC/s on M5 Pro (2x faster than single-SG 16x32x16!).
//
// All activation buffers are allocated padded to a multiple of 64 rows; kernels guard stores to r < rows.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "prefill_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

namespace pm2d4 {

constant constexpr float kLog2e = 1.44269504089f;
inline float sigm(float x) { return 1.f / (1.f + fast::exp2(-kLog2e * x)); }
inline float silu(float x) { return x / (1.f + fast::exp2(-kLog2e * x)); }

template <uint TYPE> struct FmtInfo;
template <> struct FmtInfo<GGML_Q8_0>   { static constexpr constant uint P0 = 32u, P1 = 0u, MB = 2u,  MG = 1u, C0 = 8u,  C1 = 0u; };
template <> struct FmtInfo<GGML_IQ4_XS> { static constexpr constant uint P0 = 16u, P1 = 0u, MB = 8u,  MG = 8u, C0 = 4u,  C1 = 0u; };
template <> struct FmtInfo<GGML_Q5_K>   { static constexpr constant uint P0 = 16u, P1 = 4u, MB = 16u, MG = 8u, C0 = 4u,  C1 = 1u; };
template <> struct FmtInfo<GGML_Q6_K>   { static constexpr constant uint P0 = 16u, P1 = 8u, MB = 20u, MG = 8u, C0 = 4u,  C1 = 2u; };
template <> struct FmtInfo<GGML_BF16>   { static constexpr constant uint P0 = 64u, P1 = 0u, MB = 0u,  MG = 1u, C0 = 16u, C1 = 0u; };

template <uint TYPE>
inline void decode_chunk(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg, ushort j,
                         threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi);

template <>
inline void decode_chunk<GGML_Q8_0>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const half d = *(device const half *)(gm + (8u * j) * 2u);
  const uint2 q = *(device const uint2 *)(g0 + (8u * j) * 32u);
  lo = half4(as_type<char4>(q.x)) * d;
  hi = half4(as_type<char4>(q.y)) * d;
}

template <>
inline void decode_chunk<GGML_IQ4_XS>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort jg,
                                      ushort j, threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi) {
  const uint q = *(device const uint *)(g0 + (8u * j) * 16u);
  const uint2 mt = *(device const uint2 *)(gm + (8u * j) * 8u);
  const float d = float(as_type<half>(ushort(mt.x & 0xFFFFu)));
  const uint sh = mt.x >> 16;
  const int ls = int((mt.y >> (4u * jg)) & 0xFu) | int(((sh >> (2u * jg)) & 3u) << 4);
  const float sc = d * float(ls - 32);
  const uchar4 b = as_type<uchar4>(q);
  lo = half4(half2(float2(lut[b.x]) * sc), half2(float2(lut[b.y]) * sc));
  hi = half4(half2(float2(lut[b.z]) * sc), half2(float2(lut[b.w]) * sc));
}

template <>
inline void decode_chunk<GGML_Q5_K>(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const uint w0 = *(device const uint *)(g0 + (8u * j) * 16u);
  const uint b1 = g1[(8u * j) * 4u];
  const uint4 hdr = *(device const uint4 *)(gm + (8u * j) * 16u);
  uint sc, mn;
  if (jg < 4u) {
    const uint sh = 8u * jg;
    sc = (hdr.y >> sh) & 63u;
    mn = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (jg - 4u), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    mn = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const float s = float(as_type<half>(ushort(hdr.x & 0xFFFFu))) * float(sc);
  const float m = -float(as_type<half>(ushort(hdr.x >> 16))) * float(mn);
  const uint sp = (b1 & 0x55u) | ((b1 & 0xAAu) << 15);
  const uint4 q5 = ((uint4(w0) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) |
                   (((uint4(sp) >> uint4(0u, 2u, 4u, 6u)) & 0x00010001u) << 4);
  const float2 c0f = float2(as_type<half2>(q5.x | 0x64006400u) - half2(1024.0h));
  const float2 c1f = float2(as_type<half2>(q5.y | 0x64006400u) - half2(1024.0h));
  const float2 c2f = float2(as_type<half2>(q5.z | 0x64006400u) - half2(1024.0h));
  const float2 c3f = float2(as_type<half2>(q5.w | 0x64006400u) - half2(1024.0h));
  lo = half4(half2(fma(c0f, float2(s), float2(m))), half2(fma(c1f, float2(s), float2(m))));
  hi = half4(half2(fma(c2f, float2(s), float2(m))), half2(fma(c3f, float2(s), float2(m))));
}

template <>
inline void decode_chunk<GGML_Q6_K>(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const uint w0 = *(device const uint *)(g0 + (8u * j) * 16u);
  const uint w1 = *(device const ushort *)(g1 + (8u * j) * 8u);
  device const uchar *mp = gm + (8u * j) * 20u;
  const ushort scPair = *(device const ushort *)(mp + 2u * jg);
  const float d = float(*(device const half *)(mp + 16u));
  const float sLo = d * float(as_type<char>(uchar(scPair & 0xFFu)));
  const float sHi = d * float(as_type<char>(uchar(scPair >> 8)));
  const uint sp = (w1 & 0x3333u) | ((w1 & 0xCCCCu) << 14);
  const uint4 q6 = ((uint4(w0) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) |
                   (((uint4(sp) >> uint4(0u, 4u, 8u, 12u)) & 0x00030003u) << 4);
  const float2 c0f = float2(as_type<half2>(q6.x | 0x64006400u) - half2(1056.0h));
  const float2 c1f = float2(as_type<half2>(q6.y | 0x64006400u) - half2(1056.0h));
  const float2 c2f = float2(as_type<half2>(q6.z | 0x64006400u) - half2(1056.0h));
  const float2 c3f = float2(as_type<half2>(q6.w | 0x64006400u) - half2(1056.0h));
  lo = half4(half2(c0f * sLo), half2(c1f * sLo));
  hi = half4(half2(c2f * sHi), half2(c3f * sHi));
}

template <>
inline void decode_chunk<GGML_BF16>(device const uchar *g0, device const uchar *, device const uchar *, ushort,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const uint4 q = *(device const uint4 *)(g0 + (8u * j) * 64u);
  lo = half4(float4(as_type<bfloat4>(q.xy)));
  hi = half4(float4(as_type<bfloat4>(q.zw)));
}

inline void load_iq4_lut(threadgroup half2 *lut, uint tid) {
  lut[tid] = half2(half(kIQ4NLValues[tid & 15u]), half(kIQ4NLValues[tid >> 4]));
  lut[tid + 128u] = half2(half(kIQ4NLValues[(tid + 128u) & 15u]), half(kIQ4NLValues[(tid + 128u) >> 4]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Cooperatively decode one 64x32 tile (group g of plane ptile) into sW[64*32] (row-major [pr][k]).
// 128 threads: pr = tid >> 1 (0..63), half-chunk h = tid & 1 (chunks {0,1} or {2,3}).
template <uint TYPE>
inline void decode_tile_64x32(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                              uint ptile, uint groups, uint g, uint tid,
                              threadgroup const half2 *lut, threadgroup half *sW) {
  using FI = FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  const uint pr = tid >> 1;
  const uint ch0 = (tid & 1u) * 2u;
  const ulong gBase = ulong(ptile) * groups * 64u + ulong(g) * 64u + pr;
  device const uchar *g0 = p0 + gBase * FI::P0 + ch0 * FI::C0;
  device const uchar *g1 = p1 + gBase * FI::P1 + ch0 * FI::C1;
  device const uchar *gm = meta + (ulong(ptile) * units * 64u + ulong(g / FI::MG) * 64u + pr) * FI::MB;
  const ushort jg = ushort(g & 7u);
  threadgroup half *dst = sW + pr * 32u;
#pragma unroll
  for (ushort jj = 0; jj < 2u; ++jj) {
    const ushort c = ushort(ch0 + jj);
    half4 lo, hi;
    // decode_chunk expects offset pointing to chunk 0 + (8*j)*C -> shift by (jj*C)!
    decode_chunk<TYPE>(g0 + jj * FI::C0, g1 + jj * FI::C1, gm, jg, 0u, lut, lo, hi);
    *(threadgroup half4 *)(dst + c * 4u) = lo;
    *(threadgroup half4 *)(dst + 16u + c * 4u) = hi;
  }
}

// Compute 64 rows x 64 cols using execution_simdgroups<4> matmul2d(64, 64, 32).
// Unless HC_LOW && TYPE == GGML_Q8_0, uses a 16 KB overlaid buffer (sOut overlays sW[2]) and
// ping-pongs decode(g+1) with op.run(g) for higher occupancy and overlapped weight decode.
// Grid: (N / 64, ceil(rows / 64)), Group: (128 = 4 SGs).
template <uint TYPE, bool HC_LOW>
inline void run_64x64(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                      device const bfloat *xBf, device bfloat *Y, uint K, uint rows, uint xStride, uint yStride,
                      uint mBase, uint col0, uint tid, threadgroup const half2 *lut,
                      threadgroup float *sOutBuf) {
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  const array<int, 2> stX{1, int(xStride)};
  const array<int, 2> stW{1, 32};
  device bfloat *xBase = const_cast<device bfloat *>(xBf + ulong(mBase) * xStride);
  threadgroup half *w0 = (threadgroup half *)sOutBuf;
  threadgroup half *w1 = w0 + 64 * 32;
  auto tW0 = tensor(w0, extents<int, 32, 64>(), stW);
  auto tW1 = tensor(w1, extents<int, 32, 64>(), stW);
  auto sampleA = tensor(xBase, extents<int, 32, 64>(), stX);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(tW0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const uint groups = K >> 5;
  const uint ptile = col0 >> 6;
  if constexpr (HC_LOW && TYPE == GGML_Q8_0) {
    uint g = 0;
    for (; g + 1u < groups; g += 2u) {
      decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g, tid, lut, w0);
      decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g + 1u, tid, lut, w1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
      auto a1 = tensor(xBase + (g + 1u) * 32u, extents<int, 32, 64>(), stX);
      op.run(a0, tW0, acc);
      op.run(a1, tW1, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (g < groups) {
      decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g, tid, lut, w0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
      op.run(a0, tW0, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, 0u, tid, lut, w0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g = 0;
    for (; g + 1u < groups; g += 2u) {
      decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g + 1u, tid, lut, w1);
      auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
      op.run(a0, tW0, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (g + 2u < groups) {
        decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g + 2u, tid, lut, w0);
      }
      auto a1 = tensor(xBase + (g + 1u) * 32u, extents<int, 32, 64>(), stX);
      op.run(a1, tW1, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (g < groups) {
      auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
      op.run(a0, tW0, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  auto oT = tensor(sOutBuf, extents<int, 64, 64>(), array<int, 2>{1, 64});
  acc.store(oT);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint nRows = min(64u, rows - mBase);
  for (uint i = tid; i < nRows * 16u; i += 128u) {
    const uint r = i >> 4, c4 = (i & 15u) * 4u;
    const float4 v = *(threadgroup const float4 *)(sOutBuf + r * 64u + c4);
    bfloat4 out;
    if constexpr (HC_LOW) {
      const float4 x = float4(bfloat4(v)) * 0.25f;
      out = bfloat4(bfloat(silu(x.x)), bfloat(silu(x.y)), bfloat(silu(x.z)), bfloat(silu(x.w)));
    } else {
      out = bfloat4(v);
    }
    *(device bfloat4 *)(Y + ulong(mBase + r) * yStride + col0 + c4) = out;
  }
}

} // namespace pm2d4

// Single matrix (DenseM2d or shared MoeNativePlanes).
// Grid: (N / 64, ceil(rows / 64), 1), Group: (128, 1, 1).
template <uint TYPE, bool HC_LOW>
kernel void prefill_dense(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                          device const uchar *meta [[buffer(2)]], device const bfloat *xBf [[buffer(3)]],
                          device bfloat *Y [[buffer(4)]], constant PrefillDenseArgs &a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half2 lut[TYPE == GGML_IQ4_XS ? 256 : 1];
  threadgroup float sOutBuf[64 * 64];
  if constexpr (TYPE == GGML_IQ4_XS) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  pm2d4::run_64x64<TYPE, HC_LOW>(p0, p1, meta, xBf, Y, a.K, a.rows, a.xStride, a.yStride, mBase, tg.x * 64u, tid,
                                 lut, sOutBuf);
}

// Fused 2-matrix projection (qkvGate + betaAlpha). Grid: ((N0 + N1) / 64, ceil(rows / 64)), Group: (128).
template <uint T0, uint T1>
kernel void prefill_dense_pair(device const uchar *p0a [[buffer(0)]], device const uchar *p1a [[buffer(1)]],
                               device const uchar *ma [[buffer(2)]], device bfloat *Y0 [[buffer(3)]],
                               device const uchar *p0b [[buffer(4)]], device const uchar *p1b [[buffer(5)]],
                               device const uchar *mb [[buffer(6)]], device bfloat *Y1 [[buffer(7)]],
                               device const bfloat *xBf [[buffer(8)]], constant PrefillMultiDenseArgs &a [[buffer(9)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr bool needLut = (T0 == GGML_IQ4_XS) || (T1 == GGML_IQ4_XS);
  threadgroup half2 lut[needLut ? 256 : 1];
  threadgroup float sOutBuf[64 * 64];
  if constexpr (needLut) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  const uint tgs0 = a.N[0] >> 6;
  if (tg.x < tgs0) {
    pm2d4::run_64x64<T0, false>(p0a, p1a, ma, xBf, Y0, a.K, a.rows, a.xStride, a.yStride[0], mBase, tg.x * 64u, tid,
                                lut, sOutBuf);
  } else {
    pm2d4::run_64x64<T1, false>(p0b, p1b, mb, xBf, Y1, a.K, a.rows, a.xStride, a.yStride[1], mBase,
                                (tg.x - tgs0) * 64u, tid, lut, sOutBuf);
  }
}

// Fused 3-matrix projection (attn q + k + v). Grid: ((N0 + N1 + N2) / 64, ceil(rows / 64)), Group: (128).
template <uint T0, uint T1, uint T2>
kernel void prefill_dense_triple(device const uchar *p0a [[buffer(0)]], device const uchar *p1a [[buffer(1)]],
                                 device const uchar *ma [[buffer(2)]], device bfloat *Y0 [[buffer(3)]],
                                 device const uchar *p0b [[buffer(4)]], device const uchar *p1b [[buffer(5)]],
                                 device const uchar *mb [[buffer(6)]], device bfloat *Y1 [[buffer(7)]],
                                 device const uchar *p0c [[buffer(8)]], device const uchar *p1c [[buffer(9)]],
                                 device const uchar *mc [[buffer(10)]], device bfloat *Y2 [[buffer(11)]],
                                 device const bfloat *xBf [[buffer(12)]], constant PrefillMultiDenseArgs &a [[buffer(13)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr bool needLut = (T0 == GGML_IQ4_XS) || (T1 == GGML_IQ4_XS) || (T2 == GGML_IQ4_XS);
  threadgroup half2 lut[needLut ? 256 : 1];
  threadgroup float sOutBuf[64 * 64];
  if constexpr (needLut) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  const uint tgs0 = a.N[0] >> 6, tgs1 = a.N[1] >> 6;
  if (tg.x < tgs0) {
    pm2d4::run_64x64<T0, false>(p0a, p1a, ma, xBf, Y0, a.K, a.rows, a.xStride, a.yStride[0], mBase, tg.x * 64u, tid,
                                lut, sOutBuf);
  } else if (tg.x < tgs0 + tgs1) {
    pm2d4::run_64x64<T1, false>(p0b, p1b, mb, xBf, Y1, a.K, a.rows, a.xStride, a.yStride[1], mBase,
                                (tg.x - tgs0) * 64u, tid, lut, sOutBuf);
  } else {
    pm2d4::run_64x64<T2, false>(p0c, p1c, mc, xBf, Y2, a.K, a.rows, a.xStride, a.yStride[2], mBase,
                                (tg.x - tgs0 - tgs1) * 64u, tid, lut, sOutBuf);
  }
}

// K-split HC down projection (K=8192, N=256) + hc_low: 8 SGs split K=8192 over 16x32 tile -> 512 TGs at R=1024!
// Grid: (N / 32, ceil(rows / 16), 1), Group: (256, 1, 1).
template <uint TYPE>
kernel void prefill_hc_down_ksplit(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                   device const uchar *meta [[buffer(2)]], device const bfloat *xBf [[buffer(3)]],
                                   device bfloat *Y [[buffer(4)]], constant PrefillDenseArgs &a [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8][16][32];
  const uint tid = sg * 32u + lane;
  const uint mBase = tg.y * 16u;
  if (mBase >= a.rows) return;
  const uint col0 = tg.x * 32u;
  const ushort2 xy = ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                             ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
  const ushort chunk = xy.x >> 2;
  const uint groups = a.K >> 5;
  const uint ptile = col0 >> 6;
  const uint prow = (col0 & 63u) + xy.y;

  using FI = pm2d4::FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * FI::P0 + chunk * FI::C0;
  device const uchar *c1 = p1 + (ulong(ptile) * groups * 64u + prow) * FI::P1 + chunk * FI::C1;
  device const uchar *cm = meta + (ulong(ptile) * units * 64u + prow) * FI::MB;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  device bfloat *x0 = const_cast<device bfloat *>(xBf + ulong(mBase) * a.xStride);
  const array<int, 2> stContig{1, int(a.xStride)};
  auto sampleA = tensor(x0, extents<int, 16, 16>(), stContig);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc[e] = 0.0f;

  const ushort jg = ushort(sg & 7u);
  for (uint g = sg; g < groups; g += 8u) {
    device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
    for (ushort j = 0; j < 4u; ++j) {
      half4 lo, hi;
      pm2d4::decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
    }
    auto a0 = tensor(x0 + g * 32u, extents<int, 16, 16>(), stContig);
    auto a1 = tensor(x0 + g * 32u + 16u, extents<int, 16, 16>(), stContig);
    op.run(a0, r0, acc);
    op.run(a1, r1, acc);
  }
#pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    parts[sg][xy.y][xy.x + i] = float(acc[i]);
    parts[sg][xy.y][xy.x + 16u + i] = float(acc[8u + i]);
    parts[sg][xy.y + 8u][xy.x + i] = float(acc[4u + i]);
    parts[sg][xy.y + 8u][xy.x + 16u + i] = float(acc[12u + i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint o = 0; o < 2u; ++o) {
    const uint idx = tid + o * 256u;
    const uint r = idx >> 5, col = idx & 31u;
    if (mBase + r >= a.rows) continue;
    float sum = 0.0f;
    for (uint s = 0; s < 8u; ++s) sum += parts[s][r][col];
    const float x = float(bfloat(sum)) * 0.25f;
    Y[ulong(mBase + r) * a.yStride + col0 + col] = bfloat(pm2d4::silu(x));
  }
}

// K-split HC down projection (K=8192, N=256) + hc_low, 2x16 = 32 rows/TG (halves weight reads vs 16-row ksplit!).
// Grid: (N / 32, ceil(rows / 32), 1), Group: (256, 1, 1).
template <uint TYPE>
kernel void prefill_hc_down_ksplit_m2(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                      device const uchar *meta [[buffer(2)]], device const bfloat *xBf [[buffer(3)]],
                                      device bfloat *Y [[buffer(4)]], constant PrefillDenseArgs &a [[buffer(5)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8][16][32];
  const uint tid = sg * 32u + lane;
  const uint mBase = tg.y * 32u;
  if (mBase >= a.rows) return;
  const uint col0 = tg.x * 32u;
  const ushort2 xy = ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                             ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
  const ushort chunk = xy.x >> 2;
  const uint groups = a.K >> 5;
  const uint ptile = col0 >> 6;
  const uint prow = (col0 & 63u) + xy.y;

  using FI = pm2d4::FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * FI::P0 + chunk * FI::C0;
  device const uchar *c1 = p1 + (ulong(ptile) * groups * 64u + prow) * FI::P1 + chunk * FI::C1;
  device const uchar *cm = meta + (ulong(ptile) * units * 64u + prow) * FI::MB;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  device bfloat *x0 = const_cast<device bfloat *>(xBf + ulong(mBase) * a.xStride);
  device bfloat *x1 = const_cast<device bfloat *>(xBf + ulong(mBase + 16u) * a.xStride);
  const array<int, 2> stContig{1, int(a.xStride)};
  auto sampleA = tensor(x0, extents<int, 16, 16>(), stContig);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc0[e] = 0.0f, acc1[e] = 0.0f;
  const bool hasM1 = mBase + 16u < a.rows;

  const ushort jg = ushort(sg & 7u);
  for (uint g = sg; g < groups; g += 8u) {
    device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
    for (ushort j = 0; j < 4u; ++j) {
      half4 lo, hi;
      pm2d4::decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
    }
    auto a0 = tensor(x0 + g * 32u, extents<int, 16, 16>(), stContig);
    auto a1 = tensor(x0 + g * 32u + 16u, extents<int, 16, 16>(), stContig);
    op.run(a0, r0, acc0);
    op.run(a1, r1, acc0);
    if (hasM1) {
      auto b0 = tensor(x1 + g * 32u, extents<int, 16, 16>(), stContig);
      auto b1 = tensor(x1 + g * 32u + 16u, extents<int, 16, 16>(), stContig);
      op.run(b0, r0, acc1);
      op.run(b1, r1, acc1);
    }
  }
  const auto reduceOut = [&](uint mb, thread const decltype(acc0) &ac) {
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      parts[sg][xy.y][xy.x + i] = float(ac[i]);
      parts[sg][xy.y][xy.x + 16u + i] = float(ac[8u + i]);
      parts[sg][xy.y + 8u][xy.x + i] = float(ac[4u + i]);
      parts[sg][xy.y + 8u][xy.x + 16u + i] = float(ac[12u + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint o = 0; o < 2u; ++o) {
      const uint idx = tid + o * 256u;
      const uint r = idx >> 5, col = idx & 31u;
      if (mb + r >= a.rows) continue;
      float sum = 0.0f;
      for (uint s = 0; s < 8u; ++s) sum += parts[s][r][col];
      const float x = float(bfloat(sum)) * 0.25f;
      Y[ulong(mb + r) * a.yStride + col0 + col] = bfloat(pm2d4::silu(x));
    }
  };
  reduceOut(mBase, acc0);
  if (hasM1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reduceOut(mBase + 16u, acc1);
  }
}

// K-split HC down projection (K=8192, N=256) reading nBf ONCE across all 256 cols (8 SGs x 32 cols/SG, no sX!).
// Fused last-TG atomic reduction writes lowBf directly (eliminates reduce kernel launch & partial DRAM flush).
// Grid: (kSplit, ceil(rows / 16), 1), Group: (256, 1, 1).
template <uint TYPE>
kernel void prefill_hc_down_n256_ks(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                    device const uchar *meta [[buffer(2)]], device const bfloat *xBf [[buffer(3)]],
                                    device coherent(device) float *partial [[buffer(4)]], device atomic_uint *done [[buffer(5)]],
                                    device bfloat *Y [[buffer(6)]], constant PrefillDenseArgs &a [[buffer(7)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint isLast[1];
  const uint tid = sg * 32u + lane;
  const uint mBase = tg.y * 16u;
  if (mBase >= a.rows) return;
  const uint col0 = sg * 32u;
  const ushort2 xy = ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                             ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
  const ushort chunk = xy.x >> 2;
  const uint groups = a.K >> 5;
  const uint gPer = groups / a.kSplit;
  const uint gStart = tg.x * gPer;
  const uint gEnd = (tg.x + 1u == a.kSplit) ? groups : (gStart + gPer);
  const uint ptile = col0 >> 6;
  const uint prow = (col0 & 63u) + xy.y;

  using FI = pm2d4::FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * FI::P0 + chunk * FI::C0;
  device const uchar *c1 = p1 + (ulong(ptile) * groups * 64u + prow) * FI::P1 + chunk * FI::C1;
  device const uchar *cm = meta + (ulong(ptile) * units * 64u + prow) * FI::MB;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  device bfloat *x0 = const_cast<device bfloat *>(xBf + ulong(mBase) * a.xStride);
  const array<int, 2> stX{1, int(a.xStride)};
  auto sampleA = tensor(x0, extents<int, 16, 16>(), stX);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc[e] = 0.0f;

  for (uint g = gStart; g < gEnd; ++g) {
    device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
    const ushort jg = ushort(g & 7u);
#pragma unroll
    for (ushort j = 0; j < 4u; ++j) {
      half4 lo, hi;
      pm2d4::decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
    }
    auto a0 = tensor(x0 + g * 32u, extents<int, 16, 16>(), stX);
    auto a1 = tensor(x0 + g * 32u + 16u, extents<int, 16, 16>(), stX);
    op.run(a0, r0, acc);
    op.run(a1, r1, acc);
  }
  const uint nRows = min(16u, a.rows - mBase);
  device coherent(device) float *tilePart = partial + ulong(tg.y) * a.kSplit * 16u * 256u;
  device coherent(device) float *myPart = tilePart + ulong(tg.x) * 16u * 256u + col0 + xy.x;
  if (uint(xy.y) < nRows) {
    *(device coherent(device) float4 *)(myPart + ulong(xy.y) * 256u) = float4(acc[0], acc[1], acc[2], acc[3]);
    *(device coherent(device) float4 *)(myPart + ulong(xy.y) * 256u + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
  }
  if (uint(xy.y) + 8u < nRows) {
    *(device coherent(device) float4 *)(myPart + ulong(xy.y + 8u) * 256u) = float4(acc[4], acc[5], acc[6], acc[7]);
    *(device coherent(device) float4 *)(myPart + ulong(xy.y + 8u) * 256u + 16u) =
        float4(acc[12], acc[13], acc[14], acc[15]);
  }
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint prev = atomic_fetch_add_explicit(done + tg.y, 1u, memory_order_relaxed);
    isLast[0] = (prev + 1u == a.kSplit) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!isLast[0]) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  for (uint idx = tid; idx < nRows * 64u; idx += 256u) {
    const uint r = idx >> 6, c4 = idx & 63u;
    float4 sum = float4(0.0f);
    for (uint k = 0; k < a.kSplit; ++k)
      sum += *(device coherent(device) const float4 *)(tilePart + ulong(k) * 16u * 256u + ulong(r) * 256u + c4 * 4u);
    const float4 x = float4(bfloat4(sum)) * 0.25f;
    *(device bfloat4 *)(Y + ulong(mBase + r) * a.yStride + c4 * 4u) =
        bfloat4(bfloat(pm2d4::silu(x.x)), bfloat(pm2d4::silu(x.y)),
                bfloat(pm2d4::silu(x.z)), bfloat(pm2d4::silu(x.w)));
  }
  if (tid == 0u) atomic_store_explicit(done + tg.y, 0u, memory_order_relaxed);
}

// ---- Single-SG execution_simdgroup matmul2d(16, 32, 16) kernels (zero TG memory, zero barriers). ----
namespace psg {

inline ushort2 lane_quad(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                 ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

template <uint TYPE> struct SgFmt;

template <> struct SgFmt<GGML_Q8_0> {
  static constexpr constant uint P0 = 32u, P1 = 0u, MB = 2u, MG = 1u, C0 = 8u, C1 = 0u;
  struct Meta { uint unused; };
  static inline Meta loadMeta(device const uchar *) { return {0u}; }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *gm, Meta,
                            ushort, ushort, thread half4 &lo, thread half4 &hi) {
    const half d = *(device const half *)gm;
    const uint2 q = *(device const uint2 *)(g0);
    lo = half4(as_type<char4>(q.x)) * d;
    hi = half4(as_type<char4>(q.y)) * d;
  }
};

template <> struct SgFmt<GGML_BF16> {
  static constexpr constant uint P0 = 64u, P1 = 0u, MB = 0u, MG = 1u, C0 = 16u, C1 = 0u;
  struct Meta { uint unused; };
  static inline Meta loadMeta(device const uchar *) { return {0u}; }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *, Meta,
                            ushort, ushort, thread half4 &lo, thread half4 &hi) {
    const uint4 q = *(device const uint4 *)g0;
    lo = half4(float4(as_type<bfloat4>(q.xy)));
    hi = half4(float4(as_type<bfloat4>(q.zw)));
  }
};

template <> struct SgFmt<GGML_IQ4_XS> {
  static constexpr constant uint P0 = 16u, P1 = 0u, MB = 8u, MG = 8u, C0 = 4u, C1 = 0u;
  struct Meta { float d; uint sh; uint sl; };
  static inline Meta loadMeta(device const uchar *gm) {
    const uint2 mt = *(device const uint2 *)gm;
    return {float(as_type<half>(ushort(mt.x & 0xFFFFu))), mt.x >> 16, mt.y};
  }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *, Meta m,
                            ushort jg, ushort, thread half4 &lo, thread half4 &hi) {
    const int ls = int((m.sl >> (4u * jg)) & 0xFu) | int(((m.sh >> (2u * jg)) & 3u) << 4);
    const float sc = m.d * float(ls - 32);
    const uchar4 b = as_type<uchar4>(*(device const uint *)g0);
    lo = half4(float4(float(kIQ4NLValues[b.x & 15u]), float(kIQ4NLValues[b.x >> 4]),
                      float(kIQ4NLValues[b.y & 15u]), float(kIQ4NLValues[b.y >> 4])) * sc);
    hi = half4(float4(float(kIQ4NLValues[b.z & 15u]), float(kIQ4NLValues[b.z >> 4]),
                      float(kIQ4NLValues[b.w & 15u]), float(kIQ4NLValues[b.w >> 4])) * sc);
  }
};

template <> struct SgFmt<GGML_Q5_K> {
  static constexpr constant uint P0 = 16u, P1 = 4u, MB = 16u, MG = 8u, C0 = 4u, C1 = 1u;
  struct Meta { uint4 hdr; };
  static inline Meta loadMeta(device const uchar *gm) { return {*(device const uint4 *)gm}; }
  static inline void decode(device const uchar *g0, device const uchar *g1, device const uchar *, Meta m,
                            ushort jg, ushort, thread half4 &lo, thread half4 &hi) {
    uint sc, mn;
    if (jg < 4u) {
      const uint sh = 8u * jg;
      sc = (m.hdr.y >> sh) & 63u;
      mn = (m.hdr.z >> sh) & 63u;
    } else {
      const uint sh = 8u * (jg - 4u), w = m.hdr.w >> sh;
      sc = (w & 0xFu) | (((m.hdr.y >> sh) >> 6) & 3u) << 4;
      mn = ((w >> 4) & 0xFu) | (((m.hdr.z >> sh) >> 6) & 3u) << 4;
    }
    const float s = float(as_type<half>(ushort(m.hdr.x & 0xFFFFu))) * float(sc);
    const float off = -float(as_type<half>(ushort(m.hdr.x >> 16))) * float(mn);
    const uint w0 = *(device const uint *)g0;
    const uint b1 = g1[0];
    const uint sp = (b1 & 0x55u) | ((b1 & 0xAAu) << 15);
    const uint4 q5 = ((uint4(w0) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) |
                     (((uint4(sp) >> uint4(0u, 2u, 4u, 6u)) & 0x00010001u) << 4);
    const float2 c0f = float2(as_type<half2>(q5.x | 0x64006400u) - half2(1024.0h));
    const float2 c1f = float2(as_type<half2>(q5.y | 0x64006400u) - half2(1024.0h));
    const float2 c2f = float2(as_type<half2>(q5.z | 0x64006400u) - half2(1024.0h));
    const float2 c3f = float2(as_type<half2>(q5.w | 0x64006400u) - half2(1024.0h));
    lo = half4(half2(fma(c0f, float2(s), float2(off))), half2(fma(c1f, float2(s), float2(off))));
    hi = half4(half2(fma(c2f, float2(s), float2(off))), half2(fma(c3f, float2(s), float2(off))));
  }
};

template <> struct SgFmt<GGML_Q6_K> {
  static constexpr constant uint P0 = 16u, P1 = 8u, MB = 20u, MG = 8u, C0 = 4u, C1 = 2u;
  struct Meta { uint4 sc; float d; };
  static inline Meta loadMeta(device const uchar *gm) {
    return {uint4(*(device const packed_uint4 *)gm), float(*(device const half *)(gm + 16u))};
  }
  static inline void decode(device const uchar *g0, device const uchar *g1, device const uchar *, Meta m,
                            ushort jg, ushort, thread half4 &lo, thread half4 &hi) {
    const uint w = (jg < 2u) ? m.sc.x : (jg < 4u) ? m.sc.y : (jg < 6u) ? m.sc.z : m.sc.w;
    const uint pair = w >> (16u * (jg & 1u));
    const float sLo = m.d * float(as_type<char>(uchar(pair & 0xFFu)));
    const float sHi = m.d * float(as_type<char>(uchar((pair >> 8) & 0xFFu)));
    const uint w0 = *(device const uint *)g0;
    const uint w1 = *(device const ushort *)g1;
    const uint sp = (w1 & 0x3333u) | ((w1 & 0xCCCCu) << 14);
    const uint4 q6 = ((uint4(w0) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) |
                     (((uint4(sp) >> uint4(0u, 4u, 8u, 12u)) & 0x00030003u) << 4);
    const float2 c0f = float2(as_type<half2>(q6.x | 0x64006400u) - half2(1056.0h));
    const float2 c1f = float2(as_type<half2>(q6.y | 0x64006400u) - half2(1056.0h));
    const float2 c2f = float2(as_type<half2>(q6.z | 0x64006400u) - half2(1056.0h));
    const float2 c3f = float2(as_type<half2>(q6.w | 0x64006400u) - half2(1056.0h));
    lo = half4(half2(c0f * sLo), half2(c1f * sLo));
    hi = half4(half2(c2f * sHi), half2(c3f * sHi));
  }
};

template <uint TYPE>
inline void run_sg2(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                    device const bfloat *xBf, device bfloat *Y, uint K, uint rows, uint xStride, uint yStride,
                    uint mBase, uint col0, uint lane) {
  if (mBase >= rows) return;
  using F = SgFmt<TYPE>;
  const ushort2 xy = lane_quad(ushort(lane));
  const ushort c = xy.x >> 2;
  const uint groups = K >> 5, units = groups / F::MG, ptile = col0 >> 6;
  const uint prow = (col0 & 63u) + xy.y;
  device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * F::P0 + c * F::C0;
  device const uchar *c1 = p1 + (ulong(ptile) * groups * 64u + prow) * F::P1 + c * F::C1;
  device const uchar *cm = meta + (ulong(ptile) * units * 64u + prow) * F::MB;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  const array<int, 2> stX{1, int(xStride)};
  device bfloat *xb0 = const_cast<device bfloat *>(xBf + ulong(mBase) * xStride);
  device bfloat *xb1 = const_cast<device bfloat *>(xBf + ulong(mBase + 16u) * xStride);
  auto sampleA = tensor(xb0, extents<int, 16, 16>(), stX);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc0[e] = 0.f, acc1[e] = 0.f;
  const bool m1 = mBase + 16u < rows;

  if constexpr (F::MG == 8u) {
    for (uint u = 0; u < units; ++u) {
      device const uchar *um = cm + ulong(u) * 64u * F::MB;
      typename F::Meta sm[4];
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) sm[j] = F::loadMeta(um + 8u * j * F::MB);
      for (uint jg = 0; jg < 8u; ++jg) {
        const uint g = u * 8u + jg;
        device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
        device const uchar *g1 = c1 + ulong(g) * 64u * F::P1;
#pragma unroll
        for (ushort j = 0; j < 4u; ++j) {
          half4 lo, hi;
          F::decode(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, nullptr, sm[j], ushort(jg), c, lo, hi);
#pragma unroll
          for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
        }
        auto a0 = tensor(xb0 + g * 32u, extents<int, 16, 16>(), stX);
        auto b0 = tensor(xb0 + g * 32u + 16u, extents<int, 16, 16>(), stX);
        op.run(a0, r0, acc0);
        op.run(b0, r1, acc0);
        if (m1) {
          auto a1 = tensor(xb1 + g * 32u, extents<int, 16, 16>(), stX);
          auto b1 = tensor(xb1 + g * 32u + 16u, extents<int, 16, 16>(), stX);
          op.run(a1, r0, acc1);
          op.run(b1, r1, acc1);
        }
      }
    }
  } else {
    typename F::Meta dummy{0u};
    for (uint g = 0; g < groups; ++g) {
      device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
      device const uchar *gm = cm + ulong(g) * 64u * F::MB;
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) {
        half4 lo, hi;
        F::decode(g0 + 8u * j * F::P0, nullptr, gm + 8u * j * F::MB, dummy, 0u, c, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
      }
      auto a0 = tensor(xb0 + g * 32u, extents<int, 16, 16>(), stX);
      auto b0 = tensor(xb0 + g * 32u + 16u, extents<int, 16, 16>(), stX);
      op.run(a0, r0, acc0);
      op.run(b0, r1, acc0);
      if (m1) {
        auto a1 = tensor(xb1 + g * 32u, extents<int, 16, 16>(), stX);
        auto b1 = tensor(xb1 + g * 32u + 16u, extents<int, 16, 16>(), stX);
        op.run(a1, r0, acc1);
        op.run(b1, r1, acc1);
      }
    }
  }
  const auto st = [&](uint rb, thread const decltype(acc0) &ac) {
    if (rb + xy.y < rows) {
      device bfloat *d = Y + ulong(rb + xy.y) * yStride + col0 + xy.x;
      *(device bfloat4 *)d = bfloat4(bfloat(ac[0]), bfloat(ac[1]), bfloat(ac[2]), bfloat(ac[3]));
      *(device bfloat4 *)(d + 16u) = bfloat4(bfloat(ac[8]), bfloat(ac[9]), bfloat(ac[10]), bfloat(ac[11]));
    }
    if (rb + xy.y + 8u < rows) {
      device bfloat *d = Y + ulong(rb + xy.y + 8u) * yStride + col0 + xy.x;
      *(device bfloat4 *)d = bfloat4(bfloat(ac[4]), bfloat(ac[5]), bfloat(ac[6]), bfloat(ac[7]));
      *(device bfloat4 *)(d + 16u) = bfloat4(bfloat(ac[12]), bfloat(ac[13]), bfloat(ac[14]), bfloat(ac[15]));
    }
  };
  st(mBase, acc0);
  if (m1) st(mBase + 16u, acc1);
}

} // namespace psg

// Grid: (N / 32, ceil(rows / 32)), Group: (32).
template <uint TYPE>
kernel void prefill_dense_sg2(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                              device const uchar *meta [[buffer(2)]], device const bfloat *xBf [[buffer(3)]],
                              device bfloat *Y [[buffer(4)]], constant PrefillDenseArgs &a [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  psg::run_sg2<TYPE>(p0, p1, meta, xBf, Y, a.K, a.rows, a.xStride, a.yStride, tg.y * 32u, tg.x * 32u, lane);
}

// Grid: ((N0 + N1) / 32, ceil(rows / 32)), Group: (32).
template <uint T0, uint T1>
kernel void prefill_dense_pair_sg2(device const uchar *p0a [[buffer(0)]], device const uchar *p1a [[buffer(1)]],
                                   device const uchar *ma [[buffer(2)]], device bfloat *Y0 [[buffer(3)]],
                                   device const uchar *p0b [[buffer(4)]], device const uchar *p1b [[buffer(5)]],
                                   device const uchar *mb [[buffer(6)]], device bfloat *Y1 [[buffer(7)]],
                                   device const bfloat *xBf [[buffer(8)]], constant PrefillMultiDenseArgs &a [[buffer(9)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint tgs0 = a.N[0] >> 5;
  if (tg.x < tgs0)
    psg::run_sg2<T0>(p0a, p1a, ma, xBf, Y0, a.K, a.rows, a.xStride, a.yStride[0], tg.y * 32u, tg.x * 32u, lane);
  else
    psg::run_sg2<T1>(p0b, p1b, mb, xBf, Y1, a.K, a.rows, a.xStride, a.yStride[1], tg.y * 32u, (tg.x - tgs0) * 32u, lane);
}

// Grid: ((N0 + N1 + N2) / 32, ceil(rows / 32)), Group: (32).
template <uint T0, uint T1, uint T2>
kernel void prefill_dense_triple_sg2(device const uchar *p0a [[buffer(0)]], device const uchar *p1a [[buffer(1)]],
                                     device const uchar *ma [[buffer(2)]], device bfloat *Y0 [[buffer(3)]],
                                     device const uchar *p0b [[buffer(4)]], device const uchar *p1b [[buffer(5)]],
                                     device const uchar *mb [[buffer(6)]], device bfloat *Y1 [[buffer(7)]],
                                     device const uchar *p0c [[buffer(8)]], device const uchar *p1c [[buffer(9)]],
                                     device const uchar *mc [[buffer(10)]], device bfloat *Y2 [[buffer(11)]],
                                     device const bfloat *xBf [[buffer(12)]], constant PrefillMultiDenseArgs &a [[buffer(13)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint tgs0 = a.N[0] >> 5, tgs1 = a.N[1] >> 5;
  if (tg.x < tgs0)
    psg::run_sg2<T0>(p0a, p1a, ma, xBf, Y0, a.K, a.rows, a.xStride, a.yStride[0], tg.y * 32u, tg.x * 32u, lane);
  else if (tg.x < tgs0 + tgs1)
    psg::run_sg2<T1>(p0b, p1b, mb, xBf, Y1, a.K, a.rows, a.xStride, a.yStride[1], tg.y * 32u, (tg.x - tgs0) * 32u, lane);
  else
    psg::run_sg2<T2>(p0c, p1c, mc, xBf, Y2, a.K, a.rows, a.xStride, a.yStride[2], tg.y * 32u,
                     (tg.x - tgs0 - tgs1) * 32u, lane);
}

// Split Gate/Up + SiLU (2 SGs/TG: sg 0 = gate, sg 1 = up) — eliminates register spill of fused 4-SG/1-SG!
// Grid: (512 / 32, ceil(rows / (TWO ? 32 : 16))), Group: (64 = 2 SGs).
template <uint TG, uint TU, bool TWO>
kernel void prefill_shared_gu_silu_sep(device const uchar *gp0 [[buffer(0)]], device const uchar *gp1 [[buffer(1)]],
                                       device const uchar *gm [[buffer(2)]], device const uchar *up0 [[buffer(3)]],
                                       device const uchar *up1 [[buffer(4)]], device const uchar *um [[buffer(5)]],
                                       device const bfloat *xBf [[buffer(6)]], device bfloat *actBf [[buffer(7)]],
                                       constant PrefillDenseArgs &a [[buffer(8)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tgGate[TWO ? 32 : 16][32];
  const uint mBase = tg.y * (TWO ? 32u : 16u);
  if (mBase >= a.rows) return;
  const uint col0 = tg.x * 32u;
  const ushort2 xy = psg::lane_quad(ushort(lane));
  const ushort c = xy.x >> 2;
  const uint groups = a.K >> 5, ptile = col0 >> 6;
  const uint prow = (col0 & 63u) + xy.y;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  const array<int, 2> stX{1, int(a.xStride)};
  device bfloat *xb0 = const_cast<device bfloat *>(xBf + ulong(mBase) * a.xStride);
  device bfloat *xb1 = const_cast<device bfloat *>(xBf + ulong(mBase + 16u) * a.xStride);
  auto sampleA = tensor(xb0, extents<int, 16, 16>(), stX);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    acc0[e] = 0.f;
    if constexpr (TWO) acc1[e] = 0.f;
  }
  const bool m1 = TWO && (mBase + 16u < a.rows);

  const auto runMat = [&](auto tag, device const uchar *p0, device const uchar *p1, device const uchar *pm) {
    using F = decltype(tag);
    static_assert(F::MG == 8u, "prefill_shared_gu_silu_sep requires MG == 8");
    const uint units = groups / F::MG;
    device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * F::P0 + c * F::C0;
    device const uchar *c1 = p1 + (ulong(ptile) * groups * 64u + prow) * F::P1 + c * F::C1;
    device const uchar *cm = pm + (ulong(ptile) * units * 64u + prow) * F::MB;
    for (uint u = 0; u < units; ++u) {
      device const uchar *um2 = cm + ulong(u) * 64u * F::MB;
      typename F::Meta sm[4];
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) sm[j] = F::loadMeta(um2 + 8u * j * F::MB);
      for (uint jg = 0; jg < 8u; ++jg) {
        const uint g = u * 8u + jg;
        device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
        device const uchar *g1 = c1 + ulong(g) * 64u * F::P1;
#pragma unroll
        for (ushort j = 0; j < 4u; ++j) {
          half4 lo, hi;
          F::decode(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, nullptr, sm[j], ushort(jg), c, lo, hi);
#pragma unroll
          for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
        }
        auto a0 = tensor(xb0 + g * 32u, extents<int, 16, 16>(), stX);
        auto b0 = tensor(xb0 + g * 32u + 16u, extents<int, 16, 16>(), stX);
        op.run(a0, r0, acc0);
        op.run(b0, r1, acc0);
        if constexpr (TWO) {
          if (m1) {
            auto a1 = tensor(xb1 + g * 32u, extents<int, 16, 16>(), stX);
            auto b1 = tensor(xb1 + g * 32u + 16u, extents<int, 16, 16>(), stX);
            op.run(a1, r0, acc1);
            op.run(b1, r1, acc1);
          }
        }
      }
    }
  };
  if (sg == 0u) runMat(psg::SgFmt<TG>{}, gp0, gp1, gm);
  else          runMat(psg::SgFmt<TU>{}, up0, up1, um);

  const auto stG = [&](uint rOff, thread const decltype(acc0) &ac) {
    if (mBase + rOff + xy.y < a.rows) {
      *(threadgroup bfloat4 *)(&tgGate[rOff + xy.y][xy.x]) =
          bfloat4(bfloat(ac[0]), bfloat(ac[1]), bfloat(ac[2]), bfloat(ac[3]));
      *(threadgroup bfloat4 *)(&tgGate[rOff + xy.y][xy.x + 16u]) =
          bfloat4(bfloat(ac[8]), bfloat(ac[9]), bfloat(ac[10]), bfloat(ac[11]));
    }
    if (mBase + rOff + xy.y + 8u < a.rows) {
      *(threadgroup bfloat4 *)(&tgGate[rOff + xy.y + 8u][xy.x]) =
          bfloat4(bfloat(ac[4]), bfloat(ac[5]), bfloat(ac[6]), bfloat(ac[7]));
      *(threadgroup bfloat4 *)(&tgGate[rOff + xy.y + 8u][xy.x + 16u]) =
          bfloat4(bfloat(ac[12]), bfloat(ac[13]), bfloat(ac[14]), bfloat(ac[15]));
    }
  };
  if (sg == 0u) {
    stG(0u, acc0);
    if constexpr (TWO) if (m1) stG(16u, acc1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto wr = [&](uint rOff, thread const decltype(acc0) &ac) {
    const uint r0 = rOff + xy.y, r1 = r0 + 8u;
    if (mBase + r0 < a.rows) {
      const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[r0][xy.x]);
      const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[r0][xy.x + 16u]);
      device bfloat *d = actBf + ulong(mBase + r0) * a.yStride + col0 + xy.x;
      *(device bfloat4 *)d =
          bfloat4(bfloat(pm2d4::silu(float(ga.x)) * float(bfloat(ac[0]))),
                  bfloat(pm2d4::silu(float(ga.y)) * float(bfloat(ac[1]))),
                  bfloat(pm2d4::silu(float(ga.z)) * float(bfloat(ac[2]))),
                  bfloat(pm2d4::silu(float(ga.w)) * float(bfloat(ac[3]))));
      *(device bfloat4 *)(d + 16u) =
          bfloat4(bfloat(pm2d4::silu(float(gb.x)) * float(bfloat(ac[8]))),
                  bfloat(pm2d4::silu(float(gb.y)) * float(bfloat(ac[9]))),
                  bfloat(pm2d4::silu(float(gb.z)) * float(bfloat(ac[10]))),
                  bfloat(pm2d4::silu(float(gb.w)) * float(bfloat(ac[11]))));
    }
    if (mBase + r1 < a.rows) {
      const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[r1][xy.x]);
      const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[r1][xy.x + 16u]);
      device bfloat *d = actBf + ulong(mBase + r1) * a.yStride + col0 + xy.x;
      *(device bfloat4 *)d =
          bfloat4(bfloat(pm2d4::silu(float(ga.x)) * float(bfloat(ac[4]))),
                  bfloat(pm2d4::silu(float(ga.y)) * float(bfloat(ac[5]))),
                  bfloat(pm2d4::silu(float(ga.z)) * float(bfloat(ac[6]))),
                  bfloat(pm2d4::silu(float(ga.w)) * float(bfloat(ac[7]))));
      *(device bfloat4 *)(d + 16u) =
          bfloat4(bfloat(pm2d4::silu(float(gb.x)) * float(bfloat(ac[12]))),
                  bfloat(pm2d4::silu(float(gb.y)) * float(bfloat(ac[13]))),
                  bfloat(pm2d4::silu(float(gb.z)) * float(bfloat(ac[14]))),
                  bfloat(pm2d4::silu(float(gb.w)) * float(bfloat(ac[15]))));
    }
  };
  if (sg == 1u) {
    wr(0u, acc0);
    if constexpr (TWO) if (m1) wr(16u, acc1);
  }
}

// Fused HC up projection (K=256, N=8192) + mix, single-SG (zero TG mem, zero barriers).
// TWO=false: 16x32, grid (2048/32, ceil(rows/16)). TWO=true: 32x32, grid (2048/32, ceil(rows/32)), halves weight reads.
template <uint TYPE, bool TWO>
kernel void prefill_hc_up_mix_sg(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                 device const uchar *meta [[buffer(2)]], device const bfloat *lowBf [[buffer(3)]],
                                 device const bfloat *nBf [[buffer(4)]], device bfloat *xBf [[buffer(5)]],
                                 constant PrefillDenseArgs &a [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint mBase = tg.y * (TWO ? 32u : 16u);
  if (mBase >= a.rows) return;
  using F = psg::SgFmt<TYPE>;
  static_assert(F::MG == 1u, "prefill_hc_up_mix_sg requires MG == 1");
  const uint d0 = tg.x * 32u;
  const ushort2 xy = psg::lane_quad(ushort(lane));
  const ushort c = xy.x >> 2;
  constexpr uint groups = 8u;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  const array<int, 2> stX{1, 256};
  device bfloat *xb0 = const_cast<device bfloat *>(lowBf + ulong(mBase) * 256u);
  device bfloat *xb1 = const_cast<device bfloat *>(lowBf + ulong(mBase + 16u) * 256u);
  auto sampleA = tensor(xb0, extents<int, 16, 16>(), stX);
  float mix0[16], mix1[16];
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    mix0[e] = 0.f;
    if constexpr (TWO) mix1[e] = 0.f;
  }
  const bool hasM1 = TWO && (mBase + 16u < a.rows);
  const bool has0R0 = mBase + xy.y < a.rows;
  const bool has0R1 = mBase + xy.y + 8u < a.rows;
  const bool has1R0 = hasM1 && (mBase + 16u + xy.y < a.rows);
  const bool has1R1 = hasM1 && (mBase + 16u + xy.y + 8u < a.rows);
  typename F::Meta dummy{0u};

  const auto accumMix = [&](uint rb, bool rLo, bool rHi, uint col0,
                            thread const decltype(op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>()) &acc,
                            thread float *mix) {
    if (rLo) {
      device const bfloat *nr = nBf + ulong(rb + xy.y) * 8192u + col0 + xy.x;
      const float4 nv0 = float4(*(device const bfloat4 *)nr);
      const float4 nv1 = float4(*(device const bfloat4 *)(nr + 16u));
      mix[0] += nv0.x * pm2d4::sigm(float(bfloat(acc[0])));
      mix[1] += nv0.y * pm2d4::sigm(float(bfloat(acc[1])));
      mix[2] += nv0.z * pm2d4::sigm(float(bfloat(acc[2])));
      mix[3] += nv0.w * pm2d4::sigm(float(bfloat(acc[3])));
      mix[8] += nv1.x * pm2d4::sigm(float(bfloat(acc[8])));
      mix[9] += nv1.y * pm2d4::sigm(float(bfloat(acc[9])));
      mix[10] += nv1.z * pm2d4::sigm(float(bfloat(acc[10])));
      mix[11] += nv1.w * pm2d4::sigm(float(bfloat(acc[11])));
    }
    if (rHi) {
      device const bfloat *nr = nBf + ulong(rb + xy.y + 8u) * 8192u + col0 + xy.x;
      const float4 nv0 = float4(*(device const bfloat4 *)nr);
      const float4 nv1 = float4(*(device const bfloat4 *)(nr + 16u));
      mix[4] += nv0.x * pm2d4::sigm(float(bfloat(acc[4])));
      mix[5] += nv0.y * pm2d4::sigm(float(bfloat(acc[5])));
      mix[6] += nv0.z * pm2d4::sigm(float(bfloat(acc[6])));
      mix[7] += nv0.w * pm2d4::sigm(float(bfloat(acc[7])));
      mix[12] += nv1.x * pm2d4::sigm(float(bfloat(acc[12])));
      mix[13] += nv1.y * pm2d4::sigm(float(bfloat(acc[13])));
      mix[14] += nv1.z * pm2d4::sigm(float(bfloat(acc[14])));
      mix[15] += nv1.w * pm2d4::sigm(float(bfloat(acc[15])));
    }
  };

  for (uint s = 0; s < 4u; ++s) {
    const uint col0 = s * 2048u + d0;
    const uint ptile = col0 >> 6;
    const uint prow = (col0 & 63u) + xy.y;
    device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * F::P0 + c * F::C0;
    device const uchar *cm = meta + (ulong(ptile) * groups * 64u + prow) * F::MB;
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      acc0[e] = 0.f;
      if constexpr (TWO) acc1[e] = 0.f;
    }
    for (uint g = 0; g < groups; ++g) {
      device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
      device const uchar *gm = cm + ulong(g) * 64u * F::MB;
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) {
        half4 lo, hi;
        F::decode(g0 + 8u * j * F::P0, nullptr, gm + 8u * j * F::MB, dummy, 0u, c, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
      }
      auto a0 = tensor(xb0 + g * 32u, extents<int, 16, 16>(), stX);
      auto b0 = tensor(xb0 + g * 32u + 16u, extents<int, 16, 16>(), stX);
      op.run(a0, r0, acc0);
      op.run(b0, r1, acc0);
      if constexpr (TWO) {
        if (hasM1) {
          auto a1 = tensor(xb1 + g * 32u, extents<int, 16, 16>(), stX);
          auto b1 = tensor(xb1 + g * 32u + 16u, extents<int, 16, 16>(), stX);
          op.run(a1, r0, acc1);
          op.run(b1, r1, acc1);
        }
      }
    }
    accumMix(mBase, has0R0, has0R1, col0, acc0, mix0);
    if constexpr (TWO) {
      if (hasM1) accumMix(mBase + 16u, has1R0, has1R1, col0, acc1, mix1);
    }
  }
  const auto storeMix = [&](uint rb, bool rLo, bool rHi, thread const float *mix) {
    if (rLo) {
      device bfloat *d = xBf + ulong(rb + xy.y) * 2048u + d0 + xy.x;
      *(device bfloat4 *)d = bfloat4(bfloat(mix[0] * 0.25f), bfloat(mix[1] * 0.25f),
                                     bfloat(mix[2] * 0.25f), bfloat(mix[3] * 0.25f));
      *(device bfloat4 *)(d + 16u) = bfloat4(bfloat(mix[8] * 0.25f), bfloat(mix[9] * 0.25f),
                                             bfloat(mix[10] * 0.25f), bfloat(mix[11] * 0.25f));
    }
    if (rHi) {
      device bfloat *d = xBf + ulong(rb + xy.y + 8u) * 2048u + d0 + xy.x;
      *(device bfloat4 *)d = bfloat4(bfloat(mix[4] * 0.25f), bfloat(mix[5] * 0.25f),
                                     bfloat(mix[6] * 0.25f), bfloat(mix[7] * 0.25f));
      *(device bfloat4 *)(d + 16u) = bfloat4(bfloat(mix[12] * 0.25f), bfloat(mix[13] * 0.25f),
                                             bfloat(mix[14] * 0.25f), bfloat(mix[15] * 0.25f));
    }
  };
  storeMix(mBase, has0R0, has0R1, mix0);
  if constexpr (TWO) {
    if (hasM1) storeMix(mBase + 16u, has1R0, has1R1, mix1);
  }
}

#define DEF_PDENSE(T) template [[host_name("prefill_dense_" #T)]] kernel void prefill_dense<T, false>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device bfloat*, \
  constant PrefillDenseArgs&, uint2, uint); \
  template [[host_name("prefill_dense_sg2_" #T)]] kernel void prefill_dense_sg2<T>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device bfloat*, \
  constant PrefillDenseArgs&, uint2, uint);
DEF_PDENSE(8)
DEF_PDENSE(13)
DEF_PDENSE(14)
DEF_PDENSE(23)
DEF_PDENSE(30)

#define DEF_PHC_DOWN(T) template [[host_name("prefill_hc_down_low_" #T)]] kernel void prefill_dense<T, true>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device bfloat*, \
  constant PrefillDenseArgs&, uint2, uint);
DEF_PHC_DOWN(8)
DEF_PHC_DOWN(30)

#define DEF_PHC_DOWN_KSPLIT(T) template [[host_name("prefill_hc_down_ksplit_" #T)]] kernel void prefill_hc_down_ksplit<T>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device bfloat*, \
  constant PrefillDenseArgs&, uint2, uint, uint); \
  template [[host_name("prefill_hc_down_ksplit_m2_" #T)]] kernel void prefill_hc_down_ksplit_m2<T>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device bfloat*, \
  constant PrefillDenseArgs&, uint2, uint, uint); \
  template [[host_name("prefill_hc_down_n256_ks_" #T)]] kernel void prefill_hc_down_n256_ks<T>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device coherent(device) float*, \
  device atomic_uint*, device bfloat*, constant PrefillDenseArgs&, uint2, uint, uint);
DEF_PHC_DOWN_KSPLIT(8)
DEF_PHC_DOWN_KSPLIT(30)

#define DEF_PHC_UP(T) template [[host_name("prefill_hc_up_mix_sg1_" #T)]] kernel void prefill_hc_up_mix_sg<T, false>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device const bfloat*, \
  device bfloat*, constant PrefillDenseArgs&, uint2, uint); \
  template [[host_name("prefill_hc_up_mix_sg2_" #T)]] kernel void prefill_hc_up_mix_sg<T, true>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device const bfloat*, \
  device bfloat*, constant PrefillDenseArgs&, uint2, uint);
DEF_PHC_UP(8)
DEF_PHC_UP(30)

#define DEF_PPAIR(T0, T1) template [[host_name("prefill_dense_pair_" #T0 "_" #T1)]] kernel void prefill_dense_pair<T0, T1>( \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const bfloat*, constant PrefillMultiDenseArgs&, uint2, uint); \
  template [[host_name("prefill_dense_pair_sg2_" #T0 "_" #T1)]] kernel void prefill_dense_pair_sg2<T0, T1>( \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const bfloat*, constant PrefillMultiDenseArgs&, uint2, uint);
DEF_PPAIR(13, 8)
DEF_PPAIR(23, 8)

#define DEF_PTRIPLE(T0, T1, T2) template [[host_name("prefill_dense_triple_" #T0 "_" #T1 "_" #T2)]] kernel void prefill_dense_triple<T0, T1, T2>( \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const bfloat*, constant PrefillMultiDenseArgs&, uint2, uint); \
  template [[host_name("prefill_dense_triple_sg2_" #T0 "_" #T1 "_" #T2)]] kernel void prefill_dense_triple_sg2<T0, T1, T2>( \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const bfloat*, constant PrefillMultiDenseArgs&, uint2, uint);
DEF_PTRIPLE(13, 14, 8)
DEF_PTRIPLE(23, 14, 8)
DEF_PTRIPLE(23, 13, 14)
DEF_PTRIPLE(23, 14, 14)

#define DEF_PSHGU(TG, TU) template [[host_name("prefill_shared_gu_silu_sep16_" #TG "_" #TU)]] kernel void prefill_shared_gu_silu_sep<TG, TU, false>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device bfloat*, constant PrefillDenseArgs&, uint2, uint, uint); \
  template [[host_name("prefill_shared_gu_silu_sep32_" #TG "_" #TU)]] kernel void prefill_shared_gu_silu_sep<TG, TU, true>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device bfloat*, constant PrefillDenseArgs&, uint2, uint, uint);
DEF_PSHGU(13, 13)
DEF_PSHGU(13, 23)
DEF_PSHGU(14, 13)

// Zero-barrier INT8 Q8_0 HC down + INT8 HC up+mix (eliminates nBf completely!).
template <class T>
__attribute__((always_inline)) inline void hc_i8_put(thread T &ct, int base, uint word) {
  const char4 b = as_type<char4>(word);
  *reinterpret_cast<thread char2 *>(&ct[base]) = b.xy;
  *reinterpret_cast<thread char2 *>(&ct[base + 2]) = b.zw;
}

kernel void prefill_hc_down_low_i8_8(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                     device const uchar *meta [[buffer(2)]], device const char *xCodes [[buffer(3)]],
                                     device const float *xScales [[buffer(4)]], device bfloat *Y [[buffer(5)]],
                                     constant PrefillDenseArgs &a [[buffer(6)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  (void)p1;
  const uint mBase = tg.y * 32u;
  if (mBase >= a.rows) return;
  const uint col0 = (tg.x * 4u + sg) * 32u;
  if (col0 >= a.N) return;
  const uint groups = a.K >> 5;
  const uint xGroups = a.xStride >> 5;
  const ushort2 xy = ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                             ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
  const ushort cx = xy.x >> 2;
  const uint ptile = col0 >> 6;
  const uint prowBase = (col0 & 63u) + xy.y;
  const uint nRun = (col0 & 63u) + xy.x;
  const uint xRow = mBase + xy.y;
  const uint lastRow = a.rows - 1u;

  constexpr auto descSet = matmul2d_descriptor(16, 32, 32, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
  matmul2d<descSet, execution_simdgroup> op;
  auto ctA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ctB = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ctA), decltype(ctB), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ctA), decltype(ctB), int32_t>();

  float sum0[16], sum1[16];
#pragma unroll
  for (ushort e = 0u; e < 16u; ++e) sum0[e] = 0.f, sum1[e] = 0.f;

  device const uint *xLo0 = reinterpret_cast<device const uint *>(xCodes + ulong(min(xRow + 0u, lastRow)) * a.xStride);
  device const uint *xHi0 = reinterpret_cast<device const uint *>(xCodes + ulong(min(xRow + 8u, lastRow)) * a.xStride);
  device const uint *xLo1 = reinterpret_cast<device const uint *>(xCodes + ulong(min(xRow + 16u, lastRow)) * a.xStride);
  device const uint *xHi1 = reinterpret_cast<device const uint *>(xCodes + ulong(min(xRow + 24u, lastRow)) * a.xStride);
  device const float *sLo0 = xScales + ulong(min(xRow + 0u, lastRow)) * xGroups;
  device const float *sHi0 = xScales + ulong(min(xRow + 8u, lastRow)) * xGroups;
  device const float *sLo1 = xScales + ulong(min(xRow + 16u, lastRow)) * xGroups;
  device const float *sHi1 = xScales + ulong(min(xRow + 24u, lastRow)) * xGroups;

  device const uchar *wBase0 = p0 + (ulong(ptile) * groups * 64u + prowBase) * 32u + cx * 8u;
  device const half *mBasePtr = reinterpret_cast<device const half *>(meta) + ulong(ptile) * groups * 64u;

  const auto loadQ = [&](uint gg, thread uint2 (&q)[4]) __attribute__((always_inline)) {
    device const uchar *g0 = wBase0 + ulong(gg) * (64u * 32u);
#pragma unroll
    for (ushort c4 = 0u; c4 < 4u; ++c4) q[c4] = *(device const uint2 *)(g0 + (8u * c4) * 32u);
  };
  const auto loadX = [&](uint gg, thread uint (&xa)[4], thread uint (&xb)[4]) __attribute__((always_inline)) {
    const uint xOff = gg * 8u + cx;
    xa[0] = xLo0[xOff]; xa[1] = xHi0[xOff]; xa[2] = xLo0[xOff + 4u]; xa[3] = xHi0[xOff + 4u];
    xb[0] = xLo1[xOff]; xb[1] = xHi1[xOff]; xb[2] = xLo1[xOff + 4u]; xb[3] = xHi1[xOff + 4u];
  };
  uint2 qCur[4], qNxt[4];
  uint x0Cur[4], x1Cur[4], x0Nxt[4], x1Nxt[4];
  loadQ(0u, qCur);
  loadX(0u, x0Cur, x1Cur);
  for (uint g = 0u; g < groups; ++g) {
    const uint gN = g + 1u;
    if (gN < groups) {
      loadQ(gN, qNxt);
      loadX(gN, x0Nxt, x1Nxt);
    }
    const float4 sw0 = float4(*(device const half4 *)(mBasePtr + ulong(g) * 64u + nRun));
    const float4 sw1 = float4(*(device const half4 *)(mBasePtr + ulong(g) * 64u + nRun + 16u));
    const float sx00 = sLo0[g], sx01 = sHi0[g], sx10 = sLo1[g], sx11 = sHi1[g];
#pragma unroll
    for (ushort c4 = 0u; c4 < 4u; ++c4) {
      hc_i8_put(ctB, int(4u * c4), qCur[c4].x);
      hc_i8_put(ctB, int(16u + 4u * c4), qCur[c4].y);
    }
    hc_i8_put(ctA, 0, x0Cur[0]);
    hc_i8_put(ctA, 4, x0Cur[1]);
    hc_i8_put(ctA, 8, x0Cur[2]);
    hc_i8_put(ctA, 12, x0Cur[3]);
    op.run(ctA, ctB, acc0);
    hc_i8_put(ctA, 0, x1Cur[0]);
    hc_i8_put(ctA, 4, x1Cur[1]);
    hc_i8_put(ctA, 8, x1Cur[2]);
    hc_i8_put(ctA, 12, x1Cur[3]);
    op.run(ctA, ctB, acc1);

#pragma unroll
    for (ushort i = 0u; i < 4u; ++i) {
      sum0[i]       = fma(float(acc0[i]),       sx00 * sw0[i], sum0[i]);
      sum0[4u + i]  = fma(float(acc0[4u + i]),  sx01 * sw0[i], sum0[4u + i]);
      sum0[8u + i]  = fma(float(acc0[8u + i]),  sx00 * sw1[i], sum0[8u + i]);
      sum0[12u + i] = fma(float(acc0[12u + i]), sx01 * sw1[i], sum0[12u + i]);
      sum1[i]       = fma(float(acc1[i]),       sx10 * sw0[i], sum1[i]);
      sum1[4u + i]  = fma(float(acc1[4u + i]),  sx11 * sw0[i], sum1[4u + i]);
      sum1[8u + i]  = fma(float(acc1[8u + i]),  sx10 * sw1[i], sum1[8u + i]);
      sum1[12u + i] = fma(float(acc1[12u + i]), sx11 * sw1[i], sum1[12u + i]);
    }
#pragma unroll
    for (ushort c4 = 0u; c4 < 4u; ++c4) {
      qCur[c4] = qNxt[c4];
      x0Cur[c4] = x0Nxt[c4];
      x1Cur[c4] = x1Nxt[c4];
    }
  }
  const auto st4 = [&](uint r, uint cOff, float4 v) {
    if (r >= a.rows) return;
    const float4 x = float4(bfloat4(v)) * 0.25f;
    *(device bfloat4 *)(Y + ulong(r) * a.yStride + col0 + xy.x + cOff) =
        bfloat4(bfloat(pm2d4::silu(x.x)), bfloat(pm2d4::silu(x.y)),
                bfloat(pm2d4::silu(x.z)), bfloat(pm2d4::silu(x.w)));
  };
  st4(xRow + 0u,  0u,  float4(sum0[0], sum0[1], sum0[2], sum0[3]));
  st4(xRow + 0u,  16u, float4(sum0[8], sum0[9], sum0[10], sum0[11]));
  st4(xRow + 8u,  0u,  float4(sum0[4], sum0[5], sum0[6], sum0[7]));
  st4(xRow + 8u,  16u, float4(sum0[12], sum0[13], sum0[14], sum0[15]));
  st4(xRow + 16u, 0u,  float4(sum1[0], sum1[1], sum1[2], sum1[3]));
  st4(xRow + 16u, 16u, float4(sum1[8], sum1[9], sum1[10], sum1[11]));
  st4(xRow + 24u, 0u,  float4(sum1[4], sum1[5], sum1[6], sum1[7]));
  st4(xRow + 24u, 16u, float4(sum1[12], sum1[13], sum1[14], sum1[15]));
}

// HC up+mix reading int8 nCodes/nScales directly AND fusing tiled INT8 quantization of xBf (bfloat4 terms)!
// Eliminates prefill_i8_quantize_tiles on xBf (480 calls at 22.6K!).
// Grid: (2048/32, ceil(rows/32)), Group: (32).
kernel void prefill_hc_up_mix_sg2_i8_8(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                       device const uchar *meta [[buffer(2)]], device const bfloat *lowBf [[buffer(3)]],
                                       device const char *nCodes [[buffer(4)]], device const float *nScales [[buffer(5)]],
                                       device bfloat *xBf [[buffer(6)]],
                                       device uint4 *i8Codes [[buffer(7)]], device float4 *i8Scales [[buffer(8)]],
                                       device bfloat4 *i8Terms [[buffer(9)]],
                                       constant PrefillDenseArgs &a [[buffer(10)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)p1;
  const uint mBase = tg.y * 32u;
  if (mBase >= a.rows) return;
  using F = psg::SgFmt<GGML_Q8_0>;
  const uint d0 = tg.x * 32u;
  const ushort2 xy = psg::lane_quad(ushort(lane));
  const ushort c = xy.x >> 2;
  constexpr uint groups = 8u;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  const array<int, 2> stX{1, 256};
  device bfloat *xb0 = const_cast<device bfloat *>(lowBf + ulong(mBase) * 256u);
  device bfloat *xb1 = const_cast<device bfloat *>(lowBf + ulong(mBase + 16u) * 256u);
  auto sampleA = tensor(xb0, extents<int, 16, 16>(), stX);
  float mix0[16], mix1[16];
#pragma unroll
  for (ushort e = 0; e < 16; ++e) mix0[e] = 0.f, mix1[e] = 0.f;
  const bool hasM1 = (mBase + 16u < a.rows);
  const bool has0R0 = mBase + xy.y < a.rows;
  const bool has0R1 = mBase + xy.y + 8u < a.rows;
  const bool has1R0 = hasM1 && (mBase + 16u + xy.y < a.rows);
  const bool has1R1 = hasM1 && (mBase + 16u + xy.y + 8u < a.rows);
  typename F::Meta dummy{0u};

  const auto accumMix = [&](uint rb, bool rLo, bool rHi, uint col0,
                            thread const decltype(op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>()) &acc,
                            thread float *mix) {
    const uint gIdx = (col0 + xy.x) >> 5;
    if (rLo) {
      const uint r = rb + xy.y;
      device const char *nr = nCodes + ulong(r) * 8192u + col0 + xy.x;
      const float sc = nScales[ulong(r) * 256u + gIdx];
      const float4 nv0 = float4(*(device const char4 *)nr) * sc;
      const float4 nv1 = float4(*(device const char4 *)(nr + 16u)) * sc;
      mix[0] += nv0.x * pm2d4::sigm(float(bfloat(acc[0])));
      mix[1] += nv0.y * pm2d4::sigm(float(bfloat(acc[1])));
      mix[2] += nv0.z * pm2d4::sigm(float(bfloat(acc[2])));
      mix[3] += nv0.w * pm2d4::sigm(float(bfloat(acc[3])));
      mix[8] += nv1.x * pm2d4::sigm(float(bfloat(acc[8])));
      mix[9] += nv1.y * pm2d4::sigm(float(bfloat(acc[9])));
      mix[10] += nv1.z * pm2d4::sigm(float(bfloat(acc[10])));
      mix[11] += nv1.w * pm2d4::sigm(float(bfloat(acc[11])));
    }
    if (rHi) {
      const uint r = rb + xy.y + 8u;
      device const char *nr = nCodes + ulong(r) * 8192u + col0 + xy.x;
      const float sc = nScales[ulong(r) * 256u + gIdx];
      const float4 nv0 = float4(*(device const char4 *)nr) * sc;
      const float4 nv1 = float4(*(device const char4 *)(nr + 16u)) * sc;
      mix[4] += nv0.x * pm2d4::sigm(float(bfloat(acc[4])));
      mix[5] += nv0.y * pm2d4::sigm(float(bfloat(acc[5])));
      mix[6] += nv0.z * pm2d4::sigm(float(bfloat(acc[6])));
      mix[7] += nv0.w * pm2d4::sigm(float(bfloat(acc[7])));
      mix[12] += nv1.x * pm2d4::sigm(float(bfloat(acc[12])));
      mix[13] += nv1.y * pm2d4::sigm(float(bfloat(acc[13])));
      mix[14] += nv1.z * pm2d4::sigm(float(bfloat(acc[14])));
      mix[15] += nv1.w * pm2d4::sigm(float(bfloat(acc[15])));
    }
  };

  for (uint s = 0; s < 4u; ++s) {
    const uint col0 = s * 2048u + d0;
    const uint ptile = col0 >> 6;
    const uint prow = (col0 & 63u) + xy.y;
    device const uchar *c0 = p0 + (ulong(ptile) * groups * 64u + prow) * F::P0 + c * F::C0;
    device const uchar *cm = meta + (ulong(ptile) * groups * 64u + prow) * F::MB;
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
    for (ushort e = 0; e < 16; ++e) acc0[e] = 0.f, acc1[e] = 0.f;
    for (uint g = 0; g < groups; ++g) {
      device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
      device const uchar *gm = cm + ulong(g) * 64u * F::MB;
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) {
        half4 lo, hi;
        F::decode(g0 + 8u * j * F::P0, nullptr, gm + 8u * j * F::MB, dummy, 0u, c, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
      }
      auto a0 = tensor(xb0 + g * 32u, extents<int, 16, 16>(), stX);
      auto b0 = tensor(xb0 + g * 32u + 16u, extents<int, 16, 16>(), stX);
      op.run(a0, r0, acc0);
      op.run(b0, r1, acc0);
      if (hasM1) {
        auto a1 = tensor(xb1 + g * 32u, extents<int, 16, 16>(), stX);
        auto b1 = tensor(xb1 + g * 32u + 16u, extents<int, 16, 16>(), stX);
        op.run(a1, r0, acc1);
        op.run(b1, r1, acc1);
      }
    }
    accumMix(mBase, has0R0, has0R1, col0, acc0, mix0);
    if (hasM1) accumMix(mBase + 16u, has1R0, has1R1, col0, acc1, mix1);
  }
  const auto storeMix = [&](uint rb, bool rLo, bool rHi, thread const float *mix) {
    if (rLo) {
      device bfloat *d = xBf + ulong(rb + xy.y) * 2048u + d0 + xy.x;
      *(device bfloat4 *)d = bfloat4(bfloat(mix[0] * 0.25f), bfloat(mix[1] * 0.25f),
                                     bfloat(mix[2] * 0.25f), bfloat(mix[3] * 0.25f));
      *(device bfloat4 *)(d + 16u) = bfloat4(bfloat(mix[8] * 0.25f), bfloat(mix[9] * 0.25f),
                                             bfloat(mix[10] * 0.25f), bfloat(mix[11] * 0.25f));
    }
    if (rHi) {
      device bfloat *d = xBf + ulong(rb + xy.y + 8u) * 2048u + d0 + xy.x;
      *(device bfloat4 *)d = bfloat4(bfloat(mix[4] * 0.25f), bfloat(mix[5] * 0.25f),
                                     bfloat(mix[6] * 0.25f), bfloat(mix[7] * 0.25f));
      *(device bfloat4 *)(d + 16u) = bfloat4(bfloat(mix[12] * 0.25f), bfloat(mix[13] * 0.25f),
                                             bfloat(mix[14] * 0.25f), bfloat(mix[15] * 0.25f));
    }
  };
  storeMix(mBase, has0R0, has0R1, mix0);
  if (hasM1) storeMix(mBase + 16u, has1R0, has1R1, mix1);

  // Fuse tiled INT8 quantization directly from mix0/mix1 (zero extra read of xBf, exact lane-quad layout!).
  struct QRow { uint q0, q1; float sc, tm; };
  const auto quantRow = [&](bool ok, float4 v0, float4 v1) -> QRow {
    v0 = ok ? (v0 * 0.25f) : float4(0.f);
    v1 = ok ? (v1 * 0.25f) : float4(0.f);
    const float4 a0 = fabs(v0), a1 = fabs(v1);
    float m = max(max(max(a0.x, a0.y), max(a0.z, a0.w)), max(max(a1.x, a1.y), max(a1.z, a1.w)));
    m = max(m, simd_shuffle_xor(m, 1));
    m = max(m, simd_shuffle_xor(m, 8));
    uint fin = (all(isfinite(v0)) && all(isfinite(v1))) ? 1u : 0u;
    fin &= simd_shuffle_xor(fin, 1);
    fin &= simd_shuffle_xor(fin, 8);
    const bool coded = (fin != 0u) && (m > 0x1p-100f);
    const float inv = coded ? precise::divide(127.0f, m) : 0.0f;
    const float sc = coded ? precise::divide(m, 127.0f) : 0.0f;
    const int4 i0 = int4(clamp(rint(v0 * inv), -127.0f, 127.0f));
    const int4 i1 = int4(clamp(rint(v1 * inv), -127.0f, 127.0f));
    int cs = i0.x + i0.y + i0.z + i0.w + i1.x + i1.y + i1.z + i1.w;
    cs += simd_shuffle_xor(cs, 1);
    cs += simd_shuffle_xor(cs, 8);
    const float qnan = as_type<float>(0x7fc00000u);
    return {as_type<uint>(char4(i0)), as_type<uint>(char4(i1)),
            fin ? sc : qnan, fin ? (sc * float(cs)) : qnan};
  };
  const QRow q0 = quantRow(has0R0, float4(mix0[0], mix0[1], mix0[2], mix0[3]), float4(mix0[8], mix0[9], mix0[10], mix0[11]));
  const QRow q1 = quantRow(has0R1, float4(mix0[4], mix0[5], mix0[6], mix0[7]), float4(mix0[12], mix0[13], mix0[14], mix0[15]));
  const QRow q2 = quantRow(has1R0, float4(mix1[0], mix1[1], mix1[2], mix1[3]), float4(mix1[8], mix1[9], mix1[10], mix1[11]));
  const QRow q3 = quantRow(has1R1, float4(mix1[4], mix1[5], mix1[6], mix1[7]), float4(mix1[12], mix1[13], mix1[14], mix1[15]));
  const ulong sAt = (ulong(tg.y) * 64u + tg.x) * 8u + xy.y;
  const ulong cBase = sAt * 8u + ulong(c) * 2u;
  i8Codes[cBase] = uint4(q0.q0, q1.q0, q2.q0, q3.q0);
  i8Codes[cBase + 1u] = uint4(q0.q1, q1.q1, q2.q1, q3.q1);
  if ((lane & 9u) == 0u) {
    i8Scales[sAt] = float4(q0.sc, q1.sc, q2.sc, q3.sc);
    i8Terms[sAt] = bfloat4(bfloat(q0.tm), bfloat(q1.tm), bfloat(q2.tm), bfloat(q3.tm));
  }
}
