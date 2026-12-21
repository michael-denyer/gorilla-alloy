// Chunked prefill Metal 4 matmul2d(64, 64, 32) execution_simdgroups<4> dense kernels.
//
// Reuses existing DenseM2d / shared MoeNativePlanes plane-of-64 layouts (zero extra weight RAM).
// Each threadgroup (128 threads = 4 cooperating simdgroups) decodes one 64x32 weight tile into
// 4 KB threadgroup half memory (16 weights/thread) and streams activations directly from device
// memory — hitting ~12-15.8 TMAC/s on M5 Pro (2x faster than single-SG 16x32x16!).
//
// All activation buffers are allocated padded to a multiple of 64 rows and tail rows are zero-padded.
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

// Compute 64 rows x 64 cols using execution_simdgroups<4> matmul2d(64, 64, 32) with K=64 double-buffered
// sW[2][64*32] (1 barrier per 2 groups -> 13.13 TMAC/s on M5 Pro, +12% over single-buffered 2-barrier/g!).
// Grid: (N / 64, ceil(rows / 64)), Group: (128 = 4 SGs).
template <uint TYPE, bool HC_LOW>
inline void run_64x64(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                      device const bfloat *xBf, device bfloat *Y, uint K, uint rows, uint xStride, uint yStride,
                      uint mBase, uint col0, uint tid, threadgroup const half2 *lut,
                      threadgroup half (*sW)[64 * 32], threadgroup float *sOut) {
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  const array<int, 2> stX{1, int(xStride)};
  const array<int, 2> stW{1, 32};
  device bfloat *xBase = const_cast<device bfloat *>(xBf + ulong(mBase) * xStride);
  auto tW0 = tensor(sW[0], extents<int, 32, 64>(), stW);
  auto tW1 = tensor(sW[1], extents<int, 32, 64>(), stW);
  auto sampleA = tensor(xBase, extents<int, 32, 64>(), stX);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(tW0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const uint groups = K >> 5;
  const uint ptile = col0 >> 6;
  uint g = 0;
  for (; g + 1u < groups; g += 2u) {
    decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g, tid, lut, sW[0]);
    decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g + 1u, tid, lut, sW[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
    auto a1 = tensor(xBase + (g + 1u) * 32u, extents<int, 32, 64>(), stX);
    op.run(a0, tW0, acc);
    op.run(a1, tW1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (g < groups) {
    decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g, tid, lut, sW[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
    op.run(a0, tW0, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto oT = tensor(sOut, extents<int, 64, 64>(), array<int, 2>{1, 64});
  acc.store(oT);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint nRows = min(64u, rows - mBase);
  for (uint i = tid; i < nRows * 16u; i += 128u) {
    const uint r = i >> 4, c4 = (i & 15u) * 4u;
    const float4 v = *(threadgroup const float4 *)(sOut + r * 64u + c4);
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
  threadgroup half sW[2][64 * 32];
  threadgroup float sOut[64 * 64];
  if constexpr (TYPE == GGML_IQ4_XS) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  pm2d4::run_64x64<TYPE, HC_LOW>(p0, p1, meta, xBf, Y, a.K, a.rows, a.xStride, a.yStride, mBase, tg.x * 64u, tid,
                                 lut, sW, sOut);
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
  threadgroup half sW[2][64 * 32];
  threadgroup float sOut[64 * 64];
  if constexpr (needLut) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  const uint tgs0 = a.N[0] >> 6;
  if (tg.x < tgs0) {
    pm2d4::run_64x64<T0, false>(p0a, p1a, ma, xBf, Y0, a.K, a.rows, a.xStride, a.yStride[0], mBase, tg.x * 64u, tid,
                                lut, sW, sOut);
  } else {
    pm2d4::run_64x64<T1, false>(p0b, p1b, mb, xBf, Y1, a.K, a.rows, a.xStride, a.yStride[1], mBase,
                                (tg.x - tgs0) * 64u, tid, lut, sW, sOut);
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
  threadgroup half sW[2][64 * 32];
  threadgroup float sOut[64 * 64];
  if constexpr (needLut) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  const uint tgs0 = a.N[0] >> 6, tgs1 = a.N[1] >> 6;
  if (tg.x < tgs0) {
    pm2d4::run_64x64<T0, false>(p0a, p1a, ma, xBf, Y0, a.K, a.rows, a.xStride, a.yStride[0], mBase, tg.x * 64u, tid,
                                lut, sW, sOut);
  } else if (tg.x < tgs0 + tgs1) {
    pm2d4::run_64x64<T1, false>(p0b, p1b, mb, xBf, Y1, a.K, a.rows, a.xStride, a.yStride[1], mBase,
                                (tg.x - tgs0) * 64u, tid, lut, sW, sOut);
  } else {
    pm2d4::run_64x64<T2, false>(p0c, p1c, mc, xBf, Y2, a.K, a.rows, a.xStride, a.yStride[2], mBase,
                                (tg.x - tgs0 - tgs1) * 64u, tid, lut, sW, sOut);
  }
}

// Fused HC up projection (K=256, N=8192) + hc_mix using execution_simdgroups<4> matmul2d(64, 64, 32)!
// Grid: (2048 / 64, ceil(rows / 64)), Group: (128).
template <uint TYPE>
kernel void prefill_hc_up_mix(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                              device const uchar *meta [[buffer(2)]], device const bfloat *lowBf [[buffer(3)]],
                              device const bfloat *nBf [[buffer(4)]], device bfloat *xBf [[buffer(5)]],
                              constant PrefillDenseArgs &a [[buffer(6)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half sW[2][64 * 32];
  threadgroup float sOut[64 * 64];
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  const uint d0 = tg.x * 64u;
  const uint nRows = min(64u, a.rows - mBase);
  float4 mixReg[8];
#pragma unroll
  for (uint p = 0; p < 8u; ++p) mixReg[p] = float4(0.f);

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  const array<int, 2> stX{1, 256};
  const array<int, 2> stW{1, 32};
  device bfloat *xBase = const_cast<device bfloat *>(lowBf + ulong(mBase) * 256u);
  auto tW0 = tensor(sW[0], extents<int, 32, 64>(), stW);
  auto tW1 = tensor(sW[1], extents<int, 32, 64>(), stW);
  auto sampleA = tensor(xBase, extents<int, 32, 64>(), stX);
  auto oT = tensor(sOut, extents<int, 64, 64>(), array<int, 2>{1, 64});
  constexpr uint groups = 8u;

  for (uint s = 0; s < 4u; ++s) {
    const uint col0 = s * 2048u + d0;
    const uint ptile = col0 >> 6;
    auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(tW0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint g = 0; g < groups; g += 2u) {
      pm2d4::decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g, tid, nullptr, sW[0]);
      pm2d4::decode_tile_64x32<TYPE>(p0, p1, meta, ptile, groups, g + 1u, tid, nullptr, sW[1]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto a0 = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
      auto a1 = tensor(xBase + (g + 1u) * 32u, extents<int, 32, 64>(), stX);
      op.run(a0, tW0, acc);
      op.run(a1, tW1, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(oT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint p = 0; p < 8u; ++p) {
      const uint i = p * 128u + tid;
      const uint r = i >> 4, c4 = (i & 15u) * 4u;
      if (r < nRows) {
        const float4 gv = *(threadgroup const float4 *)(sOut + r * 64u + c4);
        const float4 nv = float4(*(device const bfloat4 *)(nBf + ulong(mBase + r) * 8192u + col0 + c4));
        mixReg[p].x += nv.x * pm2d4::sigm(float(bfloat(gv.x)));
        mixReg[p].y += nv.y * pm2d4::sigm(float(bfloat(gv.y)));
        mixReg[p].z += nv.z * pm2d4::sigm(float(bfloat(gv.z)));
        mixReg[p].w += nv.w * pm2d4::sigm(float(bfloat(gv.w)));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (uint p = 0; p < 8u; ++p) {
    const uint i = p * 128u + tid;
    const uint r = i >> 4, c4 = (i & 15u) * 4u;
    if (r < nRows) *(device bfloat4 *)(xBf + ulong(mBase + r) * 2048u + d0 + c4) = bfloat4(mixReg[p] * 0.25f);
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

// Fused shared expert gate+up+SiLU using execution_simdgroups<4> matmul2d(64, 64, 32)!
// Grid: (512 / 64, ceil(rows / 64)), Group: (128).
template <uint TG, uint TU>
kernel void prefill_shared_gu_silu(device const uchar *gp0 [[buffer(0)]], device const uchar *gp1 [[buffer(1)]],
                                   device const uchar *gm [[buffer(2)]], device const uchar *up0 [[buffer(3)]],
                                   device const uchar *up1 [[buffer(4)]], device const uchar *um [[buffer(5)]],
                                   device const bfloat *xBf [[buffer(6)]], device bfloat *actBf [[buffer(7)]],
                                   constant PrefillDenseArgs &a [[buffer(8)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr bool needLut = (TG == GGML_IQ4_XS) || (TU == GGML_IQ4_XS);
  threadgroup half2 lut[needLut ? 256 : 1];
  threadgroup half sW[2][64 * 32];
  threadgroup float sG[64 * 64];
  if constexpr (needLut) pm2d4::load_iq4_lut(lut, tid);
  const uint mBase = tg.y * 64u;
  if (mBase >= a.rows) return;
  const uint col0 = tg.x * 64u;
  const uint groups = a.K >> 5;
  const uint ptile = col0 >> 6;

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  const array<int, 2> stX{1, int(a.xStride)};
  const array<int, 2> stW{1, 32};
  device bfloat *xBase = const_cast<device bfloat *>(xBf + ulong(mBase) * a.xStride);
  auto tW0 = tensor(sW[0], extents<int, 32, 64>(), stW);
  auto tW1 = tensor(sW[1], extents<int, 32, 64>(), stW);
  auto sampleA = tensor(xBase, extents<int, 32, 64>(), stX);
  auto gAcc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(tW0), float>();
  auto uAcc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(tW0), float>();
#pragma unroll
  for (ushort i = 0; i < gAcc.get_capacity(); ++i) gAcc[i] = 0.0f, uAcc[i] = 0.0f;

  for (uint g = 0; g < groups; ++g) {
    auto aT = tensor(xBase + g * 32u, extents<int, 32, 64>(), stX);
    pm2d4::decode_tile_64x32<TG>(gp0, gp1, gm, ptile, groups, g, tid, lut, sW[0]);
    pm2d4::decode_tile_64x32<TU>(up0, up1, um, ptile, groups, g, tid, lut, sW[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(aT, tW0, gAcc);
    op.run(aT, tW1, uAcc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Store gAcc -> sG, then compute silu(bfloat(g)) * bfloat(u) into sU? Wait: save sG in sG[64*64], reuse sG!
  // Compute directly in cooperative tensor! (gAcc and uAcc have IDENTICAL lane element ownership!)
#pragma unroll
  for (ushort i = 0; i < gAcc.get_capacity(); ++i) {
    const float gb = float(bfloat(float(gAcc[i])));
    const float ub = float(bfloat(float(uAcc[i])));
    gAcc[i] = pm2d4::silu(gb) * ub;
  }
  auto oT = tensor(sG, extents<int, 64, 64>(), array<int, 2>{1, 64});
  gAcc.store(oT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nRows = min(64u, a.rows - mBase);
  for (uint i = tid; i < nRows * 16u; i += 128u) {
    const uint r = i >> 4, c4 = (i & 15u) * 4u;
    *(device bfloat4 *)(actBf + ulong(mBase + r) * a.yStride + col0 + c4) =
        bfloat4(*(threadgroup const float4 *)(sG + r * 64u + c4));
  }
}

#define DEF_PDENSE(T) template [[host_name("prefill_dense_" #T)]] kernel void prefill_dense<T, false>( \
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
  constant PrefillDenseArgs&, uint2, uint, uint);
DEF_PHC_DOWN_KSPLIT(8)
DEF_PHC_DOWN_KSPLIT(30)

#define DEF_PHC_UP(T) template [[host_name("prefill_hc_up_mix_" #T)]] kernel void prefill_hc_up_mix<T>( \
  device const uchar*, device const uchar*, device const uchar*, device const bfloat*, device const bfloat*, \
  device bfloat*, constant PrefillDenseArgs&, uint2, uint);
DEF_PHC_UP(8)
DEF_PHC_UP(30)

#define DEF_PPAIR(T0, T1) template [[host_name("prefill_dense_pair_" #T0 "_" #T1)]] kernel void prefill_dense_pair<T0, T1>( \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const bfloat*, constant PrefillMultiDenseArgs&, uint2, uint);
DEF_PPAIR(13, 8)
DEF_PPAIR(23, 8)

#define DEF_PTRIPLE(T0, T1, T2) template [[host_name("prefill_dense_triple_" #T0 "_" #T1 "_" #T2)]] kernel void prefill_dense_triple<T0, T1, T2>( \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const uchar*, device const uchar*, device const uchar*, device bfloat*, \
  device const bfloat*, constant PrefillMultiDenseArgs&, uint2, uint);
DEF_PTRIPLE(13, 14, 8)
DEF_PTRIPLE(23, 14, 8)
DEF_PTRIPLE(23, 13, 14)
DEF_PTRIPLE(23, 14, 14)

#define DEF_PSHGU(TG, TU) template [[host_name("prefill_shared_gu_silu_" #TG "_" #TU)]] kernel void prefill_shared_gu_silu<TG, TU>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device bfloat*, constant PrefillDenseArgs&, uint2, uint);
DEF_PSHGU(13, 13)
DEF_PSHGU(13, 23)
DEF_PSHGU(14, 13)
