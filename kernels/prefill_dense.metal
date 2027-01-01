// Chunked prefill Metal 4 matmul2d(64, 64, 32) execution_simdgroups<4> and single-SG 16x32 dense GEMM kernels.
//
// Reuses existing plane-of-64 layouts (zero extra weight RAM).
// Each threadgroup (128 threads = 4 cooperating simdgroups) decodes one 64x32 weight tile into
// 4 KB threadgroup half memory (16 weights/thread) and streams activations directly from device
// memory. Hyper-connection projections live in kernels/prefill_hc.metal.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "common.h"
#include "dense_decode.h"
#include "prefill_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

namespace pm2d4 {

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
    decode_chunk<TYPE>(g0 + jj * FI::C0, g1 + jj * FI::C1, gm, jg, 0u, lut, lo, hi);
    *(threadgroup half4 *)(dst + c * 4u) = lo;
    *(threadgroup half4 *)(dst + 16u + c * 4u) = hi;
  }
}

// Compute 64 rows x 64 cols using execution_simdgroups<4> matmul2d(64, 64, 32).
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

// Single matrix (plane-of-64). Grid: (N / 64, ceil(rows / 64), 1), Group: (128, 1, 1).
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

// ---- Single-SG execution_simdgroup matmul2d(16, 32, 16) kernels (zero TG memory, zero barriers). ----
namespace psg {

template <uint TYPE>
inline void run_sg2(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                    device const bfloat *xBf, device bfloat *Y, uint K, uint rows, uint xStride, uint yStride,
                    uint mBase, uint col0, uint lane) {
  if (mBase >= rows) return;
  using F = FmtInfo<TYPE>;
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
      typename F::SuperMeta sm[4];
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) sm[j] = F::loadMeta(um + 8u * j * F::MB);
      for (uint jg = 0; jg < 8u; ++jg) {
        const uint g = u * 8u + jg;
        device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
        device const uchar *g1 = c1 + ulong(g) * 64u * F::P1;
#pragma unroll
        for (ushort j = 0; j < 4u; ++j) {
          half4 lo, hi;
          F::decode(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, nullptr, sm[j], ushort(jg), lo, hi);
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
    typename F::SuperMeta dummy{0u};
    for (uint g = 0; g < groups; ++g) {
      device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
      device const uchar *gm = cm + ulong(g) * 64u * F::MB;
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) {
        half4 lo, hi;
        F::decode(g0 + 8u * j * F::P0, nullptr, gm + 8u * j * F::MB, dummy, 0u, lo, hi);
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

// Split Gate/Up + SiLU (2 SGs/TG: sg 0 = gate, sg 1 = up) — eliminates register spill of fused 4-SG/1-SG.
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
  const ushort2 xy = lane_quad(ushort(lane));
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
      typename F::SuperMeta sm[4];
#pragma unroll
      for (ushort j = 0; j < 4u; ++j) sm[j] = F::loadMeta(um2 + 8u * j * F::MB);
      for (uint jg = 0; jg < 8u; ++jg) {
        const uint g = u * 8u + jg;
        device const uchar *g0 = c0 + ulong(g) * 64u * F::P0;
        device const uchar *g1 = c1 + ulong(g) * 64u * F::P1;
#pragma unroll
        for (ushort j = 0; j < 4u; ++j) {
          half4 lo, hi;
          F::decode(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, nullptr, sm[j], ushort(jg), lo, hi);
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
  if (sg == 0u) runMat(FmtInfo<TG>{}, gp0, gp1, gm);
  else          runMat(FmtInfo<TU>{}, up0, up1, um);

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
          bfloat4(bfloat(silu(float(ga.x)) * float(bfloat(ac[0]))),
                  bfloat(silu(float(ga.y)) * float(bfloat(ac[1]))),
                  bfloat(silu(float(ga.z)) * float(bfloat(ac[2]))),
                  bfloat(silu(float(ga.w)) * float(bfloat(ac[3]))));
      *(device bfloat4 *)(d + 16u) =
          bfloat4(bfloat(silu(float(gb.x)) * float(bfloat(ac[8]))),
                  bfloat(silu(float(gb.y)) * float(bfloat(ac[9]))),
                  bfloat(silu(float(gb.z)) * float(bfloat(ac[10]))),
                  bfloat(silu(float(gb.w)) * float(bfloat(ac[11]))));
    }
    if (mBase + r1 < a.rows) {
      const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[r1][xy.x]);
      const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[r1][xy.x + 16u]);
      device bfloat *d = actBf + ulong(mBase + r1) * a.yStride + col0 + xy.x;
      *(device bfloat4 *)d =
          bfloat4(bfloat(silu(float(ga.x)) * float(bfloat(ac[4]))),
                  bfloat(silu(float(ga.y)) * float(bfloat(ac[5]))),
                  bfloat(silu(float(ga.z)) * float(bfloat(ac[6]))),
                  bfloat(silu(float(ga.w)) * float(bfloat(ac[7]))));
      *(device bfloat4 *)(d + 16u) =
          bfloat4(bfloat(silu(float(gb.x)) * float(bfloat(ac[12]))),
                  bfloat(silu(float(gb.y)) * float(bfloat(ac[13]))),
                  bfloat(silu(float(gb.z)) * float(bfloat(ac[14]))),
                  bfloat(silu(float(gb.w)) * float(bfloat(ac[15]))));
    }
  };
  if (sg == 1u) {
    wr(0u, acc0);
    if constexpr (TWO) if (m1) wr(16u, acc1);
  }
}

#define DEF_PDENSE(T) KERNEL("prefill_dense_" #T, prefill_dense<T, false>) \
  KERNEL("prefill_dense_sg2_" #T, prefill_dense_sg2<T>)
DEF_PDENSE(13)
DEF_PDENSE(14)
DEF_PDENSE(30)

KERNEL("prefill_hc_down_low_30", prefill_dense<30, true>)

#define DEF_PPAIR(T0, T1) KERNEL("prefill_dense_pair_" #T0 "_" #T1, prefill_dense_pair<T0, T1>) \
  KERNEL("prefill_dense_pair_sg2_" #T0 "_" #T1, prefill_dense_pair_sg2<T0, T1>)
DEF_PPAIR(13, 8)
DEF_PPAIR(23, 8)

#define DEF_PTRIPLE(T0, T1, T2) KERNEL("prefill_dense_triple_" #T0 "_" #T1 "_" #T2, prefill_dense_triple<T0, T1, T2>) \
  KERNEL("prefill_dense_triple_sg2_" #T0 "_" #T1 "_" #T2, prefill_dense_triple_sg2<T0, T1, T2>)
DEF_PTRIPLE(13, 14, 8)
DEF_PTRIPLE(23, 14, 8)
DEF_PTRIPLE(23, 13, 14)
DEF_PTRIPLE(23, 14, 14)

#define DEF_PSHGU(TG, TU) KERNEL("prefill_shared_gu_silu_sep16_" #TG "_" #TU, prefill_shared_gu_silu_sep<TG, TU, false>) \
  KERNEL("prefill_shared_gu_silu_sep32_" #TG "_" #TU, prefill_shared_gu_silu_sep<TG, TU, true>)
DEF_PSHGU(13, 13)
DEF_PSHGU(13, 23)
DEF_PSHGU(14, 13)
