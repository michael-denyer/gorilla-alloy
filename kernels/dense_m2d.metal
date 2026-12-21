// Metal 4 matmul2d(16, 32, 16) dense matrix-multiply kernels (Q8_0, Q5_K, Q6_K, IQ4_XS, BF16).
//
// Each threadgroup runs 8 simdgroups interleaved across K over 32 output columns,
// decoding quantized weights directly into half right-operand cooperative tensors in
// registers with zero staging and zero barriers inside the K loop.
// Specialized for ROW8 (rows <= 8: 8 KB fold buffer -> up to 4 TGs/core, no upper-half X loads)
// and ROW16 (rows 9..16: exact 16 KB fold buffer unioned with arrival/lut -> 2 TGs/core, single fold pass),
// with loop-invariant sub-block scale indexing and narrow Q6_K scale loads.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "../src/kernel_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

namespace m2d {

constant constexpr uint kSimds = 8;
constant constexpr uint kCols = 32;
constant constexpr uint kRows = 16;

// Apple10/Apple11 matmul2d(16, 32, 16) lane quad coordinates (x in {0,4,8,12}, y in 0..7).
inline ushort2 lane_xy(ushort lane) {
  return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4,
                 ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <uint TYPE> struct FmtInfo;
template <> struct FmtInfo<GGML_Q8_0>   { static constexpr constant uint P0 = 32, P1 = 0, MB = 2, MG = 1, C0 = 8, C1 = 0; };
template <> struct FmtInfo<GGML_IQ4_XS> { static constexpr constant uint P0 = 16, P1 = 0, MB = 8, MG = 8, C0 = 4, C1 = 0; };
template <> struct FmtInfo<GGML_Q5_K>   { static constexpr constant uint P0 = 16, P1 = 4, MB = 16, MG = 8, C0 = 4, C1 = 1; };
template <> struct FmtInfo<GGML_Q6_K>   { static constexpr constant uint P0 = 16, P1 = 8, MB = 20, MG = 8, C0 = 4, C1 = 2; };
template <> struct FmtInfo<GGML_BF16>   { static constexpr constant uint P0 = 64, P1 = 0, MB = 0, MG = 1, C0 = 16, C1 = 0; };

// Per-format chunk decode to (lo, hi) half4.
// g0, g1, gm are pre-offset to (ptile, g, prow, chunk) outside the j=0..3 loop,
// and jg = (begin + sg) & 7 is invariant across the entire K loop (g steps by 8).
template <uint TYPE>
inline void decode_chunk(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg, ushort j,
                         threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi);

template <>
inline void decode_chunk<GGML_Q8_0>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const half d = *(device const half *)(gm + (8 * j) * 2);
  const uint2 q = *(device const uint2 *)(g0 + (8 * j) * 32);
  lo = half4(as_type<char4>(q.x)) * d;
  hi = half4(as_type<char4>(q.y)) * d;
}

template <>
inline void decode_chunk<GGML_IQ4_XS>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort jg,
                                      ushort j, threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi) {
  const uint q = *(device const uint *)(g0 + (8 * j) * 16);
  const uint2 mt = *(device const uint2 *)(gm + (8 * j) * 8);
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
  const uint w0 = *(device const uint *)(g0 + (8 * j) * 16);
  const uint b1 = g1[(8 * j) * 4];
  const uint4 hdr = *(device const uint4 *)(gm + (8 * j) * 16);
  uint sc, mn;
  if (jg < 4) {
    const uint sh = 8u * jg;
    sc = (hdr.y >> sh) & 63u;
    mn = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (jg - 4), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    mn = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const float s = float(as_type<half>(ushort(hdr.x & 0xFFFFu))) * float(sc);
  const float m = -float(as_type<half>(ushort(hdr.x >> 16))) * float(mn);
  const uint sp = (b1 & 0x55u) | ((b1 & 0xAAu) << 15);
  const uint4 q5 = ((uint4(w0) >> uint4(0, 4, 8, 12)) & 0x000F000Fu) |
                   (((uint4(sp) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4);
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
  const uint w0 = *(device const uint *)(g0 + (8 * j) * 16);
  const uint w1 = *(device const ushort *)(g1 + (8 * j) * 8);
  device const uchar *mp = gm + (8 * j) * 20;
  const ushort scPair = *(device const ushort *)(mp + 2u * jg);
  const float d = float(*(device const half *)(mp + 16));
  const float sLo = d * float(as_type<char>(uchar(scPair & 0xFFu)));
  const float sHi = d * float(as_type<char>(uchar(scPair >> 8)));
  const uint sp = (w1 & 0x3333u) | ((w1 & 0xCCCCu) << 14);
  const uint4 q6 = ((uint4(w0) >> uint4(0, 4, 8, 12)) & 0x000F000Fu) |
                   (((uint4(sp) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4);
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
  const uint4 q = *(device const uint4 *)(g0 + (8 * j) * 64);
  lo = half4(float4(as_type<bfloat4>(q.xy)));
  hi = half4(float4(as_type<bfloat4>(q.zw)));
}

inline float apply_hc_low(float v) {
  const float x = float(bfloat(v)) * 0.25f;
  return float(bfloat(x / (1.f + fast::exp2(-1.44269504089f * x))));
}

inline void write_output(device float *y, float v, uint accumulate, uint round) {
  const float o = accumulate ? *y + v : v;
  *y = round == 2 ? apply_hc_low(o) : (round ? float(bfloat(o)) : o);
}

// Exact 8 KB (ROW8=true) or exact 16 KB (ROW8=false) threadgroup storage:
// arrival and IQ4_XS lut share the fold buffer (disjoint lifetimes), avoiding >16 KB occupancy drop.
template <bool ROW8>
union FoldBuf {
  float parts[kSimds][ROW8 ? 8 : 16][kCols];
  half2 lut[256];
  uint arrival;
};

template <bool ROW8, class Acc>
inline void store_parts(thread const Acc &acc, threadgroup float (&parts)[kSimds][ROW8 ? 8 : 16][kCols], uint sg,
                        ushort2 xy) {
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
    parts[sg][xy.y][xy.x + i] = float(acc[i]);
    parts[sg][xy.y][xy.x + 16u + i] = float(acc[8u + i]);
    if constexpr (!ROW8) {
      parts[sg][xy.y + 8u][xy.x + i] = float(acc[4u + i]);
      parts[sg][xy.y + 8u][xy.x + 16u + i] = float(acc[12u + i]);
    }
  }
}

template <uint TYPE, bool X_BF16, bool ROW8>
inline void run_tile(device const uchar *wBase, ulong p1Off, ulong metaOff, device const bfloat *xBf,
                     device const float *xF32, device float *Y, device coherent(device) float *partials,
                     device atomic_uint *counters, uint K, uint N, uint rows, uint xStride, uint yStride,
                     uint accumulate, uint round, uint splits, uint tile, uint split, uint sg, uint lane,
                     threadgroup FoldBuf<ROW8> &fb) {
  const uint tid = sg * 32 + lane;
  if constexpr (TYPE == GGML_IQ4_XS) {
    fb.lut[tid] = half2(half(kIQ4NLValues[tid & 15]), half(kIQ4NLValues[tid >> 4]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  constexpr int kM = (ROW8 && X_BF16) ? 8 : 16;
  constexpr auto desc = matmul2d_descriptor(kM, kCols, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const ushort2 xy = lane_xy(ushort(lane));
  const ushort chunk = xy.x >> 2;
  const uint col0 = tile * kCols;
  const uint groups = K >> 5;
  const uint begin = split * groups / splits;
  const uint end = (split + 1) * groups / splits;
  const uint ptile = col0 >> 6;
  const uint prow = (col0 & 63) + xy.y;

  using FI = FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  const ushort jg = ushort((begin + sg) & 7u);
  device const uchar *c0 = wBase + (ulong(ptile) * groups * 64 + prow) * FI::P0 + chunk * FI::C0;
  device const uchar *c1 = wBase + p1Off + (ulong(ptile) * groups * 64 + prow) * FI::P1 + chunk * FI::C1;
  device const uchar *cm = wBase + metaOff + (ulong(ptile) * units * 64 + prow) * FI::MB;

  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();

  device bfloat *xBfMut = const_cast<device bfloat *>(xBf);
  const array<int, 2> stContig{1, int(xStride)};
  auto sampleA = tensor(xBfMut, extents<int, 16, kM>(), stContig);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

  const uint row0Idx = min(uint(xy.y), rows - 1u);
  const uint row1Idx = ROW8 ? 0u : min(uint(xy.y) + 8u, rows - 1u);
  device const float *xr0 = xF32 + ulong(row0Idx) * xStride + xy.x;
  device const float *xr1 = xF32 + ulong(row1Idx) * xStride + xy.x;

  for (uint g = begin + sg; g < end; g += kSimds) {
    device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      half4 lo, hi;
      decode_chunk<TYPE>(g0, g1, gm, jg, j, fb.lut, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        r0[4 * j + i] = lo[i];
        r1[4 * j + i] = hi[i];
      }
    }
    if constexpr (X_BF16) {
      auto a0 = tensor(xBfMut + g * 32, extents<int, 16, kM>(), stContig);
      auto a1 = tensor(xBfMut + g * 32 + 16, extents<int, 16, kM>(), stContig);
      op.run(a0, r0, acc);
      op.run(a1, r1, acc);
    } else {
      auto l0 = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
      auto l1 = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
      const bfloat4 b00 = bfloat4(*(device const float4 *)(xr0 + g * 32));
      const bfloat4 b10 = bfloat4(*(device const float4 *)(xr0 + g * 32 + 16));
      if constexpr (ROW8) {
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          l0[i] = b00[i];
          l0[4 + i] = 0.0bf;
          l1[i] = b10[i];
          l1[4 + i] = 0.0bf;
        }
      } else {
        const bfloat4 b01 = bfloat4(*(device const float4 *)(xr1 + g * 32));
        const bfloat4 b11 = bfloat4(*(device const float4 *)(xr1 + g * 32 + 16));
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          l0[i] = b00[i];
          l0[4 + i] = b01[i];
          l1[i] = b10[i];
          l1[4 + i] = b11[i];
        }
      }
      op.run(l0, r0, acc);
      op.run(l1, r1, acc);
    }
  }

  // Ensure all simdgroups finished reading fb.lut before overwriting fb.parts.
  if constexpr (TYPE == GGML_IQ4_XS) threadgroup_barrier(mem_flags::mem_threadgroup);

  store_parts<ROW8>(acc, fb.parts, sg, xy);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kOut = ROW8 ? 1u : 2u;
  float own[kOut];
#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint idx = tid + o * 256u;
    const uint row = idx >> 5;
    const uint col = idx & 31;
    if (row >= rows) continue;
    float sum = 0.0f;
    for (uint s = 0; s < kSimds; ++s) sum += fb.parts[s][row][col];
    own[o] = sum;
    if (splits > 1) {
      partials[(ulong(split) * rows + row) * N + col0 + col] = sum;
    } else {
      write_output(Y + ulong(row) * yStride + col0 + col, sum, accumulate, round);
    }
  }
  if (splits <= 1) return;

  device atomic_uint *counter = counters + tile;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) fb.arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (fb.arrival != splits - 1) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint idx = tid + o * 256u;
    const uint row = idx >> 5;
    const uint col = idx & 31;
    if (row >= rows) continue;
    float total = 0.0f;
    for (uint s = 0; s < splits; ++s) {
      total += (s == split) ? own[o] : partials[(ulong(s) * rows + row) * N + col0 + col];
    }
    write_output(Y + ulong(row) * yStride + col0 + col, total, accumulate, round);
  }
  if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

} // namespace m2d

// Single-matrix dense matmul2d kernel.
// Grid: (N / 32, splits, 1), Group: (256, 1, 1).
template <uint TYPE, bool X_BF16, bool ROW8>
kernel void dense_m2d(device const uchar *W [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                      device const float *xF32 [[buffer(2)]], device float *Y [[buffer(3)]],
                      device coherent(device) float *partials [[buffer(4)]],
                      device atomic_uint *counters [[buffer(5)]], constant DenseM2dArgs &a [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  m2d::run_tile<TYPE, X_BF16, ROW8>(W, a.p1Off, a.metaOff, xBf, xF32, Y, partials, counters, a.K, a.N, a.rows,
                                    a.xStride, a.yStride, a.accumulate, a.round, a.splits, tg.x, tg.y, sg, lane, fb);
}

// Fused 2-matrix dense matmul2d sharing X and K (splits = 1).
// Grid: (N0/32 + N1/32, 1, 1), Group: (256, 1, 1).
template <uint T0, uint T1, bool X_BF16, bool ROW8>
kernel void dense_m2d_pair(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                           device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                           device const bfloat *xBf [[buffer(4)]], device const float *xF32 [[buffer(5)]],
                           constant MultiM2dArgs &a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  const uint tgs0 = a.N[0] >> 5;
  if (tg < tgs0) {
    m2d::run_tile<T0, X_BF16, ROW8>(W0, a.p1Off[0], a.metaOff[0], xBf, xF32, Y0, nullptr, nullptr, a.K, a.N[0],
                                    a.rows, a.xStride, a.yStride[0], 0u, a.round[0], 1u, tg, 0u, sg, lane, fb);
  } else {
    m2d::run_tile<T1, X_BF16, ROW8>(W1, a.p1Off[1], a.metaOff[1], xBf, xF32, Y1, nullptr, nullptr, a.K, a.N[1],
                                    a.rows, a.xStride, a.yStride[1], 0u, a.round[1], 1u, tg - tgs0, 0u, sg, lane, fb);
  }
}

// Fused 3-matrix dense matmul2d sharing X and K (splits = 1).
// Grid: (N0/32 + N1/32 + N2/32, 1, 1), Group: (256, 1, 1).
template <uint T0, uint T1, uint T2, bool X_BF16, bool ROW8>
kernel void dense_m2d_triple(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                             device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                             device const uchar *W2 [[buffer(4)]], device float *Y2 [[buffer(5)]],
                             device const bfloat *xBf [[buffer(6)]], device const float *xF32 [[buffer(7)]],
                             constant MultiM2dArgs &a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  const uint tgs0 = a.N[0] >> 5;
  const uint tgs1 = a.N[1] >> 5;
  if (tg < tgs0) {
    m2d::run_tile<T0, X_BF16, ROW8>(W0, a.p1Off[0], a.metaOff[0], xBf, xF32, Y0, nullptr, nullptr, a.K, a.N[0],
                                    a.rows, a.xStride, a.yStride[0], 0u, a.round[0], 1u, tg, 0u, sg, lane, fb);
  } else if (tg < tgs0 + tgs1) {
    m2d::run_tile<T1, X_BF16, ROW8>(W1, a.p1Off[1], a.metaOff[1], xBf, xF32, Y1, nullptr, nullptr, a.K, a.N[1],
                                    a.rows, a.xStride, a.yStride[1], 0u, a.round[1], 1u, tg - tgs0, 0u, sg, lane, fb);
  } else {
    m2d::run_tile<T2, X_BF16, ROW8>(W2, a.p1Off[2], a.metaOff[2], xBf, xF32, Y2, nullptr, nullptr, a.K, a.N[2],
                                    a.rows, a.xStride, a.yStride[2], 0u, a.round[2], 1u, tg - tgs0 - tgs1, 0u, sg,
                                    lane, fb);
  }
}

// Fused HC down projection (K=8192, N=256) + hc_low: writes both float s.low and bfloat s.lowBf16.
// Exact 8 KB (ROW8) or 16 KB (ROW16) threadgroup memory.
// Grid: (N / 32, splits, 1), Group: (256, 1, 1).
template <uint TYPE, bool ROW8>
kernel void dense_m2d_hc_down_low(device const uchar *W [[buffer(0)]], device const float *xF32 [[buffer(1)]],
                                  device float *Y [[buffer(2)]], device bfloat *Ybf [[buffer(3)]],
                                  device coherent(device) float *partials [[buffer(4)]],
                                  device atomic_uint *counters [[buffer(5)]], constant DenseM2dArgs &a [[buffer(6)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  const uint tid = sg * 32 + lane;

  constexpr auto desc = matmul2d_descriptor(m2d::kRows, m2d::kCols, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const ushort2 xy = m2d::lane_xy(ushort(lane));
  const ushort chunk = xy.x >> 2;
  const uint col0 = tg.x * m2d::kCols;
  const uint groups = a.K >> 5;
  const uint begin = tg.y * groups / a.splits;
  const uint end = (tg.y + 1) * groups / a.splits;
  const uint ptile = col0 >> 6;
  const uint prow = (col0 & 63) + xy.y;

  using FI = m2d::FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  const ushort jg = ushort((begin + sg) & 7u);
  device const uchar *c0 = W + (ulong(ptile) * groups * 64 + prow) * FI::P0 + chunk * FI::C0;
  device const uchar *c1 = W + a.p1Off + (ulong(ptile) * groups * 64 + prow) * FI::P1 + chunk * FI::C1;
  device const uchar *cm = W + a.metaOff + (ulong(ptile) * units * 64 + prow) * FI::MB;

  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto l0 = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto l1 = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(l0), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

  const uint row0Idx = min(uint(xy.y), a.rows - 1u);
  const uint row1Idx = ROW8 ? 0u : min(uint(xy.y) + 8u, a.rows - 1u);
  device const float *xr0 = xF32 + ulong(row0Idx) * a.xStride + xy.x;
  device const float *xr1 = xF32 + ulong(row1Idx) * a.xStride + xy.x;

  for (uint g = begin + sg; g < end; g += m2d::kSimds) {
    device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      half4 lo, hi;
      m2d::decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        r0[4 * j + i] = lo[i];
        r1[4 * j + i] = hi[i];
      }
    }
    const bfloat4 b00 = bfloat4(*(device const float4 *)(xr0 + g * 32));
    const bfloat4 b10 = bfloat4(*(device const float4 *)(xr0 + g * 32 + 16));
    if constexpr (ROW8) {
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        l0[i] = b00[i];
        l0[4 + i] = 0.0bf;
        l1[i] = b10[i];
        l1[4 + i] = 0.0bf;
      }
    } else {
      const bfloat4 b01 = bfloat4(*(device const float4 *)(xr1 + g * 32));
      const bfloat4 b11 = bfloat4(*(device const float4 *)(xr1 + g * 32 + 16));
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        l0[i] = b00[i];
        l0[4 + i] = b01[i];
        l1[i] = b10[i];
        l1[4 + i] = b11[i];
      }
    }
    op.run(l0, r0, acc);
    op.run(l1, r1, acc);
  }

  m2d::store_parts<ROW8>(acc, fb.parts, sg, xy);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kOut = ROW8 ? 1u : 2u;
  float own[kOut];
#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint idx = tid + o * 256u;
    const uint row = idx >> 5;
    const uint col = idx & 31;
    if (row >= a.rows) continue;
    float sum = 0.0f;
    for (uint s = 0; s < m2d::kSimds; ++s) sum += fb.parts[s][row][col];
    own[o] = sum;
    if (a.splits > 1) {
      partials[(ulong(tg.y) * a.rows + row) * a.N + col0 + col] = sum;
    } else {
      const float x = float(bfloat(sum)) * 0.25f;
      const bfloat bv = bfloat(x / (1.f + fast::exp2(-1.44269504089f * x)));
      const ulong dst = ulong(row) * a.yStride + col0 + col;
      Y[dst] = float(bv);
      Ybf[dst] = bv;
    }
  }
  if (a.splits <= 1) return;

  device atomic_uint *counter = counters + tg.x;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) fb.arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (fb.arrival != a.splits - 1) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint idx = tid + o * 256u;
    const uint row = idx >> 5;
    const uint col = idx & 31;
    if (row >= a.rows) continue;
    float total = 0.0f;
    for (uint s = 0; s < a.splits; ++s) {
      total += (s == tg.y) ? own[o] : partials[(ulong(s) * a.rows + row) * a.N + col0 + col];
    }
    const float x = float(bfloat(total)) * 0.25f;
    const bfloat bv = bfloat(x / (1.f + fast::exp2(-1.44269504089f * x)));
    const ulong dst = ulong(row) * a.yStride + col0 + col;
    Y[dst] = float(bv);
    Ybf[dst] = bv;
  }
  if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

// Fused HC up projection (K=256, N=8192 = 4 streams x 2048) + hc_mix:
//   x[row][d] = bf16(sum_{st=0..3} N_in[row][st*2048+d] * sigm(bf16(g[row][st*2048+d])) * 0.25)
// Exact 8 KB (ROW8) or 16 KB (ROW16) threadgroup memory, single fold pass per stream.
// Grid: (2048 / 32 = 64, 1, 1), Group: (256, 1, 1). Each simdgroup handles 1 group (g = sg) of K=256.
template <uint TYPE, bool ROW8>
kernel void dense_m2d_hc_up_mix(device const uchar *W [[buffer(0)]], device const bfloat *lowBf [[buffer(1)]],
                                device const float *N_in [[buffer(2)]], device float *Y [[buffer(3)]],
                                device bfloat *Ybf [[buffer(4)]], constant DenseM2dArgs &a [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[m2d::kSimds][ROW8 ? 8 : 16][m2d::kCols];
  const uint tid = sg * 32 + lane;

  constexpr int kM = ROW8 ? 8 : 16;
  constexpr auto desc = matmul2d_descriptor(kM, m2d::kCols, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const ushort2 xy = m2d::lane_xy(ushort(lane));
  const ushort chunk = xy.x >> 2;
  const uint outCol0 = tg * m2d::kCols;
  const uint groups = a.K >> 5; // 8

  using FI = m2d::FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  const ushort jg = ushort(sg & 7u);

  device bfloat *xBfMut = const_cast<device bfloat *>(lowBf);
  const array<int, 2> stContig{1, int(a.xStride)};
  auto a0 = tensor(xBfMut + sg * 32, extents<int, 16, kM>(), stContig);
  auto a1 = tensor(xBfMut + sg * 32 + 16, extents<int, 16, kM>(), stContig);
  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();

  constexpr uint kOut = ROW8 ? 1u : 2u;
  float mixSum[kOut];
#pragma unroll
  for (uint o = 0; o < kOut; ++o) mixSum[o] = 0.0f;

  for (uint st = 0; st < 4; ++st) {
    const uint scol0 = st * 2048 + outCol0;
    const uint ptile = scol0 >> 6;
    const uint prow = (scol0 & 63) + xy.y;
    device const uchar *g0 = W + ((ulong(ptile) * groups + sg) * 64 + prow) * FI::P0 + chunk * FI::C0;
    device const uchar *g1 = W + a.p1Off + ((ulong(ptile) * groups + sg) * 64 + prow) * FI::P1 + chunk * FI::C1;
    device const uchar *gm = W + a.metaOff + ((ulong(ptile) * units + (sg / FI::MG)) * 64 + prow) * FI::MB;

    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(r0), float>();
#pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      half4 lo, hi;
      m2d::decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        r0[4 * j + i] = lo[i];
        r1[4 * j + i] = hi[i];
      }
    }
    op.run(a0, r0, acc);
    op.run(a1, r1, acc);

    if (st > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    m2d::store_parts<ROW8>(acc, parts, sg, xy);
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint o = 0; o < kOut; ++o) {
      const uint idx = tid + o * 256u;
      const uint row = idx >> 5;
      const uint col = idx & 31;
      if (row >= a.rows) continue;
      float total = 0.0f;
      for (uint s = 0; s < m2d::kSimds; ++s) total += parts[s][row][col];
      const float g = float(bfloat(total));
      mixSum[o] += N_in[ulong(row) * 8192 + scol0 + col] * (1.f / (1.f + fast::exp2(-1.44269504089f * g)));
    }
  }

#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint idx = tid + o * 256u;
    const uint row = idx >> 5;
    const uint col = idx & 31;
    if (row >= a.rows) continue;
    const bfloat bv = bfloat(mixSum[o] * 0.25f);
    const ulong dst = ulong(row) * 2048 + outCol0 + col;
    Y[dst] = float(bv);
    Ybf[dst] = bv;
  }
}

#define INST_M2D_HC_(T, R8, RSUF)                                                                             \
  template [[host_name("dense_m2d_hc_down_low_" #T "_" RSUF)]] kernel void dense_m2d_hc_down_low<T, R8>(      \
      device const uchar *, device const float *, device float *, device bfloat *,                            \
      device coherent(device) float *, device atomic_uint *, constant DenseM2dArgs &, uint2, uint, uint);     \
  template [[host_name("dense_m2d_hc_up_mix_" #T "_" RSUF)]] kernel void dense_m2d_hc_up_mix<T, R8>(          \
      device const uchar *, device const bfloat *, device const float *, device float *, device bfloat *,     \
      constant DenseM2dArgs &, uint, uint, uint);
#define INST_M2D_HC(T) INST_M2D_HC_(T, true, "r8") INST_M2D_HC_(T, false, "r16")

INST_M2D_HC(8)
INST_M2D_HC(30)

#define INST_M2D_(T, BF, SUF, R8, RSUF)                                                                       \
  template [[host_name("dense_m2d_" #T "_" SUF "_" RSUF)]] kernel void dense_m2d<T, BF, R8>(                  \
      device const uchar *, device const bfloat *, device const float *, device float *,                      \
      device coherent(device) float *, device atomic_uint *, constant DenseM2dArgs &, uint2, uint, uint);
#define INST_M2D(T)                       \
  INST_M2D_(T, true, "bf", true, "r8")    \
  INST_M2D_(T, true, "bf", false, "r16")  \
  INST_M2D_(T, false, "f32", true, "r8")  \
  INST_M2D_(T, false, "f32", false, "r16")

INST_M2D(8)
INST_M2D(13)
INST_M2D(14)
INST_M2D(23)
INST_M2D(30)

#define INST_M2D_PAIR_(A, B, BF, SUF, R8, RSUF)                                                               \
  template [[host_name("dense_m2d_pair_" #A "_" #B "_" SUF "_" RSUF)]] kernel void dense_m2d_pair<A, B, BF, R8>( \
      device const uchar *, device float *, device const uchar *, device float *, device const bfloat *,      \
      device const float *, constant MultiM2dArgs &, uint, uint, uint);
#define INST_M2D_PAIR(A, B)                       \
  INST_M2D_PAIR_(A, B, true, "bf", true, "r8")    \
  INST_M2D_PAIR_(A, B, true, "bf", false, "r16")  \
  INST_M2D_PAIR_(A, B, false, "f32", true, "r8")  \
  INST_M2D_PAIR_(A, B, false, "f32", false, "r16")

// GDN qkvGate + betaAlpha
INST_M2D_PAIR(13, 8)
INST_M2D_PAIR(23, 8)

#define INST_M2D_TRIPLE_(A, B, C, BF, SUF, R8, RSUF)                                                          \
  template [[host_name("dense_m2d_triple_" #A "_" #B "_" #C "_" SUF "_" RSUF)]] kernel void                   \
  dense_m2d_triple<A, B, C, BF, R8>(device const uchar *, device float *, device const uchar *, device float *, \
                                    device const uchar *, device float *, device const bfloat *,              \
                                    device const float *, constant MultiM2dArgs &, uint, uint, uint);
#define INST_M2D_TRIPLE(A, B, C)                       \
  INST_M2D_TRIPLE_(A, B, C, true, "bf", true, "r8")    \
  INST_M2D_TRIPLE_(A, B, C, true, "bf", false, "r16")  \
  INST_M2D_TRIPLE_(A, B, C, false, "f32", true, "r8")  \
  INST_M2D_TRIPLE_(A, B, C, false, "f32", false, "r16")

// Attn q + k + v
INST_M2D_TRIPLE(13, 14, 8)
INST_M2D_TRIPLE(23, 14, 8)
INST_M2D_TRIPLE(23, 13, 14)
INST_M2D_TRIPLE(23, 14, 14)
