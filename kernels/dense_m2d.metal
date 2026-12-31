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
#include "common.h"
#include "dense_decode.h"
#include "../src/kernel_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

namespace m2d {

constant constexpr uint kSimds = 8;
constant constexpr uint kCols = 32;

inline void write_output(device float *y, float v, uint accumulate, uint round) {
  const float o = accumulate ? *y + v : v;
  *y = round ? float(bfloat(o)) : o;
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

  const ushort2 xy = lane_quad(ushort(lane));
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

  // jg is invariant across the K loop (g steps by 8); hoist Q5_K's sub-block branch out of the loop.
  const auto run_k = [&](auto jgLt4) {
    for (uint g = begin + sg; g < end; g += kSimds) {
      device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
      device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
      device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        half4 lo, hi;
        if constexpr (TYPE == GGML_Q5_K) decode_q5k(decltype(jgLt4)::value, g0, g1, gm, jg, j, lo, hi);
        else decode_chunk<TYPE>(g0, g1, gm, jg, j, fb.lut, lo, hi);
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
  };
  if (TYPE != GGML_Q5_K || jg < 4) run_k(true_type{});
  else run_k(false_type{});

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

// Single-matrix dense matmul2d kernels (BF16 or F32 activations).
// Grid: (N / 32, splits, 1), Group: (256, 1, 1).
template <uint TYPE, bool ROW8>
kernel void dense_m2d_bf(device const uchar *W [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                         device float *Y [[buffer(2)]], device coherent(device) float *partials [[buffer(3)]],
                         device atomic_uint *counters [[buffer(4)]], constant DenseM2dArgs &a [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  m2d::run_tile<TYPE, true, ROW8>(W, a.p1Off, a.metaOff, xBf, nullptr, Y, partials, counters, a.K, a.N, a.rows,
                                  a.xStride, a.yStride, a.accumulate, a.round, a.splits, tg.x, tg.y, sg, lane, fb);
}

template <uint TYPE, bool ROW8>
kernel void dense_m2d_f32(device const uchar *W [[buffer(0)]], device const float *xF32 [[buffer(1)]],
                          device float *Y [[buffer(2)]], device coherent(device) float *partials [[buffer(3)]],
                          device atomic_uint *counters [[buffer(4)]], constant DenseM2dArgs &a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  m2d::run_tile<TYPE, false, ROW8>(W, a.p1Off, a.metaOff, nullptr, xF32, Y, partials, counters, a.K, a.N, a.rows,
                                   a.xStride, a.yStride, a.accumulate, a.round, a.splits, tg.x, tg.y, sg, lane, fb);
}

// Fused 2-matrix dense matmul2d sharing X and K (splits = 1).
// Grid: (N0/32 + N1/32, 1, 1), Group: (256, 1, 1).
template <uint T0, uint T1, bool ROW8>
kernel void dense_m2d_pair(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                           device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                           device const bfloat *xBf [[buffer(4)]], constant MultiM2dArgs &a [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  const uint tgs0 = a.N[0] >> 5;
  if (tg < tgs0) {
    m2d::run_tile<T0, true, ROW8>(W0, a.p1Off[0], a.metaOff[0], xBf, nullptr, Y0, nullptr, nullptr, a.K, a.N[0],
                                  a.rows, a.xStride, a.yStride[0], 0u, a.round[0], 1u, tg, 0u, sg, lane, fb);
  } else {
    m2d::run_tile<T1, true, ROW8>(W1, a.p1Off[1], a.metaOff[1], xBf, nullptr, Y1, nullptr, nullptr, a.K, a.N[1],
                                  a.rows, a.xStride, a.yStride[1], 0u, a.round[1], 1u, tg - tgs0, 0u, sg, lane, fb);
  }
}

// Fused 3-matrix dense matmul2d sharing X and K (splits = 1).
// Grid: (N0/32 + N1/32 + N2/32, 1, 1), Group: (256, 1, 1).
template <uint T0, uint T1, uint T2, bool ROW8>
kernel void dense_m2d_triple(device const uchar *W0 [[buffer(0)]], device float *Y0 [[buffer(1)]],
                             device const uchar *W1 [[buffer(2)]], device float *Y1 [[buffer(3)]],
                             device const uchar *W2 [[buffer(4)]], device float *Y2 [[buffer(5)]],
                             device const bfloat *xBf [[buffer(6)]], constant MultiM2dArgs &a [[buffer(7)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  const uint tgs0 = a.N[0] >> 5;
  const uint tgs1 = a.N[1] >> 5;
  if (tg < tgs0) {
    m2d::run_tile<T0, true, ROW8>(W0, a.p1Off[0], a.metaOff[0], xBf, nullptr, Y0, nullptr, nullptr, a.K, a.N[0],
                                  a.rows, a.xStride, a.yStride[0], 0u, a.round[0], 1u, tg, 0u, sg, lane, fb);
  } else if (tg < tgs0 + tgs1) {
    m2d::run_tile<T1, true, ROW8>(W1, a.p1Off[1], a.metaOff[1], xBf, nullptr, Y1, nullptr, nullptr, a.K, a.N[1],
                                  a.rows, a.xStride, a.yStride[1], 0u, a.round[1], 1u, tg - tgs0, 0u, sg, lane, fb);
  } else {
    m2d::run_tile<T2, true, ROW8>(W2, a.p1Off[2], a.metaOff[2], xBf, nullptr, Y2, nullptr, nullptr, a.K, a.N[2],
                                  a.rows, a.xStride, a.yStride[2], 0u, a.round[2], 1u, tg - tgs0 - tgs1, 0u, sg,
                                  lane, fb);
  }
}

// Fused HC down projection (K=8192, N=256) + hc_low: writes s.lowBf16.
// Exact 8 KB (ROW8) or 16 KB (ROW16) threadgroup memory. xBf must hold at least kM rows (8 or 16) at xStride.
// Grid: (N / 32, splits, 1), Group: (256, 1, 1).
template <uint TYPE, bool ROW8>
kernel void dense_m2d_hc_down_low(device const uchar *W [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                                  device bfloat *Ybf [[buffer(2)]],
                                  device coherent(device) float *partials [[buffer(3)]],
                                  device atomic_uint *counters [[buffer(4)]], constant DenseM2dArgs &a [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  const uint tid = sg * 32 + lane;

  constexpr int kM = ROW8 ? 8 : 16;
  constexpr auto desc = matmul2d_descriptor(kM, m2d::kCols, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const ushort2 xy = lane_quad(ushort(lane));
  const ushort chunk = xy.x >> 2;
  const uint col0 = tg.x * m2d::kCols;
  const uint groups = a.K >> 5;
  const uint begin = tg.y * groups / a.splits;
  const uint end = (tg.y + 1) * groups / a.splits;
  const uint ptile = col0 >> 6;
  const uint prow = (col0 & 63) + xy.y;

  using FI = FmtInfo<TYPE>;
  const uint units = groups / FI::MG;
  const ushort jg = ushort((begin + sg) & 7u);
  device const uchar *c0 = W + (ulong(ptile) * groups * 64 + prow) * FI::P0 + chunk * FI::C0;
  device const uchar *c1 = W + a.p1Off + (ulong(ptile) * groups * 64 + prow) * FI::P1 + chunk * FI::C1;
  device const uchar *cm = W + a.metaOff + (ulong(ptile) * units * 64 + prow) * FI::MB;

  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  device bfloat *xBfMut = const_cast<device bfloat *>(xBf);
  const array<int, 2> stContig{1, int(a.xStride)};
  auto sampleA = tensor(xBfMut, extents<int, 16, kM>(), stContig);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

  for (uint g = begin + sg; g < end; g += m2d::kSimds) {
    device const uchar *g0 = c0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = c1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = cm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      half4 lo, hi;
      decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        r0[4 * j + i] = lo[i];
        r1[4 * j + i] = hi[i];
      }
    }
    auto a0 = tensor(xBfMut + g * 32, extents<int, 16, kM>(), stContig);
    auto a1 = tensor(xBfMut + g * 32 + 16, extents<int, 16, kM>(), stContig);
    op.run(a0, r0, acc);
    op.run(a1, r1, acc);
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
      Ybf[ulong(row) * a.yStride + col0 + col] = bfloat(x / (1.f + fast::exp2(-kLog2e * x)));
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
    Ybf[ulong(row) * a.yStride + col0 + col] = bfloat(x / (1.f + fast::exp2(-kLog2e * x)));
  }
  if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

// Fused HC up projection (K=256, N=8192 = 4 streams x 2048) + mix:
//   x[row][d] = bf16(sum_{st=0..3} N_in[row][st*2048+d] * sigm(bf16(g[row][st*2048+d])) * 0.25)
// Exact 8 KB (ROW8) or 16 KB (ROW16) threadgroup memory, single fold pass per stream.
// Grid: (2048 / 32 = 64, 1, 1), Group: (256, 1, 1). Each simdgroup handles 1 group (g = sg) of K=256.
template <uint TYPE, bool ROW8>
kernel void dense_m2d_hc_up_mix(device const uchar *W [[buffer(0)]], device const bfloat *lowBf [[buffer(1)]],
                                device const bfloat *N_in [[buffer(2)]], device bfloat *Ybf [[buffer(3)]],
                                constant DenseM2dArgs &a [[buffer(4)]],
                                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[m2d::kSimds][ROW8 ? 8 : 16][m2d::kCols];
  const uint tid = sg * 32 + lane;

  constexpr int kM = ROW8 ? 8 : 16;
  constexpr auto desc = matmul2d_descriptor(kM, m2d::kCols, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const ushort2 xy = lane_quad(ushort(lane));
  const ushort chunk = xy.x >> 2;
  const uint outCol0 = tg * m2d::kCols;
  const uint groups = a.K >> 5; // 8

  using FI = FmtInfo<TYPE>;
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
      decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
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
      mixSum[o] += float(N_in[ulong(row) * 8192 + scol0 + col]) * (1.f / (1.f + fast::exp2(-kLog2e * g)));
    }
  }

#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint idx = tid + o * 256u;
    const uint row = idx >> 5;
    const uint col = idx & 31;
    if (row >= a.rows) continue;
    const bfloat bv = bfloat(mixSum[o] * 0.25f);
    Ybf[ulong(row) * 2048 + outCol0 + col] = bv;
  }
}

#define INST_M2D_HC_(T, R8, RSUF)                                                                             \
  template [[host_name("dense_m2d_hc_down_low_" #T "_" RSUF)]] kernel void dense_m2d_hc_down_low<T, R8>(      \
      device const uchar *, device const bfloat *, device bfloat *,                                           \
      device coherent(device) float *, device atomic_uint *, constant DenseM2dArgs &, uint2, uint, uint);     \
  template [[host_name("dense_m2d_hc_up_mix_" #T "_" RSUF)]] kernel void dense_m2d_hc_up_mix<T, R8>(          \
      device const uchar *, device const bfloat *, device const bfloat *, device bfloat *,                    \
      constant DenseM2dArgs &, uint, uint, uint);
#define INST_M2D_HC(T) INST_M2D_HC_(T, true, "r8") INST_M2D_HC_(T, false, "r16")

INST_M2D_HC(8)
INST_M2D_HC(30)

#define INST_M2D_BF_(T, R8, RSUF)                                                                             \
  template [[host_name("dense_m2d_" #T "_bf_" RSUF)]] kernel void dense_m2d_bf<T, R8>(                        \
      device const uchar *, device const bfloat *, device float *,                                            \
      device coherent(device) float *, device atomic_uint *, constant DenseM2dArgs &, uint2, uint, uint);
#define INST_M2D_BF(T) INST_M2D_BF_(T, true, "r8") INST_M2D_BF_(T, false, "r16")

#define INST_M2D_F32_(T, R8, RSUF)                                                                            \
  template [[host_name("dense_m2d_" #T "_f32_" RSUF)]] kernel void dense_m2d_f32<T, R8>(                      \
      device const uchar *, device const float *, device float *,                                             \
      device coherent(device) float *, device atomic_uint *, constant DenseM2dArgs &, uint2, uint, uint);
#define INST_M2D_F32(T) INST_M2D_F32_(T, true, "r8") INST_M2D_F32_(T, false, "r16")

INST_M2D_BF(13)
INST_M2D_BF(14)
INST_M2D_F32(30)

#define INST_M2D_PAIR_(A, B, R8, RSUF)                                                                        \
  template [[host_name("dense_m2d_pair_" #A "_" #B "_bf_" RSUF)]] kernel void dense_m2d_pair<A, B, R8>(       \
      device const uchar *, device float *, device const uchar *, device float *, device const bfloat *,      \
      constant MultiM2dArgs &, uint, uint, uint);
#define INST_M2D_PAIR(A, B) INST_M2D_PAIR_(A, B, true, "r8") INST_M2D_PAIR_(A, B, false, "r16")

// GDN qkvGate + betaAlpha
INST_M2D_PAIR(13, 8)
INST_M2D_PAIR(23, 8)

#define INST_M2D_TRIPLE_(A, B, C, R8, RSUF)                                                                   \
  template [[host_name("dense_m2d_triple_" #A "_" #B "_" #C "_bf_" RSUF)]] kernel void                        \
  dense_m2d_triple<A, B, C, R8>(device const uchar *, device float *, device const uchar *, device float *,   \
                                device const uchar *, device float *, device const bfloat *,                  \
                                constant MultiM2dArgs &, uint, uint, uint);
#define INST_M2D_TRIPLE(A, B, C) INST_M2D_TRIPLE_(A, B, C, true, "r8") INST_M2D_TRIPLE_(A, B, C, false, "r16")

// Attn q + k + v
INST_M2D_TRIPLE(13, 14, 8)
INST_M2D_TRIPLE(23, 14, 8)
INST_M2D_TRIPLE(23, 13, 14)
INST_M2D_TRIPLE(23, 14, 14)
