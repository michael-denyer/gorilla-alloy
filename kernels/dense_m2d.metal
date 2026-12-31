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

// The products of one tile's columns over one split of K: `own` is the sum of row sg (and of row sg + 8) and column
// `lane`.
template <uint TYPE, bool X_BF16, bool ROW8>
inline void tile_sums(device const uchar *wBase, ulong p1Off, ulong metaOff, device const bfloat *xBf,
                      device const float *xF32, uint K, uint rows, uint xStride, uint splits, uint tile, uint split,
                      uint sg, uint lane, threadgroup FoldBuf<ROW8> &fb, thread float (&own)[ROW8 ? 1 : 2]) {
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

#pragma unroll
  for (uint o = 0; o < (ROW8 ? 1u : 2u); ++o) {
    own[o] = 0.0f;
    if (sg + 8u * o >= rows) continue;
    for (uint s = 0; s < kSimds; ++s) own[o] += fb.parts[s][sg + 8u * o][lane];
  }
}

template <uint TYPE, bool X_BF16, bool ROW8>
inline void run_tile(device const uchar *wBase, ulong p1Off, ulong metaOff, device const bfloat *xBf,
                     device const float *xF32, device float *Y, device coherent(device) float *partials,
                     device atomic_uint *counters, uint K, uint N, uint rows, uint xStride, uint yStride,
                     uint accumulate, uint round, uint splits, uint tile, uint split, uint sg, uint lane,
                     threadgroup FoldBuf<ROW8> &fb) {
  constexpr uint kOut = ROW8 ? 1u : 2u;
  const uint tid = sg * 32 + lane;
  const uint col0 = tile * kCols;
  float own[kOut];
  tile_sums<TYPE, X_BF16, ROW8>(wBase, p1Off, metaOff, xBf, xF32, K, rows, xStride, splits, tile, split, sg, lane, fb,
                                own);
#pragma unroll
  for (uint o = 0; o < kOut; ++o) {
    const uint row = sg + 8u * o;
    if (row >= rows) continue;
    if (splits > 1) partials[(ulong(split) * rows + row) * N + col0 + lane] = own[o];
    else write_output(Y + ulong(row) * yStride + col0 + lane, own[o], accumulate, round);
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
  const uint col0 = tg.x * m2d::kCols;
  const uint groups = a.K >> 5;
  const uint begin = tg.y * groups / a.splits;
  const uint end = (tg.y + 1) * groups / a.splits;
  const ushort jg = ushort((begin + sg) & 7u);
  const LaneWeights<TYPE> weights(W, W + a.p1Off, W + a.metaOff, col0, groups, xy);

  auto r0 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto r1 = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  device bfloat *xBfMut = const_cast<device bfloat *>(xBf);
  const array<int, 2> stContig{1, int(a.xStride)};
  auto sampleA = tensor(xBfMut, extents<int, 16, kM>(), stContig);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) acc[e] = 0.0f;

  for (uint g = begin + sg; g < end; g += m2d::kSimds) {
    weights.load(g, jg, r0, r1);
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
      Ybf[ulong(row) * a.yStride + col0 + col] = bfloat(silu(x));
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
    Ybf[ulong(row) * a.yStride + col0 + col] = bfloat(silu(x));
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
      mixSum[o] += float(N_in[ulong(row) * 8192 + scol0 + col]) * sigm(g);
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
  KERNEL("dense_m2d_hc_down_low_" #T "_" RSUF, dense_m2d_hc_down_low<T, R8>) \
  KERNEL("dense_m2d_hc_up_mix_" #T "_" RSUF, dense_m2d_hc_up_mix<T, R8>)
#define INST_M2D_HC(T) INST_M2D_HC_(T, true, "r8") INST_M2D_HC_(T, false, "r16")

INST_M2D_HC(8)
INST_M2D_HC(30)

#define INST_M2D_BF_(T, R8, RSUF)                                                                             \
  KERNEL("dense_m2d_" #T "_bf_" RSUF, dense_m2d_bf<T, R8>)
#define INST_M2D_BF(T) INST_M2D_BF_(T, true, "r8") INST_M2D_BF_(T, false, "r16")

#define INST_M2D_F32_(T, R8, RSUF)                                                                            \
  KERNEL("dense_m2d_" #T "_f32_" RSUF, dense_m2d_f32<T, R8>)
#define INST_M2D_F32(T) INST_M2D_F32_(T, true, "r8") INST_M2D_F32_(T, false, "r16")

INST_M2D_BF(13)
INST_M2D_BF(14)
INST_M2D_F32(30)

#define INST_M2D_PAIR_(A, B, R8, RSUF)                                                                        \
  KERNEL("dense_m2d_pair_" #A "_" #B "_bf_" RSUF, dense_m2d_pair<A, B, R8>)
#define INST_M2D_PAIR(A, B) INST_M2D_PAIR_(A, B, true, "r8") INST_M2D_PAIR_(A, B, false, "r16")

// GDN qkvGate + betaAlpha
INST_M2D_PAIR(13, 8)
INST_M2D_PAIR(23, 8)

#define INST_M2D_TRIPLE_(A, B, C, R8, RSUF)                                                                   \
  KERNEL("dense_m2d_triple_" #A "_" #B "_" #C "_bf_" RSUF, dense_m2d_triple<A, B, C, R8>)
#define INST_M2D_TRIPLE(A, B, C) INST_M2D_TRIPLE_(A, B, C, true, "r8") INST_M2D_TRIPLE_(A, B, C, false, "r16")

// Attn q + k + v
INST_M2D_TRIPLE(13, 14, 8)
INST_M2D_TRIPLE(23, 14, 8)
INST_M2D_TRIPLE(23, 13, 14)
INST_M2D_TRIPLE(23, 14, 14)

// The output head for greedy decoding: each row's best token, without reading most of the weights' lower bits.
//
// With w a token's weights, u the same weights from the upper 4 bits of their codes and x a row's hidden state,
//   x.w <= x.u + |x| |w - u|
// so a token whose right-hand side is below another token's logit isn't the best. head_screen computes both parts of it
// for each tile of 32 tokens. head_seeds picks each row's tile with the highest x.u and head_rescore computes its
// logits. head_candidates lists the tiles whose bound reaches them, and head_rescore and head_argmax finish with those.
kernel void head_row_norms(device const bfloat4 *x [[buffer(0)]], device float *norms [[buffer(1)]],
                           constant DenseM2dArgs &a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  float sum = 0.0f;
  for (uint i = lane; i < a.K / 4u; i += 32u) {
    const float4 v = float4(x[row * (a.xStride / 4u) + i]);
    sum += dot(v, v);
  }
  sum = simd_sum(sum);
  // The squares and products of a tiny state may round to 0. Its bounds are then too high for any tile to be left out.
  if (simd_is_first()) norms[row] = sum < 1e-12f ? 1e30f : sqrt(sum) * 1.00001f;
}

template <bool ROW8>
kernel void head_screen(device const uchar *W [[buffer(0)]], device const bfloat *x [[buffer(1)]],
                        device const float *norms [[buffer(2)]], device const float *errorNorms [[buffer(3)]],
                        device HeadBound *bounds [[buffer(4)]], constant DenseM2dArgs &a [[buffer(5)]],
                        uint tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  float own[ROW8 ? 1 : 2];
  m2d::tile_sums<kQ6Upper, true, ROW8>(W, a.p1Off, a.metaOff, x, nullptr, a.K, a.rows, a.xStride, 1u, tile, 0u, sg,
                                       lane, fb, own);
  const float errorNorm = errorNorms[tile * m2d::kCols + lane];
#pragma unroll
  for (uint o = 0; o < (ROW8 ? 1u : 2u); ++o) {
    const uint row = sg + 8u * o;
    if (row >= a.rows) continue;
    const HeadBound b{simd_max(own[o]), simd_max(own[o] + errorNorm * norms[row])};
    if (simd_is_first()) bounds[row * (a.N / m2d::kCols) + tile] = b;
  }
}

kernel void head_seeds(device const HeadBound *bounds [[buffer(0)]], device uint *tiles [[buffer(1)]],
                       device uint *groups [[buffer(2)]], constant DenseM2dArgs &a [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup HeadScore part[32];
  float best = -INFINITY;
  uint tile = 0;
  const uint count = a.N / m2d::kCols;
  for (uint t = tid; t < count; t += 1024u) {
    const float b = bounds[row * count + t].best;
    if (b > best) best = b, tile = t;
  }
  const float top = simd_max(best);
  tile = simd_min(select(0xFFFFFFFFu, tile, best == top));
  if (simd_is_first()) part[sg] = {top, tile};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  HeadScore all = part[0];
  for (uint s = 1; s < 32u; ++s)
    if (part[s].logit > all.logit) all = part[s];
  tiles[row] = min(all.token, count - 1u); // no tile has a number where the state holds NaN
  if (row == 0) groups[0] = 0u, groups[1] = 1u, groups[2] = 1u;
}

template <bool ROW8>
kernel void head_rescore(device const uchar *W [[buffer(0)]], device const bfloat *x [[buffer(1)]],
                         device const uint *tiles [[buffer(2)]], device HeadScore *scores [[buffer(3)]],
                         constant DenseM2dArgs &a [[buffer(4)]], uint slot [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup m2d::FoldBuf<ROW8> fb;
  float own[ROW8 ? 1 : 2];
  const uint tile = tiles[slot];
  m2d::tile_sums<GGML_Q6_K, true, ROW8>(W, a.p1Off, a.metaOff, x, nullptr, a.K, a.rows, a.xStride, 1u, tile, 0u, sg,
                                        lane, fb, own);
#pragma unroll
  for (uint o = 0; o < (ROW8 ? 1u : 2u); ++o) {
    const uint row = sg + 8u * o;
    if (row >= a.rows) continue;
    const float top = simd_max(own[o]);
    const uint token = tile * m2d::kCols + simd_min(select(31u, lane, own[o] == top));
    if (simd_is_first()) scores[slot * kTreeRows + row] = {top, token};
  }
}

kernel void head_candidates(device const HeadBound *bounds [[buffer(0)]], device const HeadScore *seeds [[buffer(1)]],
                            device uint *tiles [[buffer(2)]], device atomic_uint *groups [[buffer(3)]],
                            constant DenseM2dArgs &a [[buffer(4)]], uint tile [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  static_assert(kTreeRows <= 32, "head_candidates reduces seeds across one simdgroup");
  const uint count = a.N / m2d::kCols;
  bool open = false;
  for (uint r = 0; r < a.rows; ++r) {
    const float low = simd_max(lane < a.rows ? seeds[lane * kTreeRows + r].logit : -INFINITY);
    open = open || !(bounds[r * count + tile].bound < low);
  }
  if (open) tiles[atomic_fetch_add_explicit(groups, 1u, memory_order_relaxed)] = tile;
}

kernel void head_argmax(device const HeadScore *scores [[buffer(0)]], device const HeadScore *seeds [[buffer(1)]],
                        device const uint *groups [[buffer(2)]], device uint *argmax [[buffer(3)]],
                        constant DenseM2dArgs &a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup HeadScore part[8];
  HeadScore best{-INFINITY, 0xFFFFFFFFu};
  if (tid < a.rows) {
    const HeadScore sc = seeds[tid * kTreeRows + row];
    if (sc.logit > best.logit || (sc.logit == best.logit && sc.token < best.token)) best = sc;
  }
  for (uint s = tid; s < groups[0]; s += 256u) {
    const HeadScore c = scores[s * kTreeRows + row];
    if (c.logit > best.logit || (c.logit == best.logit && c.token < best.token)) best = c;
  }
  const float top = simd_max(best.logit);
  const uint token = simd_min(select(0xFFFFFFFFu, best.token, best.logit == top));
  if (simd_is_first()) part[sg] = {top, token};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  best = part[0];
  for (uint s = 1; s < 8u; ++s)
    if (part[s].logit > best.logit || (part[s].logit == best.logit && part[s].token < best.token)) best = part[s];
  argmax[row] = best.token;
}

KERNEL("head_screen_r8", head_screen<true>)
KERNEL("head_screen_r16", head_screen<false>)
KERNEL("head_rescore_r8", head_rescore<true>)
KERNEL("head_rescore_r16", head_rescore<false>)
