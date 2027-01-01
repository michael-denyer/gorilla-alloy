// Chunked prefill Hyper-Connection down and up-mix projections (BF16/Q8_0 K-split and zero-barrier INT8 paths).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "common.h"
#include "dense_decode.h"
#include "prefill_args.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

// K-split HC down projection (K=8192, N=256) + hc_low: 8 SGs split K=8192 over 16x32 (TWO=false) or 32x32 (TWO=true).
// Grid: (N / 32, ceil(rows / (TWO ? 32 : 16)), 1), Group: (256, 1, 1).
template <uint TYPE, bool TWO>
kernel void prefill_hc_down_ksplit_t(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                     device const uchar *meta [[buffer(2)]], device const bfloat *xBf [[buffer(3)]],
                                     device bfloat *Y [[buffer(4)]], constant PrefillDenseArgs &a [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8][16][32];
  const uint tid = sg * 32u + lane;
  const uint mBase = tg.y * (TWO ? 32u : 16u);
  if (mBase >= a.rows) return;
  const uint col0 = tg.x * 32u;
  const ushort2 xy = lane_quad(ushort(lane));
  const uint groups = a.K >> 5;
  const LaneWeights<TYPE> weights(p0, p1, meta, col0, groups, xy);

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
  for (ushort e = 0; e < 16; ++e) {
    acc0[e] = 0.0f;
    if constexpr (TWO) acc1[e] = 0.0f;
  }
  const bool hasM1 = TWO && (mBase + 16u < a.rows);

  const ushort jg = ushort(sg & 7u);
  for (uint g = sg; g < groups; g += 8u) {
    weights.load(g, jg, r0, r1);
    auto a0 = tensor(x0 + g * 32u, extents<int, 16, 16>(), stContig);
    auto a1 = tensor(x0 + g * 32u + 16u, extents<int, 16, 16>(), stContig);
    op.run(a0, r0, acc0);
    op.run(a1, r1, acc0);
    if constexpr (TWO) {
      if (hasM1) {
        auto b0 = tensor(x1 + g * 32u, extents<int, 16, 16>(), stContig);
        auto b1 = tensor(x1 + g * 32u + 16u, extents<int, 16, 16>(), stContig);
        op.run(b0, r0, acc1);
        op.run(b1, r1, acc1);
      }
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
      Y[ulong(mb + r) * a.yStride + col0 + col] = bfloat(silu(x));
    }
  };
  reduceOut(mBase, acc0);
  if constexpr (TWO) {
    if (hasM1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      reduceOut(mBase + 16u, acc1);
    }
  }
}

// K-split HC down projection (K=8192, N=256) reading nBf ONCE across all 256 cols (8 SGs x 32 cols/SG).
// Fused last-TG atomic reduction writes lowBf directly.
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
  const ushort2 xy = lane_quad(ushort(lane));
  const uint groups = a.K >> 5;
  const uint gPer = groups / a.kSplit;
  const uint gStart = tg.x * gPer;
  const uint gEnd = (tg.x + 1u == a.kSplit) ? groups : (gStart + gPer);
  const LaneWeights<TYPE> weights(p0, p1, meta, col0, groups, xy);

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
    weights.load(g, ushort(g & 7u), r0, r1);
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
        bfloat4(bfloat(silu(x.x)), bfloat(silu(x.y)),
                bfloat(silu(x.z)), bfloat(silu(x.w)));
  }
  if (tid == 0u) atomic_store_explicit(done + tg.y, 0u, memory_order_relaxed);
}

// HC up projection (K=256, N=8192) + mix over the four streams, single-SG (zero TG mem, zero barriers).
template <uint TYPE, bool TWO, class LoadN>
__attribute__((always_inline)) inline void hc_up_mix(device const uchar *p0, device const uchar *meta,
                                                     device const bfloat *lowBf, device bfloat *xBf, uint rows, uint2 tg,
                                                     uint lane, LoadN loadN, thread float (&mix0)[16],
                                                     thread float (&mix1)[16]) {
  using F = FmtInfo<TYPE>;
  static_assert(F::MG == 1u, "hc_up_mix requires MG == 1");
  const uint mBase = tg.y * (TWO ? 32u : 16u), d0 = tg.x * 32u;
  const ushort2 xy = lane_quad(ushort(lane));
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
  using Acc = decltype(op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(r0), float>());
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    mix0[e] = 0.f;
    if constexpr (TWO) mix1[e] = 0.f;
  }
  const bool hasM1 = TWO && (mBase + 16u < rows);
  typename F::SuperMeta dummy{0u};

  const auto accumRow = [&](uint row, uint col, ushort e, thread const Acc &acc, thread float *mix) {
    if (row >= rows) return;
    float4 n0, n1;
    loadN(row, col, n0, n1);
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) mix[e + i] += n0[i] * sigm(float(bfloat(acc[e + i])));
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) mix[e + 8u + i] += n1[i] * sigm(float(bfloat(acc[e + 8u + i])));
  };
  const auto accumMix = [&](uint row, uint col, thread const Acc &acc, thread float *mix) {
    accumRow(row, col, 0u, acc, mix);
    accumRow(row + 8u, col, 4u, acc, mix);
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
        F::decode(g0 + 8u * j * F::P0, nullptr, gm + 8u * j * F::MB, dummy, 0u, lo, hi);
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
    accumMix(mBase + xy.y, col0 + xy.x, acc0, mix0);
    if constexpr (TWO) {
      if (hasM1) accumMix(mBase + 16u + xy.y, col0 + xy.x, acc1, mix1);
    }
  }
  const auto storeRow = [&](uint row, thread const float *m) {
    if (row >= rows) return;
    device bfloat *d = xBf + ulong(row) * 2048u + d0 + xy.x;
    *(device bfloat4 *)d = bfloat4(bfloat(m[0] * 0.25f), bfloat(m[1] * 0.25f), bfloat(m[2] * 0.25f), bfloat(m[3] * 0.25f));
    *(device bfloat4 *)(d + 16u) =
        bfloat4(bfloat(m[8] * 0.25f), bfloat(m[9] * 0.25f), bfloat(m[10] * 0.25f), bfloat(m[11] * 0.25f));
  };
  storeRow(mBase + xy.y, mix0);
  storeRow(mBase + xy.y + 8u, mix0 + 4);
  if constexpr (TWO) {
    storeRow(mBase + xy.y + 16u, mix1);
    storeRow(mBase + xy.y + 24u, mix1 + 4);
  }
}

template <uint TYPE, bool TWO>
kernel void prefill_hc_up_mix_sg(device const uchar *p0 [[buffer(0)]], device const uchar *p1 [[buffer(1)]],
                                 device const uchar *meta [[buffer(2)]], device const bfloat *lowBf [[buffer(3)]],
                                 device const bfloat *nBf [[buffer(4)]], device bfloat *xBf [[buffer(5)]],
                                 constant PrefillDenseArgs &a [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)p1;
  if (tg.y * (TWO ? 32u : 16u) >= a.rows) return;
  const auto loadN = [&](uint r, uint col, thread float4 &n0, thread float4 &n1) {
    device const bfloat *nr = nBf + ulong(r) * 8192u + col;
    n0 = float4(*(device const bfloat4 *)nr);
    n1 = float4(*(device const bfloat4 *)(nr + 16u));
  };
  float mix0[16], mix1[16];
  hc_up_mix<TYPE, TWO>(p0, meta, lowBf, xBf, a.rows, tg, lane, loadN, mix0, mix1);
}

// Zero-barrier INT8 Q8_0 HC down + INT8 HC up+mix.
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
  const ushort2 xy = lane_quad(ushort(lane));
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
        bfloat4(bfloat(silu(x.x)), bfloat(silu(x.y)),
                bfloat(silu(x.z)), bfloat(silu(x.w)));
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

// HC up+mix reading int8 nCodes/nScales directly AND fusing tiled INT8 quantization of xBf.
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
  const auto loadN = [&](uint r, uint col, thread float4 &n0, thread float4 &n1) {
    device const char *nr = nCodes + ulong(r) * 8192u + col;
    const float sc = nScales[ulong(r) * 256u + (col >> 5)];
    n0 = float4(*(device const char4 *)nr) * sc;
    n1 = float4(*(device const char4 *)(nr + 16u)) * sc;
  };
  float mix0[16], mix1[16];
  hc_up_mix<GGML_Q8_0, true>(p0, meta, lowBf, xBf, a.rows, tg, lane, loadN, mix0, mix1);
  struct QRow { uint q0, q1; float sc, tm; };
  const ushort2 xy = lane_quad(ushort(lane));
  const auto quantRow = [&](uint row, thread const float *m4) -> QRow {
    const bool ok = mBase + row + xy.y < a.rows;
    const float4 v0 = ok ? float4(m4[0], m4[1], m4[2], m4[3]) * 0.25f : float4(0.f);
    const float4 v1 = ok ? float4(m4[8], m4[9], m4[10], m4[11]) * 0.25f : float4(0.f);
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
  const QRow q0 = quantRow(0u, mix0), q1 = quantRow(8u, mix0 + 4), q2 = quantRow(16u, mix1), q3 = quantRow(24u, mix1 + 4);
  const ulong sAt = (ulong(tg.y) * 64u + tg.x) * 8u + xy.y;
  const ulong cBase = sAt * 8u + ulong(xy.x >> 2) * 2u;
  i8Codes[cBase] = uint4(q0.q0, q1.q0, q2.q0, q3.q0);
  i8Codes[cBase + 1u] = uint4(q0.q1, q1.q1, q2.q1, q3.q1);
  if ((lane & 9u) == 0u) {
    i8Scales[sAt] = float4(q0.sc, q1.sc, q2.sc, q3.sc);
    i8Terms[sAt] = bfloat4(bfloat(q0.tm), bfloat(q1.tm), bfloat(q2.tm), bfloat(q3.tm));
  }
}

#define DEF_PHC_DOWN_KSPLIT(T) KERNEL("prefill_hc_down_ksplit_" #T, prefill_hc_down_ksplit_t<T, false>) \
  KERNEL("prefill_hc_down_ksplit_m2_" #T, prefill_hc_down_ksplit_t<T, true>) \
  KERNEL("prefill_hc_down_n256_ks_" #T, prefill_hc_down_n256_ks<T>)
DEF_PHC_DOWN_KSPLIT(8)
DEF_PHC_DOWN_KSPLIT(30)

#define DEF_PHC_UP(T) KERNEL("prefill_hc_up_mix_sg1_" #T, prefill_hc_up_mix_sg<T, false>) \
  KERNEL("prefill_hc_up_mix_sg2_" #T, prefill_hc_up_mix_sg<T, true>)
DEF_PHC_UP(8)
DEF_PHC_UP(30)
