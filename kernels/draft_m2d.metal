// The DFlash2 draft (docs/spec/quant_draft_verify.md §2) on Metal 4 matmul2d(8 or 16, 32, 16), with BF16 activations
// and 4-bit weights: AF4G64 body, AF4G32 head.
// Lane quad mapping for Apple10 matmul2d(16, 32, 16) follows splash
// (https://github.com/incoai/splash, Apache-2.0, runtime/metal/kernels/common/matmul_lanes.h).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "common.h"
#include "../src/kernel_args.h"

using namespace metal;
using namespace mpp::tensor_ops;

// AF4G64 super-tile [N/32][K/64] (1152 bytes each = 4.5 bpw):
//   [0..127]    uint meta[32]        half scale (lo16), half bias (hi16) per col
//   [128..1151] uint codes[2][4][32] [half 0..1][chunk 0..3][col 0..31], 8 nibbles/uint
//
// Each threadgroup computes 1 tile of 32 output columns for up to 16 rows using SG
// simdgroups interleaved along K/64 super-tiles.
// Epilogue: 0 = store bfloat, 1 = store float, 2 = store bfloat(silu(aux) * sum)
template <uint SG, uint EPILOGUE, uint MAX_ROWS>
inline void draft_m2d_af4_impl(device const uchar *W, device const bfloat *X, device uchar *Y,
                               device const bfloat *aux, DraftM2dArgs a,
                               uint tgX, uint sg, uint lane, threadgroup float *parts) {
  const uint col0 = tgX * 32u;
  if (col0 >= a.N) return;
  const uint numBg = a.K >> 6;
  const ushort2 coord = lane_quad(ushort(lane));
  const ushort chunk = coord.x >> 2;

  constexpr int kM = int(MAX_ROWS);
  constexpr auto desc = matmul2d_descriptor(kM, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat *xBase = const_cast<device bfloat *>(X);
  const array<int, 2> strides{1, int(a.xStride)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto dummy = tensor(xBase, extents<int, 16, kM>(), strides);
  auto sums = op.template get_destination_cooperative_tensor<decltype(dummy), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

  device const uchar *tileBase = W + ulong(tgX) * numBg * 1152u;
  for (uint bg = sg; bg < numBg; bg += SG) {
    device const uchar *t = tileBase + ulong(bg) * 1152u;
    device const half2 *meta = (device const half2 *)t;
    device const uint *codes = (device const uint *)(t + 128u);
    half2 sv[4], bv[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const half2 m = meta[coord.y + 8u * j];
      sv[j] = half2(m.x);
      bv[j] = half2(m.y);
    }
#pragma unroll
    for (uint h = 0; h < 2u; ++h) {
      device const uint *chCodes = codes + (h * 4u + chunk) * 32u + coord.y;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const uint q = chCodes[8u * j];
        const uint4 p = (uint4(q) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
        const half2 lo0 = fma(as_type<half2>(p.x | 0x64006400u) - half2(1024.0h), sv[j], bv[j]);
        const half2 lo1 = fma(as_type<half2>(p.y | 0x64006400u) - half2(1024.0h), sv[j], bv[j]);
        const half2 hi0 = fma(as_type<half2>(p.z | 0x64006400u) - half2(1024.0h), sv[j], bv[j]);
        const half2 hi1 = fma(as_type<half2>(p.w | 0x64006400u) - half2(1024.0h), sv[j], bv[j]);
        first[4u * j + 0u] = lo0.x;
        first[4u * j + 1u] = lo0.y;
        first[4u * j + 2u] = lo1.x;
        first[4u * j + 3u] = lo1.y;
        second[4u * j + 0u] = hi0.x;
        second[4u * j + 1u] = hi0.y;
        second[4u * j + 2u] = hi1.x;
        second[4u * j + 3u] = hi1.y;
      }
      const uint kOff = bg * 64u + h * 32u;
      auto a0 = tensor(xBase + kOff, extents<int, 16, kM>(), strides);
      op.run(a0, first, sums);
      auto a1 = tensor(xBase + kOff + 16u, extents<int, 16, kM>(), strides);
      op.run(a1, second, sums);
    }
  }

  // Publish partial sums into TG memory [SG][MAX_ROWS][32] and reduce across SG simdgroups.
  constexpr uint sgStride = MAX_ROWS * 32u;
  const uint sgOff = sg * sgStride;
  if constexpr (MAX_ROWS == 8u) {
    if (uint(coord.y) < a.batch) {
      const uint rOff = sgOff + uint(coord.y) * 32u + uint(coord.x);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) {
        parts[rOff + i] = float(sums[i]);
        parts[rOff + 16u + i] = float(sums[8u + i]);
      }
    }
  } else {
#pragma unroll
    for (ushort e = 0; e < 16u; ++e) {
      const uint row = uint(coord.y) + ((uint(e) >> 2) & 1u) * 8u;
      const uint col = uint(coord.x) + ((uint(e) >> 3) & 1u) * 16u + (uint(e) & 3u);
      if (row < a.batch) parts[sgOff + row * 32u + col] = float(sums[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tid = sg * 32u + lane;
  const uint totalThreads = SG * 32u;
  const uint totalElems = a.batch * 32u;
  for (uint idx = tid; idx < totalElems; idx += totalThreads) {
    const uint row = idx >> 5;
    const uint col = idx & 31u;
    if (col0 + col >= a.N) continue;
    float acc = 0.0f;
#pragma unroll
    for (uint s = 0; s < SG; ++s) acc += parts[s * sgStride + row * 32u + col];
    const ulong dst = ulong(row) * a.yStride + col0 + col;
    if constexpr (EPILOGUE == 0u) {
      ((device bfloat *)Y)[dst] = bfloat(acc);
    } else if constexpr (EPILOGUE == 1u) {
      ((device float *)Y)[dst] = acc;
    } else {
      const float g = float(aux[dst]);
      ((device bfloat *)Y)[dst] = bfloat((g / (1.0f + exp(-g))) * acc);
    }
  }
}

#define DEF_DRAFT_AF4(NAME, SG, EP, MR) \
  kernel void NAME(device const uchar *W [[buffer(0)]], device const bfloat *X [[buffer(1)]], \
                   device uchar *Y [[buffer(2)]], constant DraftM2dArgs &a [[buffer(3)]], \
                   uint tgX [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                   uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float parts[SG * MR * 32]; \
    draft_m2d_af4_impl<SG, EP, MR>(W, X, Y, nullptr, a, tgX, sg, lane, parts); \
  }

DEF_DRAFT_AF4(draft_m2d_af4_sg8_r8, 8, 0, 8)
DEF_DRAFT_AF4(draft_m2d_af4_sg16_r8, 16, 0, 8)
DEF_DRAFT_AF4(draft_m2d_af4_sg8_r16, 8, 0, 16)
DEF_DRAFT_AF4(draft_m2d_af4_f32_sg16_r8, 16, 1, 8)

// AF4G32 super-tile [N/32][K/32] (640 bytes each = 5.0 bpw):
//   [0..127]   half2 meta[32]     (scale, bias) per col
//   [128..639] uint codes[4][32]  [chunk 0..3][col 0..31], 8 nibbles/uint
template <uint SG>
inline void draft_m2d_af4g32_f32_impl(device const uchar *W, device const bfloat *X, device float *Y, DraftM2dArgs a,
                                      uint tgX, uint sg, uint lane, threadgroup float *parts) {
  const uint col0 = tgX * 32u;
  if (col0 >= a.N) return;
  const uint numBg = a.K >> 5;
  const ushort2 coord = lane_quad(ushort(lane));
  const ushort chunk = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(8, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat *xBase = const_cast<device bfloat *>(X);
  const array<int, 2> strides{1, int(a.xStride)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto dummy = tensor(xBase, extents<int, 16, 8>(), strides);
  auto sums = op.template get_destination_cooperative_tensor<decltype(dummy), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

  device const uchar *tileBase = W + ulong(tgX) * numBg * 640u;
  for (uint bg = sg; bg < numBg; bg += SG) {
    device const uchar *t = tileBase + ulong(bg) * 640u;
    device const half2 *meta = (device const half2 *)t;
    device const uint *chCodes = (device const uint *)(t + 128u) + chunk * 32u + coord.y;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const half2 m = meta[coord.y + 8u * j];
      const half2 sv = half2(m.x), bv = half2(m.y);
      const uint q = chCodes[8u * j];
      const uint4 p = (uint4(q) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
      const half2 lo0 = fma(as_type<half2>(p.x | 0x64006400u) - half2(1024.0h), sv, bv);
      const half2 lo1 = fma(as_type<half2>(p.y | 0x64006400u) - half2(1024.0h), sv, bv);
      const half2 hi0 = fma(as_type<half2>(p.z | 0x64006400u) - half2(1024.0h), sv, bv);
      const half2 hi1 = fma(as_type<half2>(p.w | 0x64006400u) - half2(1024.0h), sv, bv);
      first[4u * j + 0u] = lo0.x;
      first[4u * j + 1u] = lo0.y;
      first[4u * j + 2u] = lo1.x;
      first[4u * j + 3u] = lo1.y;
      second[4u * j + 0u] = hi0.x;
      second[4u * j + 1u] = hi0.y;
      second[4u * j + 2u] = hi1.x;
      second[4u * j + 3u] = hi1.y;
    }
    const uint kOff = bg * 32u;
    auto a0 = tensor(xBase + kOff, extents<int, 16, 8>(), strides);
    op.run(a0, first, sums);
    auto a1 = tensor(xBase + kOff + 16u, extents<int, 16, 8>(), strides);
    op.run(a1, second, sums);
  }

  const uint sgOff = sg * 256u;
  if (uint(coord.y) < a.batch) {
    const uint rOff = sgOff + uint(coord.y) * 32u + uint(coord.x);
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) {
      parts[rOff + i] = float(sums[i]);
      parts[rOff + 16u + i] = float(sums[8u + i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tid = sg * 32u + lane;
  const uint totalElems = a.batch * 32u;
  for (uint idx = tid; idx < totalElems; idx += SG * 32u) {
    const uint row = idx >> 5;
    const uint col = idx & 31u;
    if (col0 + col < a.N) {
      float acc = 0.0f;
#pragma unroll
      for (uint s = 0; s < SG; ++s) acc += parts[s * 256u + row * 32u + col];
      Y[ulong(row) * a.yStride + col0 + col] = acc;
    }
  }
}

kernel void draft_m2d_af4g32_f32_sg8_r8(device const uchar *W [[buffer(0)]], device const bfloat *X [[buffer(1)]],
                                        device float *Y [[buffer(2)]], constant DraftM2dArgs &a [[buffer(3)]],
                                        uint tgX [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8 * 256];
  draft_m2d_af4g32_f32_impl<8>(W, X, Y, a, tgX, sg, lane, parts);
}

// Fused gate + up + SiLU AF4G64 matmul (SG=8, 8 KB TG mem reused across 2 phases, 0 bGate traffic).
kernel void draft_m2d_af4_gate_up_silu_sg8_r8(device const uchar *Wg [[buffer(0)]],
                                              device const uchar *Wu [[buffer(1)]],
                                              device const bfloat *X [[buffer(2)]],
                                              device bfloat *Y [[buffer(3)]],
                                              constant DraftM2dArgs &a [[buffer(4)]],
                                              uint tgX [[threadgroup_position_in_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8 * 256];
  const uint col0 = tgX * 32u;
  if (col0 >= a.N) return;
  const uint numBg = a.K >> 6;
  const ushort2 coord = lane_quad(ushort(lane));
  const ushort chunk = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(8, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat *xBase = const_cast<device bfloat *>(X);
  const array<int, 2> strides{1, int(a.xStride)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto dummy = tensor(xBase, extents<int, 16, 8>(), strides);
  auto sumsG = op.template get_destination_cooperative_tensor<decltype(dummy), decltype(first), float>();
  auto sumsU = op.template get_destination_cooperative_tensor<decltype(dummy), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sumsG.get_capacity(); ++e) sumsG[e] = 0.0f, sumsU[e] = 0.0f;

  device const uchar *tileBaseG = Wg + ulong(tgX) * numBg * 1152u;
  device const uchar *tileBaseU = Wu + ulong(tgX) * numBg * 1152u;
  for (uint bg = sg; bg < numBg; bg += 8u) {
    device const uchar *tg = tileBaseG + ulong(bg) * 1152u;
    device const uchar *tu = tileBaseU + ulong(bg) * 1152u;
    device const half2 *metaG = (device const half2 *)tg;
    device const uint *codesG = (device const uint *)(tg + 128u);
    device const half2 *metaU = (device const half2 *)tu;
    device const uint *codesU = (device const uint *)(tu + 128u);
    half2 svG[4], bvG[4], svU[4], bvU[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const half2 mg = metaG[coord.y + 8u * j];
      svG[j] = half2(mg.x);
      bvG[j] = half2(mg.y);
      const half2 mu = metaU[coord.y + 8u * j];
      svU[j] = half2(mu.x);
      bvU[j] = half2(mu.y);
    }
#pragma unroll
    for (uint h = 0; h < 2u; ++h) {
      const uint kOff = bg * 64u + h * 32u;
      auto a0 = tensor(xBase + kOff, extents<int, 16, 8>(), strides);
      auto a1 = tensor(xBase + kOff + 16u, extents<int, 16, 8>(), strides);
      device const uint *chG = codesG + (h * 4u + chunk) * 32u + coord.y;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const uint q = chG[8u * j];
        const uint4 p = (uint4(q) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
        const half2 lo0 = fma(as_type<half2>(p.x | 0x64006400u) - half2(1024.0h), svG[j], bvG[j]);
        const half2 lo1 = fma(as_type<half2>(p.y | 0x64006400u) - half2(1024.0h), svG[j], bvG[j]);
        const half2 hi0 = fma(as_type<half2>(p.z | 0x64006400u) - half2(1024.0h), svG[j], bvG[j]);
        const half2 hi1 = fma(as_type<half2>(p.w | 0x64006400u) - half2(1024.0h), svG[j], bvG[j]);
        first[4u * j + 0u] = lo0.x;  first[4u * j + 1u] = lo0.y;
        first[4u * j + 2u] = lo1.x;  first[4u * j + 3u] = lo1.y;
        second[4u * j + 0u] = hi0.x; second[4u * j + 1u] = hi0.y;
        second[4u * j + 2u] = hi1.x; second[4u * j + 3u] = hi1.y;
      }
      op.run(a0, first, sumsG);
      op.run(a1, second, sumsG);

      device const uint *chU = codesU + (h * 4u + chunk) * 32u + coord.y;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const uint q = chU[8u * j];
        const uint4 p = (uint4(q) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
        const half2 lo0 = fma(as_type<half2>(p.x | 0x64006400u) - half2(1024.0h), svU[j], bvU[j]);
        const half2 lo1 = fma(as_type<half2>(p.y | 0x64006400u) - half2(1024.0h), svU[j], bvU[j]);
        const half2 hi0 = fma(as_type<half2>(p.z | 0x64006400u) - half2(1024.0h), svU[j], bvU[j]);
        const half2 hi1 = fma(as_type<half2>(p.w | 0x64006400u) - half2(1024.0h), svU[j], bvU[j]);
        first[4u * j + 0u] = lo0.x;  first[4u * j + 1u] = lo0.y;
        first[4u * j + 2u] = lo1.x;  first[4u * j + 3u] = lo1.y;
        second[4u * j + 0u] = hi0.x; second[4u * j + 1u] = hi0.y;
        second[4u * j + 2u] = hi1.x; second[4u * j + 3u] = hi1.y;
      }
      op.run(a0, first, sumsU);
      op.run(a1, second, sumsU);
    }
  }

  const uint sgOff = sg * 256u;
  const uint tid = sg * 32u + lane;
  const uint totalElems = a.batch * 32u;
  const bool active = tid < totalElems && (col0 + (tid & 31u)) < a.N;
  if (uint(coord.y) < a.batch) {
    const uint rOff = sgOff + uint(coord.y) * 32u + uint(coord.x);
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) {
      parts[rOff + i] = float(sumsG[i]);
      parts[rOff + 16u + i] = float(sumsG[8u + i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g = 0.0f;
  if (active) {
#pragma unroll
    for (uint s = 0; s < 8u; ++s) g += parts[s * 256u + tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (uint(coord.y) < a.batch) {
    const uint rOff = sgOff + uint(coord.y) * 32u + uint(coord.x);
#pragma unroll
    for (ushort i = 0; i < 4u; ++i) {
      parts[rOff + i] = float(sumsU[i]);
      parts[rOff + 16u + i] = float(sumsU[8u + i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (active) {
    float u = 0.0f;
#pragma unroll
    for (uint s = 0; s < 8u; ++s) u += parts[s * 256u + tid];
    const uint row = tid >> 5;
    const uint col = tid & 31u;
    Y[ulong(row) * a.yStride + col0 + col] = bfloat((g / (1.0f + exp(-g))) * u);
  }
}

// BF16 RMSNorm (width multiple of 4, 256 threads/row).
kernel void draft_bf16_rms(device const bfloat *x [[buffer(0)]], device const float *w [[buffer(1)]],
                           device bfloat *out [[buffer(2)]], constant RmsArgs &a [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[8];
  const uint n4 = a.width >> 2;
  device const bfloat4 *xr = (device const bfloat4 *)(x + ulong(row) * a.width);
  device const float4 *wr = (device const float4 *)w;
  device bfloat4 *orow = (device bfloat4 *)(out + ulong(row) * a.width);
  float s = 0.0f;
  for (uint i = t; i < n4; i += 256u) {
    const float4 v = float4(xr[i]);
    s += dot(v, v);
  }
  s = simd_sum(s);
  if ((t & 31u) == 0) partial[t >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8u; ++i) total += partial[i];
  const float inv = rsqrt(total / float(a.width) + a.eps);
  for (uint i = t; i < n4; i += 256u) orow[i] = bfloat4(float4(xr[i]) * inv * wr[i]);
}

// BF16 dynamic two-tap conv (stage 0 or stage 1). Grid: threads (rows * 512), 4 channels/thread.
kernel void draft_bf16_conv(device const bfloat *in [[buffer(0)]], device const bfloat *dyn [[buffer(1)]],
                            device const float *base [[buffer(2)]], device const bfloat *res [[buffer(3)]],
                            device bfloat *out [[buffer(4)]], constant DraftConvArgs &a [[buffer(5)]],
                            uint e [[thread_position_in_grid]]) {
  if (e >= a.rows * 512u) return;
  const uint r = e >> 9;
  const uint ch4 = e & 511u;
  const uint ch = ch4 << 2;
  const uint g = ch >> 4;
  const uint s = a.stage;
  device const bfloat4 *in4 = (device const bfloat4 *)in;
  device const float4 *base4 = (device const float4 *)base;
  device const bfloat4 *res4 = (device const bfloat4 *)res;
  device bfloat4 *out4 = (device bfloat4 *)out;
  device const bfloat *d = dyn + r * 512u;
  float4 v = float4(in4[e]) * (base4[(s * 2u) * 512u + ch4] + float(d[(2u * s) * 128u + g]));
  if (r > 0)
    v += float4(in4[e - 512u]) * (base4[(s * 2u + 1u) * 512u + ch4] + float(d[(2u * s + 1u) * 128u + g]));
  if (s == 1u) v += float4(res4[e]);
  out4[e] = bfloat4(v);
}

// Fused BF16 conv(stage=1) + residual + RMSNorm (256 threads/row, width=2048).
kernel void draft_bf16_conv1_rms(device const bfloat *in [[buffer(0)]], device const bfloat *dyn [[buffer(1)]],
                                 device const float *base [[buffer(2)]], device const bfloat *res [[buffer(3)]],
                                 device const float *w [[buffer(4)]], device bfloat *hOut [[buffer(5)]],
                                 device bfloat *normed [[buffer(6)]], constant uint &rows [[buffer(7)]],
                                 uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[8];
  device const bfloat4 *in4 = (device const bfloat4 *)(in + ulong(row) * 2048u);
  device const bfloat4 *inPrev4 = (device const bfloat4 *)(in + ulong(row > 0 ? row - 1u : 0u) * 2048u);
  device const bfloat4 *res4 = (device const bfloat4 *)(res + ulong(row) * 2048u);
  device const float4 *base4 = (device const float4 *)base;
  device const float4 *w4 = (device const float4 *)w;
  device bfloat4 *hOut4 = (device bfloat4 *)(hOut + ulong(row) * 2048u);
  device bfloat4 *norm4 = (device bfloat4 *)(normed + ulong(row) * 2048u);
  float4 vals[2];
  float ss = 0.0f;
  for (uint p = 0; p < 2u; ++p) {
    const uint ch4 = t + p * 256u;
    const uint g = ch4 >> 2;
    const float d0 = float(dyn[row * 512u + 256u + g]);
    float4 v = float4(in4[ch4]) * (base4[1024u + ch4] + d0);
    if (row > 0) {
      const float d1 = float(dyn[row * 512u + 384u + g]);
      v += float4(inPrev4[ch4]) * (base4[1536u + ch4] + d1);
    }
    v += float4(res4[ch4]);
    const bfloat4 bv = bfloat4(v);
    hOut4[ch4] = bv;
    vals[p] = float4(bv);
    ss += dot(vals[p], vals[p]);
  }
  ss = simd_sum(ss);
  if ((t & 31u) == 0) partial[t >> 5] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8u; ++i) total += partial[i];
  const float inv = rsqrt(total / 2048.0f + 1e-6f);
  for (uint p = 0; p < 2u; ++p) {
    const uint ch4 = t + p * 256u;
    norm4[ch4] = bfloat4(vals[p] * inv * w4[ch4]);
  }
}

// Fused BF16 Q+K RMSNorm + RoPE in-place on fused qkv [rows][20 * HEAD_DIM].
// Grid: (rows, 18) of (HEAD_DIM / 2) threads.
template <uint HEAD_DIM>
inline void draft_bf16_qk_prepare_impl(device bfloat *qkv, device const float *qw, device const float *kw,
                                       device const float *invFreq, constant DraftStart &start,
                                       threadgroup float *partial, uint2 g, uint t) {
  constexpr uint HALF = HEAD_DIM / 2u;
  constexpr uint SG = HALF / 32u;
  constexpr uint QKV_STRIDE = 20u * HEAD_DIM;
  const bool isK = g.y >= 16u;
  device bfloat *h = qkv + ulong(g.x) * QKV_STRIDE + g.y * HEAD_DIM;
  device const float *w = isK ? kw : qw;
  const float v0 = float(h[t]), v1 = float(h[t + HALF]);
  float s = simd_sum(v0 * v0 + v1 * v1);
  if ((t & 31u) == 0) partial[t >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
#pragma unroll
  for (uint i = 0; i < SG; ++i) total += partial[i];
  const float inv = rsqrt(total / float(HEAD_DIM) + 1e-6f);
  const float n0 = v0 * inv * w[t], n1 = v1 * inv * w[t + HALF];
  const float angle = float(start.position + start.rows + g.x) * invFreq[t];
  const float c = precise::cos(angle), sn = precise::sin(angle);
  h[t] = bfloat(n0 * c - n1 * sn);
  h[t + HALF] = bfloat(n1 * c + n0 * sn);
}

kernel void draft_bf16_qk_prepare(device bfloat *qkv [[buffer(0)]], device const float *qw [[buffer(1)]],
                                  device const float *kw [[buffer(2)]], device const float *invFreq [[buffer(3)]],
                                  constant DraftStart &start [[buffer(4)]],
                                  uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[2];
  draft_bf16_qk_prepare_impl<128u>(qkv, qw, kw, invFreq, start, partial, g, t);
}

kernel void draft_bf16_qk_prepare_d256(device bfloat *qkv [[buffer(0)]], device const float *qw [[buffer(1)]],
                                       device const float *kw [[buffer(2)]], device const float *invFreq [[buffer(3)]],
                                       constant DraftStart &start [[buffer(4)]],
                                       uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[4];
  draft_bf16_qk_prepare_impl<256u>(qkv, qw, kw, invFreq, start, partial, g, t);
}

// Fused 5-layer context K norm+RoPE + KV ring store from ctxKvAll [rows][5 * 4 * HEAD_DIM]
// into contiguous ringKAll/ringVAll [5][2048][2 * HEAD_DIM]. Grid: (rows, 10) of (HEAD_DIM / 2) threads.
template <uint HEAD_DIM>
inline void draft_bf16_ctx_kv_store_all5_impl(device const bfloat *ctxKvAll, device const float *kwAll,
                                              device const float *invFreq, device bfloat *ringKAll,
                                              device bfloat *ringVAll, constant DraftStart &a,
                                              threadgroup float *partial, uint2 g, uint t) {
  if (g.x >= a.rows) return;
  constexpr uint HALF = HEAD_DIM / 2u;
  constexpr uint SG = HALF / 32u;
  constexpr uint KV_DIM = 2u * HEAD_DIM;
  constexpr uint LAYER_IN_STRIDE = 4u * HEAD_DIM;
  constexpr uint ROW_IN_STRIDE = 5u * LAYER_IN_STRIDE;
  const uint r = g.x, layer = g.y >> 1, kh = g.y & 1u;
  device const bfloat *kIn = ctxKvAll + ulong(r) * ROW_IN_STRIDE + layer * LAYER_IN_STRIDE + kh * HEAD_DIM;
  device const bfloat *vIn = ctxKvAll + ulong(r) * ROW_IN_STRIDE + layer * LAYER_IN_STRIDE + KV_DIM + kh * HEAD_DIM;
  device const float *kw = kwAll + layer * HEAD_DIM;
  const float v0 = float(kIn[t]), v1 = float(kIn[t + HALF]);
  float s = simd_sum(v0 * v0 + v1 * v1);
  if ((t & 31u) == 0) partial[t >> 5] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
#pragma unroll
  for (uint i = 0; i < SG; ++i) total += partial[i];
  const float inv = rsqrt(total / float(HEAD_DIM) + 1e-6f);
  const float n0 = v0 * inv * kw[t], n1 = v1 * inv * kw[t + HALF];
  const float angle = float(a.position + r) * invFreq[t];
  const float c = precise::cos(angle), sn = precise::sin(angle);
  const ulong slot = (a.position + r) & 2047u;
  const ulong layerOff = ulong(layer) * (2048u * KV_DIM);
  device bfloat *kOut = ringKAll + layerOff + slot * KV_DIM + kh * HEAD_DIM;
  device bfloat *vOut = ringVAll + layerOff + slot * KV_DIM + kh * HEAD_DIM;
  kOut[t] = bfloat(n0 * c - n1 * sn);
  kOut[t + HALF] = bfloat(n1 * c + n0 * sn);
  vOut[t] = vIn[t];
  vOut[t + HALF] = vIn[t + HALF];
}

kernel void draft_bf16_ctx_kv_store_all5(device const bfloat *ctxKvAll [[buffer(0)]],
                                         device const float *kwAll [[buffer(1)]],
                                         device const float *invFreq [[buffer(2)]],
                                         device bfloat *ringKAll [[buffer(3)]],
                                         device bfloat *ringVAll [[buffer(4)]],
                                         constant DraftStart &a [[buffer(5)]],
                                         uint2 g [[threadgroup_position_in_grid]],
                                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[2];
  draft_bf16_ctx_kv_store_all5_impl<128u>(ctxKvAll, kwAll, invFreq, ringKAll, ringVAll, a, partial, g, t);
}

kernel void draft_bf16_ctx_kv_store_all5_d256(device const bfloat *ctxKvAll [[buffer(0)]],
                                              device const float *kwAll [[buffer(1)]],
                                              device const float *invFreq [[buffer(2)]],
                                              device bfloat *ringKAll [[buffer(3)]],
                                              device bfloat *ringVAll [[buffer(4)]],
                                              constant DraftStart &a [[buffer(5)]],
                                              uint2 g [[threadgroup_position_in_grid]],
                                              uint t [[thread_index_in_threadgroup]]) {
  threadgroup float partial[4];
  draft_bf16_ctx_kv_store_all5_impl<256u>(ctxKvAll, kwAll, invFreq, ringKAll, ringVAll, a, partial, g, t);
}

// BF16 draft attention over BF16 ringK/ringV + fused qkv [rows][20 * HEAD_DIM].
// Keeps HPT * (HEAD_DIM / 128) == 4 float4 query/acc vectors per thread (HPT=4 for HD=128, HPT=2 for HD=256)
// to avoid register spilling on Apple10 GPUs (2.5x faster at HD=256).
// Grid: (rows, 16 / HPT) of 256 threads.
template <uint HEAD_DIM, bool NON_CAUSAL>
inline void draft_bf16_attention_impl(device const bfloat *qkv, device const bfloat *ringK, device const bfloat *ringV,
                                      device bfloat *out, constant DraftStart &a,
                                      threadgroup float (*sm)[512u / HEAD_DIM],
                                      threadgroup float (*sd)[512u / HEAD_DIM],
                                      threadgroup half4 (*sacc)[512u / HEAD_DIM][32u * (HEAD_DIM / 128u)],
                                      uint2 g, uint sg, uint lane) {
  constexpr uint VEC = HEAD_DIM / 128u;
  constexpr uint HPT = 512u / HEAD_DIM;
  constexpr uint Q_DIM = 16u * HEAD_DIM;
  constexpr uint KV_DIM = 2u * HEAD_DIM;
  constexpr uint QKV_STRIDE = 20u * HEAD_DIM;
  const uint r = g.x, hBase = g.y * HPT, kh = hBase >> 3;
  const float scaleLog2 = rsqrt(float(HEAD_DIM)) * 1.4426950408889634f;
  float4 qv[HPT][VEC], acc[HPT][VEC];
  float m[HPT], den[HPT];
#pragma unroll
  for (uint hh = 0; hh < HPT; ++hh) {
    device const bfloat4 *qp = (device const bfloat4 *)(qkv + ulong(r) * QKV_STRIDE + (hBase + hh) * HEAD_DIM);
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) {
      qv[hh][vi] = float4(qp[lane + vi * 32u]) * scaleLog2;
      acc[hh][vi] = float4(0.0f);
    }
    m[hh] = -INFINITY;
    den[hh] = 0.0f;
  }
  const uint position = a.position + a.rows;
  const uint blockLen = NON_CAUSAL ? 8u : (r + 1u);
  const uint end = position + r + 1u;
  const uint first = end > 2048u ? end - 2048u : 0u;
  const uint context = position > first ? position - first : 0u;
  const uint kvOff = kh * HEAD_DIM;

  for (uint j = sg; j < context; j += 8u) {
    const uint ringSlot = (first + j) & 2047u;
    device const bfloat4 *kr = (device const bfloat4 *)(ringK + ulong(ringSlot) * KV_DIM + kvOff);
    device const bfloat4 *vr = (device const bfloat4 *)(ringV + ulong(ringSlot) * KV_DIM + kvOff);
    float4 kv[VEC], vv[VEC];
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) {
      kv[vi] = float4(kr[lane + vi * 32u]);
      vv[vi] = float4(vr[lane + vi * 32u]);
    }
#pragma unroll
    for (uint hh = 0; hh < HPT; ++hh) {
      float partDot = 0.0f;
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) partDot += dot(qv[hh][vi], kv[vi]);
      const float s = simd_sum(partDot);
      if (s > m[hh]) {
        const float rescale = (m[hh] == -INFINITY) ? 0.0f : fast::exp2(m[hh] - s);
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] *= rescale;
        den[hh] *= rescale;
        m[hh] = s;
      }
      const float p = fast::exp2(s - m[hh]);
      den[hh] += p;
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] = fma(vv[vi], p, acc[hh][vi]);
    }
  }
  for (uint j = sg; j < blockLen; j += 8u) {
    device const bfloat4 *kr = (device const bfloat4 *)(qkv + ulong(j) * QKV_STRIDE + Q_DIM + kvOff);
    device const bfloat4 *vr = (device const bfloat4 *)(qkv + ulong(j) * QKV_STRIDE + Q_DIM + KV_DIM + kvOff);
    float4 kv[VEC], vv[VEC];
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) {
      kv[vi] = float4(kr[lane + vi * 32u]);
      vv[vi] = float4(vr[lane + vi * 32u]);
    }
#pragma unroll
    for (uint hh = 0; hh < HPT; ++hh) {
      float partDot = 0.0f;
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) partDot += dot(qv[hh][vi], kv[vi]);
      const float s = simd_sum(partDot);
      if (s > m[hh]) {
        const float rescale = (m[hh] == -INFINITY) ? 0.0f : fast::exp2(m[hh] - s);
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] *= rescale;
        den[hh] *= rescale;
        m[hh] = s;
      }
      const float p = fast::exp2(s - m[hh]);
      den[hh] += p;
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] = fma(vv[vi], p, acc[hh][vi]);
    }
  }
#pragma unroll
  for (uint hh = 0; hh < HPT; ++hh) {
    if (lane == 0) sm[sg][hh] = m[hh], sd[sg][hh] = den[hh];
    const float invD = 1.0f / max(den[hh], 1e-30f);
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) sacc[sg][hh][lane + vi * 32u] = half4(acc[hh][vi] * invD);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < HPT) {
    const uint hh = sg;
    float mx = -INFINITY;
    for (uint s = 0; s < 8u; ++s) mx = max(mx, sm[s][hh]);
    float dsum = 0.0f;
    float4 sum[VEC];
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) sum[vi] = float4(0.0f);
    for (uint s = 0; s < 8u; ++s) {
      if (sd[s][hh] > 0.0f) {
        const float ws = sd[s][hh] * fast::exp2(sm[s][hh] - mx);
        dsum += ws;
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) sum[vi] += float4(sacc[s][hh][lane + vi * 32u]) * ws;
      }
    }
    const float invDsum = dsum > 0.0f ? 1.0f / dsum : 0.0f;
    device bfloat4 *op = (device bfloat4 *)(out + ulong(r) * Q_DIM + (hBase + hh) * HEAD_DIM);
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) op[lane + vi * 32u] = bfloat4(sum[vi] * invDsum);
  }
}

#define DEF_DRAFT_ATTN(NAME, HD, NC) \
  kernel void NAME(device const bfloat *qkv [[buffer(0)]], device const bfloat *ringK [[buffer(1)]], \
                   device const bfloat *ringV [[buffer(2)]], device bfloat *out [[buffer(3)]], \
                   constant DraftStart &a [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sm[8][512u / (HD)]; \
    threadgroup float sd[8][512u / (HD)]; \
    threadgroup half4 sacc[8][512u / (HD)][32u * ((HD) / 128u)]; \
    draft_bf16_attention_impl<HD, NC>(qkv, ringK, ringV, out, a, sm, sd, sacc, g, sg, lane); \
  }

DEF_DRAFT_ATTN(draft_bf16_attention, 128u, false)
DEF_DRAFT_ATTN(draft_bf16_attention_d128_nc, 128u, true)
DEF_DRAFT_ATTN(draft_bf16_attention_d256, 256u, false)

// Tiled, split-context non-causal HD=256 draft attention (5 splits x 8 q-pairs = 40 TGs = 2 exact
// waves on 20-core M5 Pro; TILE=16 half4 sK/sV shared across all 8 rows -> 16 KB TG mem, 0 spill).
kernel void draft_bf16_attention_d256_nc_tiled(device const bfloat *qkv [[buffer(0)]],
                                               device const bfloat *ringK [[buffer(1)]],
                                               device const bfloat *ringV [[buffer(2)]],
                                               device float *part [[buffer(3)]],
                                               constant DraftStart &a [[buffer(4)]],
                                               uint2 g [[threadgroup_position_in_grid]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half4 sK[16][64], sV[16][64];
  constexpr uint HD = 256u, VEC = 2u, HPT = 2u, SPLITS = 5u, TILE = 16u;
  constexpr uint Q_DIM = 16u * HD, KV_DIM = 2u * HD, QKV_STRIDE = 20u * HD;
  const uint r = sg, hBase = g.x * HPT, kh = hBase >> 3, split = g.y;
  const float scaleLog2 = rsqrt(float(HD)) * 1.4426950408889634f;
  half4 qv[HPT][VEC];
  float4 acc[HPT][VEC];
  float m[HPT], den[HPT];
#pragma unroll
  for (uint hh = 0; hh < HPT; ++hh) {
    device const bfloat4 *qp = (device const bfloat4 *)(qkv + ulong(r) * QKV_STRIDE + (hBase + hh) * HD);
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) {
      qv[hh][vi] = half4(float4(qp[lane + vi * 32u]) * scaleLog2);
      acc[hh][vi] = float4(0.0f);
    }
    m[hh] = -INFINITY;
    den[hh] = 0.0f;
  }
  const uint position = a.position + a.rows;
  const uint first0 = (position + 1u > 2048u) ? (position + 1u - 2048u) : 0u;
  const uint rowFirst = (position + r + 1u > 2048u) ? (position + r + 1u - 2048u) : 0u;
  const uint ctx = position > first0 ? position - first0 : 0u;
  const uint chunk = (ctx + SPLITS - 1u) / SPLITS;
  const uint start = min(ctx, split * chunk), end = min(ctx, start + chunk);
  const uint kvOff = kh * HD;

  for (uint b = start; b < end; b += TILE) {
    const uint n = min(TILE, end - b);
    for (uint t = sg; t < n; t += 8u) {
      const uint slot = (first0 + b + t) & 2047u;
      device const bfloat4 *kr = (device const bfloat4 *)(ringK + ulong(slot) * KV_DIM + kvOff);
      device const bfloat4 *vr = (device const bfloat4 *)(ringV + ulong(slot) * KV_DIM + kvOff);
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) {
        sK[t][lane + vi * 32u] = half4(kr[lane + vi * 32u]);
        sV[t][lane + vi * 32u] = half4(vr[lane + vi * 32u]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint jStart = (first0 + b < rowFirst) ? (rowFirst - (first0 + b)) : 0u;
    for (uint j = jStart; j < n; ++j) {
      half4 kv[VEC], vv[VEC];
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) {
        kv[vi] = sK[j][lane + vi * 32u];
        vv[vi] = sV[j][lane + vi * 32u];
      }
#pragma unroll
      for (uint hh = 0; hh < HPT; ++hh) {
        half pd = 0.0h;
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) pd += dot(qv[hh][vi], kv[vi]);
        const float s = simd_sum(float(pd));
        if (s > m[hh]) {
          const float rs = (m[hh] == -INFINITY) ? 0.0f : fast::exp2(m[hh] - s);
#pragma unroll
          for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] *= rs;
          den[hh] *= rs;
          m[hh] = s;
        }
        const float p = fast::exp2(s - m[hh]);
        den[hh] += p;
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] = fma(float4(vv[vi]), p, acc[hh][vi]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (split == 0u) {
    device const bfloat4 *kr = (device const bfloat4 *)(qkv + ulong(sg) * QKV_STRIDE + Q_DIM + kvOff);
    device const bfloat4 *vr = (device const bfloat4 *)(qkv + ulong(sg) * QKV_STRIDE + Q_DIM + KV_DIM + kvOff);
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) {
      sK[sg][lane + vi * 32u] = half4(kr[lane + vi * 32u]);
      sV[sg][lane + vi * 32u] = half4(vr[lane + vi * 32u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8u; ++j) {
      half4 kv[VEC], vv[VEC];
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) {
        kv[vi] = sK[j][lane + vi * 32u];
        vv[vi] = sV[j][lane + vi * 32u];
      }
#pragma unroll
      for (uint hh = 0; hh < HPT; ++hh) {
        half pd = 0.0h;
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) pd += dot(qv[hh][vi], kv[vi]);
        const float s = simd_sum(float(pd));
        if (s > m[hh]) {
          const float rs = (m[hh] == -INFINITY) ? 0.0f : fast::exp2(m[hh] - s);
#pragma unroll
          for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] *= rs;
          den[hh] *= rs;
          m[hh] = s;
        }
        const float p = fast::exp2(s - m[hh]);
        den[hh] += p;
#pragma unroll
        for (uint vi = 0; vi < VEC; ++vi) acc[hh][vi] = fma(float4(vv[vi]), p, acc[hh][vi]);
      }
    }
  }
#pragma unroll
  for (uint hh = 0; hh < HPT; ++hh) {
    device float *p = part + (((ulong(r) * 16u + hBase + hh) * SPLITS + split) * (2u + HD));
    if (lane == 0u) {
      p[0] = m[hh];
      p[1] = den[hh];
    }
    device float4 *p4 = (device float4 *)(p + 2u);
#pragma unroll
    for (uint vi = 0; vi < VEC; ++vi) p4[lane + vi * 32u] = acc[hh][vi];
  }
}

kernel void draft_bf16_attention_d256_nc_combine(device const float *part [[buffer(0)]],
                                                 device bfloat *out [[buffer(1)]],
                                                 uint2 g [[threadgroup_position_in_grid]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HD = 256u, VEC = 2u, SPLITS = 5u, Q_DIM = 16u * HD;
  const uint r = g.x, h = g.y;
  device const float *base = part + (ulong(r) * 16u + h) * SPLITS * (2u + HD);
  float mx = -INFINITY;
#pragma unroll
  for (uint s = 0; s < SPLITS; ++s) mx = max(mx, base[s * (2u + HD)]);
  float d = 0.0f;
  float4 sum[VEC] = {float4(0.0f), float4(0.0f)};
#pragma unroll
  for (uint s = 0; s < SPLITS; ++s) {
    device const float *ps = base + s * (2u + HD);
    if (ps[1] > 0.0f) {
      const float w = fast::exp2(ps[0] - mx);
      d += ps[1] * w;
      device const float4 *p4 = (device const float4 *)(ps + 2u);
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) sum[vi] = fma(p4[lane + vi * 32u], w, sum[vi]);
    }
  }
  const float inv = d > 0.0f ? 1.0f / d : 0.0f;
  device bfloat4 *op = (device bfloat4 *)(out + ulong(r) * Q_DIM + h * HD);
#pragma unroll
  for (uint vi = 0; vi < VEC; ++vi) op[lane + vi * 32u] = bfloat4(sum[vi] * inv);
}

// matmul2d non-causal HD=256 draft attention (ROW_BLK=2 rows x 8 heads = 16 queries/TG,
// TILE=32, SPLITS=10 -> grid (2, 4, 10) = 80 exact waves on 20-core M5 Pro; -42.5% at ctx >= 2048).
kernel void draft_bf16_attention_d256_nc_m2d(device const bfloat *qkv [[buffer(0)]],
                                             device const bfloat *ringK [[buffer(1)]],
                                             device const bfloat *ringV [[buffer(2)]],
                                             device float *part [[buffer(3)]],
                                             constant DraftStart &a [[buffer(4)]],
                                             uint3 g [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HD = 256u, Q_DIM = 16u * HD, KV_DIM = 2u * HD, QKV_STRIDE = 20u * HD;
  constexpr uint ROW_BLK = 2u, kM = ROW_BLK * 8u, kN = 32u, SPLITS = 10u;
  threadgroup bfloat sKV[kN][HD];
  threadgroup float sS[kM][kN];
  threadgroup bfloat sP[kM][kN];
  threadgroup float sRowM[kM], sRowD[kM], sRowRS[kM];
  threadgroup atomic_uint needRescale;

  const uint kh = g.x, rBase = g.y * ROW_BLK, split = g.z;
  const uint hBase = kh * 8u, kvOff = kh * HD;
  const float scaleLog2 = rsqrt(float(HD)) * 1.4426950408889634f;

  constexpr auto qkDesc = matmul2d_descriptor(8, int(kN), int(HD), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
  constexpr auto pvDesc = matmul2d_descriptor(8, int(HD), int(kN), false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qkDesc, execution_simdgroups<8>> qkOp;
  matmul2d<pvDesc, execution_simdgroups<8>> pvOp;

  auto kMat = tensor(&sKV[0][0], extents<int, int(HD), int(kN)>(), array<int, 2>{1, int(HD)});
  auto vMat = tensor(&sKV[0][0], extents<int, int(HD), int(kN)>(), array<int, 2>{1, int(HD)});
  auto pMat0 = tensor(&sP[0][0], extents<int, int(kN), 8>(), array<int, 2>{1, int(kN)});
  auto pMat1 = tensor(&sP[8][0], extents<int, int(kN), 8>(), array<int, 2>{1, int(kN)});
  auto o0 = pvOp.template get_destination_cooperative_tensor<decltype(pMat0), decltype(vMat), float>();
  auto o1 = pvOp.template get_destination_cooperative_tensor<decltype(pMat1), decltype(vMat), float>();
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e) {
    o0[e] = 0.0f;
    o1[e] = 0.0f;
  }
  if (tid < kM) {
    sRowM[tid] = -INFINITY;
    sRowD[tid] = 0.0f;
  }

  const uint position = a.position + a.rows;
  const uint first0 = (position + 1u > 2048u) ? (position + 1u - 2048u) : 0u;
  const uint maxRowFirst = (position + rBase + ROW_BLK > 2048u) ? (position + rBase + ROW_BLK - 2048u) : 0u;
  const uint ctx = position > first0 ? position - first0 : 0u;
  const uint chunk = (ctx + SPLITS - 1u) / SPLITS;
  const uint start = min(ctx, split * chunk), end = min(ctx, start + chunk);

  auto processTile = [&](uint n, uint absStart, bool isBlock) {
    if (tid == 0u) atomic_store_explicit(&needRescale, 0u, memory_order_relaxed);
    const uint total4 = kN * (HD / 4u);
    if (isBlock) {
      for (uint i = tid; i < 8u * (HD / 4u); i += 256u) {
        const uint t = i >> 6, d4 = i & 63u;
        ((threadgroup bfloat4 *)&sKV[t][0])[d4] =
            ((device const bfloat4 *)(qkv + ulong(t) * QKV_STRIDE + Q_DIM + kvOff))[d4];
      }
      for (uint i = tid + 8u * (HD / 4u); i < total4; i += 256u) {
        const uint t = i >> 6, d4 = i & 63u;
        ((threadgroup bfloat4 *)&sKV[t][0])[d4] = bfloat4(0.0bf);
      }
    } else {
      for (uint i = tid; i < n * (HD / 4u); i += 256u) {
        const uint t = i >> 6, d4 = i & 63u;
        const uint slot = (absStart + t) & 2047u;
        ((threadgroup bfloat4 *)&sKV[t][0])[d4] =
            ((device const bfloat4 *)(ringK + ulong(slot) * KV_DIM + kvOff))[d4];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint rr = 0; rr < ROW_BLK; ++rr) {
      device bfloat *qp = const_cast<device bfloat *>(qkv + ulong(rBase + rr) * QKV_STRIDE + hBase * HD);
      auto qMat = tensor(qp, extents<int, int(HD), 8>(), array<int, 2>{1, int(HD)});
      auto sMat = tensor(&sS[rr * 8u][0], extents<int, int(kN), 8>(), array<int, 2>{1, int(kN)});
      auto sAcc = qkOp.template get_destination_cooperative_tensor<decltype(qMat), decltype(kMat), float>();
      qkOp.run(qMat, kMat, sAcc);
      sAcc.store(sMat);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (isBlock) {
      for (uint i = tid; i < 8u * (HD / 4u); i += 256u) {
        const uint t = i >> 6, d4 = i & 63u;
        ((threadgroup bfloat4 *)&sKV[t][0])[d4] =
            ((device const bfloat4 *)(qkv + ulong(t) * QKV_STRIDE + Q_DIM + KV_DIM + kvOff))[d4];
      }
      for (uint i = tid + 8u * (HD / 4u); i < total4; i += 256u) {
        const uint t = i >> 6, d4 = i & 63u;
        ((threadgroup bfloat4 *)&sKV[t][0])[d4] = bfloat4(0.0bf);
      }
    } else {
      for (uint i = tid; i < n * (HD / 4u); i += 256u) {
        const uint t = i >> 6, d4 = i & 63u;
        const uint slot = (absStart + t) & 2047u;
        ((threadgroup bfloat4 *)&sKV[t][0])[d4] =
            ((device const bfloat4 *)(ringV + ulong(slot) * KV_DIM + kvOff))[d4];
      }
    }
    const bool allLive = !isBlock && (n == kN) && (absStart >= maxRowFirst);
    for (uint qIdx = sg; qIdx < kM; qIdx += 8u) {
      const uint rr = qIdx >> 3;
      const uint rowFirst = (position + rBase + rr + 1u > 2048u) ? (position + rBase + rr + 1u - 2048u) : 0u;
      const bool live = allLive ? true : (isBlock ? (lane < 8u) : (lane < n && (absStart + lane) >= rowFirst));
      const float sc = live ? sS[qIdx][lane] * scaleLog2 : -INFINITY;
      const float tmax = simd_max(sc);
      const float mPrev = sRowM[qIdx];
      const float mNew = max(mPrev, tmax);
      const float rs = (mNew == -INFINITY || mNew == mPrev) ? 1.0f : fast::exp2(mPrev - mNew);
      const float p = live ? fast::exp2(sc - mNew) : 0.0f;
      sP[qIdx][lane] = bfloat(p);
      const float psum = simd_sum(p);
      if (lane == 0u) {
        sRowM[qIdx] = mNew;
        sRowD[qIdx] = sRowD[qIdx] * rs + psum;
        sRowRS[qIdx] = rs;
        if (rs != 1.0f) atomic_store_explicit(&needRescale, 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&needRescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort e = 0; e < o0.get_capacity(); ++e) {
        const auto idx = o0.get_multidimensional_index(e);
        o0[e] *= sRowRS[idx[1]];
      }
#pragma unroll
      for (ushort e = 0; e < o1.get_capacity(); ++e) {
        const auto idx = o1.get_multidimensional_index(e);
        o1[e] *= sRowRS[8u + idx[1]];
      }
    }
    pvOp.run(pMat0, vMat, o0);
    pvOp.run(pMat1, vMat, o1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  for (uint b = start; b < end; b += kN) processTile(min(kN, end - b), first0 + b, false);
  if (split == 0u) processTile(8u, 0u, true);
  if (tid < kM) {
    const uint rr = tid >> 3, hh = tid & 7u;
    device float *p = part + (((ulong(rBase + rr) * 16u + hBase + hh) * SPLITS + split) * (2u + HD));
    p[0] = sRowM[tid];
    p[1] = sRowD[tid];
  }
  const int rowStride = int(SPLITS * (2u + HD));
  device float *dst0 = part + (((ulong(rBase) * 16u + hBase) * SPLITS + split) * (2u + HD)) + 2u;
  device float *dst1 = part + (((ulong(rBase + 1u) * 16u + hBase) * SPLITS + split) * (2u + HD)) + 2u;
  auto ot0 = tensor(dst0, extents<int, int(HD), 8>(), array<int, 2>{1, rowStride});
  auto ot1 = tensor(dst1, extents<int, int(HD), 8>(), array<int, 2>{1, rowStride});
  o0.store(ot0);
  o1.store(ot1);
}

kernel void draft_bf16_attention_d256_nc_combine_s10(device const float *part [[buffer(0)]],
                                                     device bfloat *out [[buffer(1)]],
                                                     uint2 g [[threadgroup_position_in_grid]],
                                                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HD = 256u, VEC = 2u, SPLITS = 10u, Q_DIM = 16u * HD;
  const uint r = g.x, h = g.y;
  device const float *base = part + (ulong(r) * 16u + h) * SPLITS * (2u + HD);
  float mx = -INFINITY;
#pragma unroll
  for (uint s = 0; s < SPLITS; ++s) mx = max(mx, base[s * (2u + HD)]);
  float d = 0.0f;
  float4 sum[VEC] = {float4(0.0f), float4(0.0f)};
#pragma unroll
  for (uint s = 0; s < SPLITS; ++s) {
    device const float *ps = base + s * (2u + HD);
    if (ps[1] > 0.0f) {
      const float w = fast::exp2(ps[0] - mx);
      d += ps[1] * w;
      device const float4 *p4 = (device const float4 *)(ps + 2u);
#pragma unroll
      for (uint vi = 0; vi < VEC; ++vi) sum[vi] = fma(p4[lane + vi * 32u], w, sum[vi]);
    }
  }
  const float inv = d > 0.0f ? 1.0f / d : 0.0f;
  device bfloat4 *op = (device bfloat4 *)(out + ulong(r) * Q_DIM + h * HD);
#pragma unroll
  for (uint vi = 0; vi < VEC; ++vi) op[lane + vi * 32u] = bfloat4(sum[vi] * inv);
}

inline bool m2d_ranks_before(float va, uint ia, float vb, uint ib) { return va > vb || (va == vb && ia < ib); }

// Faster parallel topk16 pass 1: grid (256, rows) of 96 threads (3 simdgroups).
// Each thread holds at most 1 float4 (4 floats); 3 simdgroups merge cleanly.
kernel void draft_topk16_split256(device const float *x [[buffer(0)]], device uint *tmpIds [[buffer(1)]],
                                  device float *tmpVals [[buffer(2)]], constant TopkArgs &a [[buffer(3)]],
                                  uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float gv[3][16];
  threadgroup uint gi[3][16];
  const uint s = g.x, row = g.y;
  const uint n4 = a.n >> 2;
  const uint chunk4 = (n4 + 255u) >> 8; // 94 float4s <= 96 threads
  const uint begin4 = s * chunk4;
  const uint end4 = min(n4, begin4 + chunk4);
  const uint idx4 = begin4 + t;
  const bool valid = idx4 < end4;
  float4 v = valid ? ((device const float4 *)(x + ulong(row) * a.n))[idx4] : float4(-INFINITY);
  const uint baseC = idx4 * 4u;
  const uint id0 = baseC < a.split ? baseC : baseC + a.offset;
  const uint id1 = (baseC + 1u) < a.split ? (baseC + 1u) : (baseC + 1u + a.offset);
  const uint id2 = (baseC + 2u) < a.split ? (baseC + 2u) : (baseC + 2u + a.offset);
  const uint id3 = (baseC + 3u) < a.split ? (baseC + 3u) : (baseC + 3u + a.offset);

  for (uint k = 0; k < 16u; ++k) {
    float bv = v.x;
    uint bi = (v.x == -INFINITY) ? 0xFFFFFFFFu : id0;
    uint bj = 0u;
    if (v.y > bv) { bv = v.y; bi = id1; bj = 1u; }
    if (v.z > bv) { bv = v.z; bi = id2; bj = 2u; }
    if (v.w > bv) { bv = v.w; bi = id3; bj = 3u; }
    const float wv = simd_max(bv);
    const uint wi = simd_min(bv == wv ? bi : 0xFFFFFFFFu);
    if (lane == 0) gv[sg][k] = wv, gi[sg][k] = wi;
    if (bv == wv && bi == wi) {
      if (bj == 0u) v.x = -INFINITY;
      else if (bj == 1u) v.y = -INFINITY;
      else if (bj == 2u) v.z = -INFINITY;
      else v.w = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  uint head[3] = {0, 0, 0};
  const uint outBase = (row * 256u + s) * 16u;
  for (uint k = 0; k < 16u; ++k) {
    uint bestG = 0;
    float bestV = head[0] < 16u ? gv[0][head[0]] : -INFINITY;
    uint bestI = head[0] < 16u ? gi[0][head[0]] : 0xFFFFFFFFu;
    for (uint gg = 1u; gg < 3u; ++gg) {
      const float cv = head[gg] < 16u ? gv[gg][head[gg]] : -INFINITY;
      const uint ci = head[gg] < 16u ? gi[gg][head[gg]] : 0xFFFFFFFFu;
      if (m2d_ranks_before(cv, ci, bestV, bestI)) bestG = gg, bestV = cv, bestI = ci;
    }
    ++head[bestG];
    tmpIds[outBase + k] = bestI;
    tmpVals[outBase + k] = bestV;
  }
}

// Pass 2 for 256 splits: grid (rows, 1) of 256 threads (8 simdgroups, 1 split/thread).
kernel void draft_topk16_merge256(device const uint *tmpIds [[buffer(0)]], device const float *tmpVals [[buffer(1)]],
                                  device uint *ids [[buffer(2)]], device float *vals [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float gv[8][16];
  threadgroup uint gi[8][16];
  float lv[16];
  uint li[16];
  const uint split = sg * 32u + lane;
  const uint base = (row * 256u + split) * 16u;
  for (uint k = 0; k < 16u; ++k) lv[k] = tmpVals[base + k], li[k] = tmpIds[base + k];
  uint head = 0;
  for (uint k = 0; k < 16u; ++k) {
    const float v = head < 16u ? lv[head] : -INFINITY;
    const uint id = head < 16u ? li[head] : 0xFFFFFFFFu;
    const float best = simd_max(v);
    const uint bestId = simd_min(v == best ? id : 0xFFFFFFFFu);
    const uint winner = simd_min(v == best && id == bestId ? lane : 32u);
    if (lane == winner) ++head;
    if (lane == 0) gv[sg][k] = best, gi[sg][k] = bestId;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane != 0) return;
  uint h[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint k = 0; k < 16u; ++k) {
    uint bestG = 0;
    float bestV = h[0] < 16u ? gv[0][h[0]] : -INFINITY;
    uint bestI = h[0] < 16u ? gi[0][h[0]] : 0xFFFFFFFFu;
    for (uint gg = 1u; gg < 8u; ++gg) {
      const float cv = h[gg] < 16u ? gv[gg][h[gg]] : -INFINITY;
      const uint ci = h[gg] < 16u ? gi[gg][h[gg]] : 0xFFFFFFFFu;
      if (m2d_ranks_before(cv, ci, bestV, bestI)) bestG = gg, bestV = cv, bestI = ci;
    }
    ++h[bestG];
    ids[row * 16u + k] = bestI < 0xFFFFFFFFu ? bestI : 0u;
    vals[row * 16u + k] = bestV;
  }
}

// edges[p][i][c] = sum_d pred[a][d] * sel[p][d] * succ[b][d] for candidate c
// at position p after predecessor i: the anchor (i = 0 only) at position 0, or
// position p - 1's candidate i. Codebooks are BF16 [vocab][256].
kernel void draft_edges(device const uint *ids [[buffer(0)]], device const float *sel [[buffer(1)]],
                        device const bfloat *pred [[buffer(2)]], device const bfloat *succ [[buffer(3)]],
                        device float *edges [[buffer(4)]], constant DraftStart &start [[buffer(5)]],
                        uint3 e [[thread_position_in_grid]]) {
  const uint c = e.x, i = e.y, p = e.z;
  if (c >= 16 || i >= 16 || p >= 7) return;
  float s = 0.0f;
  if (p > 0 || i == 0) {
    const ulong a = p ? ids[(p - 1) * 16 + i] : start.anchor, b = ids[p * 16 + c];
    device const bfloat4 *p4 = (device const bfloat4 *)(pred + a * 256);
    device const float4 *s4 = (device const float4 *)(sel + p * 256);
    device const bfloat4 *u4 = (device const bfloat4 *)(succ + b * 256);
    float4 acc = float4(0.0f);
    for (uint d = 0; d < 64; ++d) acc = fma(float4(p4[d]) * s4[d], float4(u4[d]), acc);
    s = (acc.x + acc.y) + (acc.z + acc.w);
  }
  edges[(p * 16 + i) * 16 + c] = s;
}

// Where the target's own tokens lead through the verify tree. Grid: 1 thread.
kernel void draft_accept(device const uint *argmax [[buffer(0)]], device DraftStart &start [[buffer(1)]],
                         constant DraftAcceptArgs &tree [[buffer(2)]]) {
  start.rows = acceptedPath(tree.rows, tree.most, tree.tokens, tree.parents, argmax, start.path);
  start.position = tree.position;
  const uint next = argmax[start.path[start.rows - 1]];
  start.anchor = next < tree.vocab ? next : 0; // the head writes 0xFFFFFFFF when no logit is a number
}

// The captures that join the context, in order, as BF16. Grid: (2560, rows) threads.
kernel void draft_gather(device const float4 *captures [[buffer(0)]], device bfloat4 *context [[buffer(1)]],
                         constant DraftStart &start [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  if (g.y < start.rows) context[ulong(g.y) * 2560 + g.x] = bfloat4(captures[ulong(start.path[g.y]) * 2560 + g.x]);
}

// The anchor's embedding as block row 0; the rows after it hold the mask token's. Grid: 512 threads.
kernel void draft_embed_anchor(device const bfloat4 *embedding [[buffer(0)]], device bfloat4 *block [[buffer(1)]],
                               constant DraftStart &start [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  block[t] = embedding[ulong(start.anchor) * 512 + t];
}
