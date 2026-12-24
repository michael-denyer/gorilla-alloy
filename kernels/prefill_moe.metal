// Chunked prefill MoE kernels on execution_simdgroup matmul2d(16, 32, 16) over native tile-of-64 IQ planes.
//
// Round 4:
//   - Router: exact BF16->FP32 simdgroup_float8x8 (32x64 tile, 8 SGs, bfloat4 loads; NO half rounding!).
//   - Gate+Up+SiLU: 16 SGs/TG (512 threads, 1 SG per 32-col tile of N=512), ZERO TG, ZERO barriers.
//     Single-pass fused Gate+Up: reads X ONCE and reuses the left cooperative tensor across both G and U,
//     holds only 4 slotRow indices per lane (down from 32), and skips the 2nd M=16 half when nRows <= 16.
//   - Down: 16 SGs/TG (512 threads, 4 N-groups of 512 cols = 2048), ZERO TG, ZERO barriers.
//     Reads contiguous expActBf directly via tensor() without packing through thread-private indices.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "prefill_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint kPmTileRows = 64u;
constant constexpr uint kPmHidden = 2048u;
constant constexpr uint kPmInter = 512u;
constant constexpr uint kPmTopK = 8u;
constant constexpr uint kPmExperts = 256u;
constant constexpr uint kPmTileM = kPrefillMoeTileM; // 32
constant constexpr float kPmLog2e = 1.44269504089f;

inline float pm_silu(float x) { return x / (1.f + fast::exp2(-kPmLog2e * x)); }
inline float pm_sigm(float x) { return 1.f / (1.f + fast::exp2(-kPmLog2e * x)); }
inline uint pm_signs7(uint idx) { return idx | ((popcount(idx) & 1u) << 7); }

inline ushort2 pm_lane_quad(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                 ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

inline void pm_signed_entry(uint2 grid, uint signs, float s, thread half4 &lo, thread half4 &hi) {
  const half sh = half(s);
  const half4 g0 = half4(as_type<uchar4>(grid.x));
  const half4 g1 = half4(as_type<uchar4>(grid.y));
  lo = select(g0, -g0, bool4(signs & 1u, signs & 2u, signs & 4u, signs & 8u)) * sh;
  hi = select(g1, -g1, bool4(signs & 16u, signs & 32u, signs & 64u, signs & 128u)) * sh;
}

template <uint TYPE> struct PmFmt;

template <> struct PmFmt<GGML_IQ2_XS> {
  static constexpr constant uint P0 = 8u, P1 = 1u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) { return {float(*(device const half *)meta)}; }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = uint(*(device const ushort *)(p0 + 2u * l));
    const uint sc = (uint(*p1) >> (4u * (l >> 1))) & 0xFu;
    pm_signed_entry(as_type<uint2>(kIQ2XSGrid[e & 511u]), pm_signs7(e >> 9),
                    m.d * float(1u + 2u * sc) * 0.125f, lo, hi);
  }
};

template <> struct PmFmt<GGML_IQ2_S> {
  static constexpr constant uint P0 = 8u, P1 = 2u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) { return {float(*(device const half *)meta)}; }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint qs_sg = uint(*(device const ushort *)(p0 + 2u * l));
    const uint q = uint(*(device const ushort *)p1);
    const uint sc = (q >> (8u + 4u * (l >> 1))) & 0xFu;
    const uint idx = (qs_sg & 0xFFu) | (((q >> (2u * l)) & 3u) << 8);
    pm_signed_entry(as_type<uint2>(kIQ2SGrid[idx]), qs_sg >> 8,
                    m.d * float(1u + 2u * sc) * 0.125f, lo, hi);
  }
};

template <> struct PmFmt<GGML_IQ3_XXS> {
  static constexpr constant uint P0 = 8u, P1 = 4u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) { return {float(*(device const half *)meta)}; }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint aux = *(device const uint *)p1;
    const uint sg = pm_signs7((aux >> (7u * l)) & 127u);
    const float s = m.d * float(1u + 2u * (aux >> 28)) * 0.25f;
    pm_signed_entry(uint2(kIQ3XXSGrid[q & 0xFFu], kIQ3XXSGrid[q >> 8]), sg, s, lo, hi);
  }
};

template <> struct PmFmt<GGML_IQ3_S> {
  static constexpr constant uint P0 = 12u, P1 = 1u, MB = 6u;
  struct SuperMeta { float d; uint sc; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    const float d = float(*(device const half *)meta);
    const uint sc = uint(*(device const ushort *)(meta + 2u)) | (uint(*(device const ushort *)(meta + 4u)) << 16);
    return {d, sc};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint jg, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint sc = (m.sc >> (4u * jg)) & 0xFu;
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint qh = uint(*p1);
    const uint i0 = (q & 0xFFu) | (((qh >> (2u * l)) & 1u) << 8);
    const uint i1 = (q >> 8) | (((qh >> (2u * l + 1u)) & 1u) << 8);
    pm_signed_entry(uint2(kIQ3SGrid[i0], kIQ3SGrid[i1]), uint(p0[8u + l]),
                    m.d * float(1u + 2u * sc), lo, hi);
  }
};

// 1. Exact BF16 -> FP32 router matmul: 32x64 tile, 8 SGs (simdgroup_float8x8, NO half rounding!).
// Grid: (256 / 64, ceil(rows / 32)), Group: (256).
kernel void prefill_moe_router(device const bfloat *routerBf16 [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                               device float *logits [[buffer(2)]], constant uint &rows [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint mBase = tg.y * 32u;
  const uint nBase = tg.x * 64u;
  const uint sgM = (sg >> 2) * 16u;
  const uint sgN = (sg & 3u) * 16u;
  const uint tid = sg * 32u + lane;

  threadgroup float shX[32][32];
  threadgroup float shW[64][32];
  simdgroup_float8x8 acc[2][2];
#pragma unroll
  for (uint r = 0; r < 2u; ++r)
#pragma unroll
    for (uint c = 0; c < 2u; ++c) acc[r][c] = simdgroup_float8x8(0.f);

  for (uint k0 = 0; k0 < kPmHidden; k0 += 32u) {
    {
      const uint r = tid >> 3, c4 = (tid & 7u) * 4u;
      const uint gr = mBase + r;
      const float4 v = gr < rows ? float4(*(device const bfloat4 *)(xBf + ulong(gr) * kPmHidden + k0 + c4)) : float4(0.f);
      shX[r][c4 + 0u] = v.x; shX[r][c4 + 1u] = v.y; shX[r][c4 + 2u] = v.z; shX[r][c4 + 3u] = v.w;
    }
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint n = pass * 32u + (tid >> 3), c4 = (tid & 7u) * 4u;
      const float4 v = float4(*(device const bfloat4 *)(routerBf16 + ulong(nBase + n) * kPmHidden + k0 + c4));
      shW[n][c4 + 0u] = v.x; shW[n][c4 + 1u] = v.y; shW[n][c4 + 2u] = v.z; shW[n][c4 + 3u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint kk = 0; kk < 32u; kk += 8u) {
      simdgroup_float8x8 x0, x1, w0, w1;
      simdgroup_load(x0, &shX[sgM + 0u][kk], 32);
      simdgroup_load(x1, &shX[sgM + 8u][kk], 32);
      simdgroup_load(w0, &shW[sgN + 0u][kk], 32, ulong2(0, 0), true);
      simdgroup_load(w1, &shW[sgN + 8u][kk], 32, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[0][0], x0, w0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], x0, w1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], x1, w0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], x1, w1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float *shOut = &shW[0][0];
#pragma unroll
  for (uint r = 0; r < 2u; ++r)
#pragma unroll
    for (uint c = 0; c < 2u; ++c)
      simdgroup_store(acc[r][c], shOut + (sgM + r * 8u) * 64u + (sgN + c * 8u), 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 32u * 64u; e += 256u) {
    const uint r = e >> 6, c = e & 63u;
    if (mBase + r < rows) logits[ulong(mBase + r) * kPmExperts + nBase + c] = shOut[e];
  }
}

// 1b. Small-batch exact BF16 -> FP32 router matmul: 16x32 tile, 4 SGs (simdgroup_float8x8, NO half rounding!).
// Grid: (256 / 32, ceil(rows / 16)), Group: (128).
kernel void prefill_moe_router_16x32(device const bfloat *routerBf16 [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                                     device float *logits [[buffer(2)]], constant uint &rows [[buffer(3)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  const uint mBase = tg.y * 16u;
  if (mBase >= rows) return;
  const uint nBase = tg.x * 32u;
  const uint sgM = (sg >> 1) * 8u;
  const uint sgN = (sg & 1u) * 16u;
  const uint tid = sg * 32u + lane;

  threadgroup float shX[16][32];
  threadgroup float shW[32][32];
  simdgroup_float8x8 acc[2];
  acc[0] = simdgroup_float8x8(0.f);
  acc[1] = simdgroup_float8x8(0.f);

  const uint rLoad = tid >> 3;
  const uint c4Load = (tid & 7u) * 4u;
  const uint gr = mBase + rLoad;
  for (uint k0 = 0; k0 < kPmHidden; k0 += 32u) {
    {
      const float4 v = gr < rows ? float4(*(device const bfloat4 *)(xBf + ulong(gr) * kPmHidden + k0 + c4Load)) : float4(0.f);
      shX[rLoad][c4Load + 0u] = v.x;
      shX[rLoad][c4Load + 1u] = v.y;
      shX[rLoad][c4Load + 2u] = v.z;
      shX[rLoad][c4Load + 3u] = v.w;
    }
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint n = pass * 16u + rLoad;
      const float4 v = float4(*(device const bfloat4 *)(routerBf16 + ulong(nBase + n) * kPmHidden + k0 + c4Load));
      shW[n][c4Load + 0u] = v.x;
      shW[n][c4Load + 1u] = v.y;
      shW[n][c4Load + 2u] = v.z;
      shW[n][c4Load + 3u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint kk = 0; kk < 32u; kk += 8u) {
      simdgroup_float8x8 x0, w0, w1;
      simdgroup_load(x0, &shX[sgM][kk], 32);
      simdgroup_load(w0, &shW[sgN + 0u][kk], 32, ulong2(0, 0), true);
      simdgroup_load(w1, &shW[sgN + 8u][kk], 32, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[0], x0, w0, acc[0]);
      simdgroup_multiply_accumulate(acc[1], x0, w1, acc[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float *shOut = &shW[0][0];
  simdgroup_store(acc[0], shOut + sgM * 32u + sgN, 32);
  simdgroup_store(acc[1], shOut + sgM * 32u + sgN + 8u, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 16u * 32u; e += 128u) {
    const uint r = e >> 5, c = e & 31u;
    if (mBase + r < rows) logits[ulong(mBase + r) * kPmExperts + nBase + c] = shOut[e];
  }
}

// 2. Top-8 routing softmax + shared expert sigmoid gate. Grid: (rows), Group: (256).
kernel void prefill_moe_route(device const float *logits [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                              device const float *sharedGateW [[buffer(2)]], device uint *ids [[buffer(3)]],
                              device float *weights [[buffer(4)]], device float *sharedGate [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[8];
  threadgroup float candV[64];
  threadgroup uint candI[64];
  const float my = logits[ulong(row) * kPmExperts + tid];
  bool taken = false;
  for (uint r = 0; r < kPmTopK; ++r) {
    const float cand = taken ? -INFINITY : my;
    const float m = simd_max(cand);
    const uint idx = simd_min(cand == m && !taken ? tid : 0xFFFFFFFFu);
    if (lane == 0u) candV[sg * 8u + r] = m, candI[sg * 8u + r] = idx;
    if (tid == idx) taken = true;
  }
  float part = 0.f;
  const ulong rowOff = ulong(row) * kPmHidden;
  for (uint i = 0; i < 8u; ++i) {
    const uint d = tid + 256u * i;
    part += float(xBf[rowOff + d]) * sharedGateW[d];
  }
  const float pv = simd_sum(part);
  if (lane == 0u) scratch[sg] = pv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float v0 = candV[lane], v1 = candV[lane + 32u];
    const uint i0 = candI[lane], i1 = candI[lane + 32u];
    bool t0 = false, t1 = false;
    float chosenV[8];
    uint chosenI[8];
    for (uint r = 0; r < kPmTopK; ++r) {
      const float c0 = t0 ? -INFINITY : v0;
      const float c1 = t1 ? -INFINITY : v1;
      const float best = c0 >= c1 ? c0 : c1;
      const uint bestIdx = (c0 > c1 || (c0 == c1 && i0 < i1)) ? i0 : i1;
      const float m = simd_max(best);
      const uint idx = simd_min(best == m ? bestIdx : 0xFFFFFFFFu);
      chosenV[r] = m;
      chosenI[r] = idx;
      if (i0 == idx) t0 = true;
      if (i1 == idx) t1 = true;
    }
    if (lane == 0u) {
      float gate = 0.f;
      for (uint k = 0; k < 8u; ++k) gate += scratch[k];
      sharedGate[row] = pm_sigm(gate);
      const float lmax = chosenV[0];
      float ev[8], sum = 0.f;
      for (uint r = 0; r < kPmTopK; ++r) ev[r] = fast::exp2((chosenV[r] - lmax) * kPmLog2e), sum += ev[r];
      for (uint r = 0; r < kPmTopK; ++r) ids[ulong(row) * kPmTopK + r] = chosenI[r], weights[ulong(row) * kPmTopK + r] = ev[r] / sum;
    }
  }
}

// 3. Group all routed slots by expert and build flat 32-row tile meta + indirect dispatch grids.
kernel void prefill_moe_group(device const uint *ids [[buffer(0)]], device uint *expSlots [[buffer(1)]],
                              device uint *expSlotRows [[buffer(2)]], device uint *tileBuf [[buffer(3)]],
                              constant uint &rows [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[kPmExperts];
  threadgroup atomic_uint cursors[kPmExperts];
  threadgroup uint sTot[8], tTot[8];
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint slots = rows * kPmTopK;
  for (uint s = tid; s < slots; s += 256u)
    atomic_fetch_add_explicit(&counts[ids[s]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cnt = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const uint nTiles = (cnt + kPmTileM - 1u) / kPmTileM;
  const uint sp = simd_prefix_exclusive_sum(cnt);
  const uint tp = simd_prefix_exclusive_sum(nTiles);
  if (lane == 31u) sTot[sg] = sp + cnt, tTot[sg] = tp + nTiles;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sb = 0u, tb = 0u;
  for (uint i = 0; i < sg; ++i) sb += sTot[i], tb += tTot[i];
  const uint myOff = sb + sp;
  const uint myTOff = tb + tp;
  atomic_store_explicit(&cursors[tid], myOff, memory_order_relaxed);

  if (tid == 255u) {
    const uint totalTiles = myTOff + nTiles;
    tileBuf[0] = totalTiles; tileBuf[1] = 1u; tileBuf[2] = 1u; // gate+up indirect grid (16 SGs x 32 cols = 512)
    tileBuf[3] = totalTiles; tileBuf[4] = 4u; tileBuf[5] = 1u; // down indirect grid (4 x 16 SGs x 32 cols = 2048)
    tileBuf[kPrefillTileCount] = totalTiles;
    tileBuf[7] = 0u;
  }
  for (uint t = 0; t < nTiles; ++t) {
    const uint base = kPrefillTileHeader + (myTOff + t) * 3u;
    tileBuf[base + 0u] = tid;
    tileBuf[base + 1u] = myOff + t * kPmTileM;
    tileBuf[base + 2u] = min(kPmTileM, cnt - t * kPmTileM);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < slots; s += 256u) {
    const uint e = ids[s];
    const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
    expSlots[pos] = s;
    expSlotRows[pos] = s / kPmTopK;
  }
}

// 4. Single-pass fused Gate + Up + SiLU on execution_simdgroup matmul2d(16, 32, 16)!
// Reads X ONCE, reuses left cooperative tensor across both gate and up, ZERO TG, ZERO barriers,
// holds only 4 slotRow indices per lane!
// Indirect grid: (nTiles, 1, 1), Group: (512 = 16 SGs, 1 SG per 32-col tile of N=512).
template <uint TG, uint TU>
kernel void prefill_moe_gu_silu(device const uchar *gp0 [[buffer(0)]], device const uchar *gp1 [[buffer(1)]],
                                device const uchar *gm [[buffer(2)]], device const uchar *up0 [[buffer(3)]],
                                device const uchar *up1 [[buffer(4)]], device const uchar *um [[buffer(5)]],
                                device const bfloat *xBf [[buffer(6)]], device const uint *expSlotRows [[buffer(7)]],
                                device const uint *tileBuf [[buffer(8)]], device bfloat *actBf [[buffer(9)]],
                                uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  using FG = PmFmt<TG>;
  using FU = PmFmt<TU>;
  const uint base = kPrefillTileHeader + t * 3u;
  const uint expert = tileBuf[base + 0u];
  const uint start = tileBuf[base + 1u];
  const uint nRows = tileBuf[base + 2u];
  const uint col0 = sg * 32u;
  const ushort2 coord = pm_lane_quad(ushort(lane));
  const ushort l = coord.x >> 2;
  const bool gt8 = nRows > 8u;
  const bool hasM1 = nRows > 16u;
  const bool gt24 = nRows > 24u;

  const uint r00 = expSlotRows[start + min(uint(coord.y), nRows - 1u)];
  const uint r01 = gt8 ? expSlotRows[start + min(uint(coord.y) + 8u, nRows - 1u)] : r00;
  const uint r10 = hasM1 ? expSlotRows[start + min(uint(coord.y) + 16u, nRows - 1u)] : r00;
  const uint r11 = gt24 ? expSlotRows[start + min(uint(coord.y) + 24u, nRows - 1u)] : r10;

  constexpr uint G = kPmHidden >> 5; // 64
  constexpr uint U = kPmHidden >> 8; // 8
  const ulong tileIdx = ulong(expert) * (kPmInter >> 6) + (col0 >> 6);
  const uint rowInTile = (col0 & 63u) + coord.y;

  device const uchar *gc0 = gp0 + (tileIdx * G * kPmTileRows + rowInTile) * FG::P0;
  device const uchar *gc1 = gp1 + (tileIdx * G * kPmTileRows + rowInTile) * FG::P1;
  device const uchar *gcm = gm  + (tileIdx * U * kPmTileRows + rowInTile) * FG::MB;
  device const uchar *uc0 = up0 + (tileIdx * G * kPmTileRows + rowInTile) * FU::P0;
  device const uchar *uc1 = up1 + (tileIdx * G * kPmTileRows + rowInTile) * FU::P1;
  device const uchar *ucm = um  + (tileIdx * U * kPmTileRows + rowInTile) * FU::MB;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left0 = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto left1 = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto rA = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto rB = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto g0 = op.template get_destination_cooperative_tensor<decltype(left0), decltype(rA), float>();
  auto g1 = op.template get_destination_cooperative_tensor<decltype(left0), decltype(rA), float>();
  auto u0 = op.template get_destination_cooperative_tensor<decltype(left0), decltype(rA), float>();
  auto u1 = op.template get_destination_cooperative_tensor<decltype(left0), decltype(rA), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) g0[e] = 0.f, g1[e] = 0.f, u0[e] = 0.f, u1[e] = 0.f;

  device const uint4 *x00 = (device const uint4 *)(xBf + ulong(r00) * kPmHidden + 2u * coord.x);
  device const uint4 *x01 = (device const uint4 *)(xBf + ulong(r01) * kPmHidden + 2u * coord.x);
  device const uint4 *x10 = (device const uint4 *)(xBf + ulong(r10) * kPmHidden + 2u * coord.x);
  device const uint4 *x11 = (device const uint4 *)(xBf + ulong(r11) * kPmHidden + 2u * coord.x);

  for (uint u = 0; u < U; ++u) {
    typename FG::SuperMeta gsm[4];
    typename FU::SuperMeta usm[4];
    device const uchar *gum = gcm + ulong(u) * kPmTileRows * FG::MB;
    device const uchar *uum = ucm + ulong(u) * kPmTileRows * FU::MB;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      gsm[j] = FG::loadMeta(gum + 8u * j * FG::MB);
      usm[j] = FU::loadMeta(uum + 8u * j * FU::MB);
    }
    for (uint jg = 0; jg < 8u; ++jg) {
      const uint g = u * 8u + jg;
      // Load X once for BOTH gate and up!
      const uint4 v0 = x00[g * 4u];
      const uint4 v1 = gt8 ? x01[g * 4u] : v0;
      const bfloat4 a0 = as_type<bfloat4>(v0.xy), a1 = as_type<bfloat4>(v1.xy);
      const bfloat4 b0 = as_type<bfloat4>(v0.zw), b1 = as_type<bfloat4>(v1.zw);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) left0[i] = a0[i], left0[4u + i] = a1[i], left1[i] = b0[i], left1[4u + i] = b1[i];

      // Gate decode + accumulate
      {
        device const uchar *gg0 = gc0 + ulong(g) * kPmTileRows * FG::P0;
        device const uchar *gg1 = gc1 + ulong(g) * kPmTileRows * FG::P1;
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
          half4 lo, hi;
          FG::decodeEntry(gg0 + 8u * j * FG::P0, gg1 + 8u * j * FG::P1, gsm[j], jg, l, lo, hi);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) rA[4u * j + i] = lo[i], rB[4u * j + i] = hi[i];
        }
        op.run(left0, rA, g0);
        op.run(left1, rB, g0);
        if (hasM1) {
          const uint4 w0 = x10[g * 4u];
          const uint4 w1 = gt24 ? x11[g * 4u] : w0;
          const bfloat4 c0 = as_type<bfloat4>(w0.xy), c1 = as_type<bfloat4>(w1.xy);
          const bfloat4 d0 = as_type<bfloat4>(w0.zw), d1 = as_type<bfloat4>(w1.zw);
          auto l0 = left0, l1 = left1;
#pragma unroll
          for (ushort i = 0; i < 4; ++i) l0[i] = c0[i], l0[4u + i] = c1[i], l1[i] = d0[i], l1[4u + i] = d1[i];
          op.run(l0, rA, g1);
          op.run(l1, rB, g1);
        }
      }
      // Up decode + accumulate (reusing left0/left1!)
      {
        device const uchar *ug0 = uc0 + ulong(g) * kPmTileRows * FU::P0;
        device const uchar *ug1 = uc1 + ulong(g) * kPmTileRows * FU::P1;
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
          half4 lo, hi;
          FU::decodeEntry(ug0 + 8u * j * FU::P0, ug1 + 8u * j * FU::P1, usm[j], jg, l, lo, hi);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) rA[4u * j + i] = lo[i], rB[4u * j + i] = hi[i];
        }
        op.run(left0, rA, u0);
        op.run(left1, rB, u0);
        if (hasM1) {
          const uint4 w0 = x10[g * 4u];
          const uint4 w1 = gt24 ? x11[g * 4u] : w0;
          const bfloat4 c0 = as_type<bfloat4>(w0.xy), c1 = as_type<bfloat4>(w1.xy);
          const bfloat4 d0 = as_type<bfloat4>(w0.zw), d1 = as_type<bfloat4>(w1.zw);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) left0[i] = c0[i], left0[4u + i] = c1[i], left1[i] = d0[i], left1[4u + i] = d1[i];
          op.run(left0, rA, u1);
          op.run(left1, rB, u1);
        }
      }
    }
  }

  const auto act = [](float gv, float uv) -> bfloat {
    return bfloat(pm_silu(float(bfloat(gv))) * float(bfloat(uv)));
  };
  const auto writeHalf = [&](uint rOff, thread const decltype(g0) &gv, thread const decltype(u0) &uv) {
    const uint r0 = rOff + coord.y, r1 = r0 + 8u;
    if (r0 < nRows) {
      device bfloat *dst = actBf + ulong(start + r0) * kPmInter + col0 + coord.x;
#pragma unroll
      for (uint i = 0; i < 4u; ++i) dst[i] = act(gv[i], uv[i]), dst[16u + i] = act(gv[8u + i], uv[8u + i]);
    }
    if (r1 < nRows) {
      device bfloat *dst = actBf + ulong(start + r1) * kPmInter + col0 + coord.x;
#pragma unroll
      for (uint i = 0; i < 4u; ++i) dst[i] = act(gv[4u + i], uv[4u + i]), dst[16u + i] = act(gv[12u + i], uv[12u + i]);
    }
  };
  writeHalf(0u, g0, u0);
  if (hasM1) writeHalf(16u, g1, u1);
}

// 5. Routed Down on execution_simdgroup matmul2d(16, 32, 16) reading contiguous expActBf directly!
// Indirect grid: (nTiles, 4, 1), Group: (512 = 16 SGs, 1 SG per 32-col tile of 512 cols).
template <uint TD>
kernel void prefill_moe_down(device const uchar *dp0 [[buffer(0)]], device const uchar *dp1 [[buffer(1)]],
                             device const uchar *dm [[buffer(2)]], device const bfloat *actBf [[buffer(3)]],
                             device const uint *expSlots [[buffer(4)]], device const uint *tileBuf [[buffer(5)]],
                             device bfloat *expOutBf [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  using F = PmFmt<TD>;
  const uint base = kPrefillTileHeader + tg.x * 3u;
  const uint expert = tileBuf[base + 0u];
  const uint start = tileBuf[base + 1u];
  const uint nRows = tileBuf[base + 2u];
  const uint col0 = tg.y * 512u + sg * 32u;
  const ushort2 coord = pm_lane_quad(ushort(lane));
  const ushort l = coord.x >> 2;
  const bool hasM1 = nRows > 16u;

  constexpr uint G = kPmInter >> 5; // 16
  constexpr uint U = kPmInter >> 8; // 2
  const ulong tileIdx = ulong(expert) * (kPmHidden >> 6) + (col0 >> 6);
  const uint rowInTile = (col0 & 63u) + coord.y;

  device const uchar *c0 = dp0 + (tileIdx * G * kPmTileRows + rowInTile) * F::P0;
  device const uchar *c1 = dp1 + (tileIdx * G * kPmTileRows + rowInTile) * F::P1;
  device const uchar *cm = dm  + (tileIdx * U * kPmTileRows + rowInTile) * F::MB;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto rA = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto rB = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  const array<int, 2> stX{1, int(kPmInter)};
  device bfloat *x0 = const_cast<device bfloat *>(actBf + ulong(start) * kPmInter);
  auto sampleA = tensor(x0, extents<int, 16, 16>(), stX);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(rA), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(sampleA), decltype(rA), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc0[e] = 0.f, acc1[e] = 0.f;

  // Note: IQ native planes interleave Lo (k%8<4) into rA and Hi (k%8>=4) into rB, so match that lane order via uint4 loads.
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  const bool gt8 = nRows > 8u, gt24 = nRows > 24u;
  device const uint4 *p00 = (device const uint4 *)(x0 + ulong(min(uint(coord.y), nRows - 1u)) * kPmInter + 2u * coord.x);
  device const uint4 *p01 = (device const uint4 *)(x0 + ulong(gt8 ? (uint(coord.y) + 8u) : 0u) * kPmInter + 2u * coord.x);
  device const uint4 *p10 = (device const uint4 *)(x0 + ulong(hasM1 ? (uint(coord.y) + 16u) : 0u) * kPmInter + 2u * coord.x);
  device const uint4 *p11 = (device const uint4 *)(x0 + ulong(gt24 ? (uint(coord.y) + 24u) : 0u) * kPmInter + 2u * coord.x);
  for (uint u = 0; u < U; ++u) {
    typename F::SuperMeta sm[4];
    device const uchar *um = cm + ulong(u) * kPmTileRows * F::MB;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) sm[j] = F::loadMeta(um + 8u * j * F::MB);
    for (uint jg = 0; jg < 8u; ++jg) {
      const uint g = u * 8u + jg;
      device const uchar *g0 = c0 + ulong(g) * kPmTileRows * F::P0;
      device const uchar *g1 = c1 + ulong(g) * kPmTileRows * F::P1;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        half4 lo, hi;
        F::decodeEntry(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, sm[j], jg, l, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) rA[4u * j + i] = lo[i], rB[4u * j + i] = hi[i];
      }
      {
        const uint4 v0 = p00[g * 4u];
        const uint4 v1 = gt8 ? p01[g * 4u] : v0;
        const bfloat4 a0 = as_type<bfloat4>(v0.xy), a1 = as_type<bfloat4>(v1.xy);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = a0[i], left[4u + i] = a1[i];
        op.run(left, rA, acc0);
        const bfloat4 b0 = as_type<bfloat4>(v0.zw), b1 = as_type<bfloat4>(v1.zw);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = b0[i], left[4u + i] = b1[i];
        op.run(left, rB, acc0);
      }
      if (hasM1) {
        const uint4 v0 = p10[g * 4u];
        const uint4 v1 = gt24 ? p11[g * 4u] : v0;
        const bfloat4 a0 = as_type<bfloat4>(v0.xy), a1 = as_type<bfloat4>(v1.xy);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = a0[i], left[4u + i] = a1[i];
        op.run(left, rA, acc1);
        const bfloat4 b0 = as_type<bfloat4>(v0.zw), b1 = as_type<bfloat4>(v1.zw);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = b0[i], left[4u + i] = b1[i];
        op.run(left, rB, acc1);
      }
    }
  }

  const auto writeHalf = [&](uint rOff, thread const decltype(acc0) &ac) {
    const uint r0 = rOff + coord.y, r1 = r0 + 8u;
    if (r0 < nRows) {
      device bfloat *dst = expOutBf + ulong(expSlots[start + r0]) * kPmHidden + col0 + coord.x;
#pragma unroll
      for (uint i = 0; i < 4u; ++i) dst[i] = bfloat(ac[i]), dst[16u + i] = bfloat(ac[8u + i]);
    }
    if (r1 < nRows) {
      device bfloat *dst = expOutBf + ulong(expSlots[start + r1]) * kPmHidden + col0 + coord.x;
#pragma unroll
      for (uint i = 0; i < 4u; ++i) dst[i] = bfloat(ac[4u + i]), dst[16u + i] = bfloat(ac[12u + i]);
    }
  };
  writeHalf(0u, acc0);
  if (hasM1) writeHalf(16u, acc1);
}

// 6. Combine routed expert outputs + shared expert output -> branchBf [rows][2048].
// Grid: (512, rows), group: (256, 1).
kernel void prefill_moe_combine(device const bfloat *expOutBf [[buffer(0)]], device const float *routeW [[buffer(1)]],
                                device const bfloat *sharedOutBf [[buffer(2)]], device const float *sharedGate [[buffer(3)]],
                                device bfloat *branchBf [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, row = gid.y;
  device const bfloat4 *src = (device const bfloat4 *)(expOutBf + ulong(row) * kPmTopK * kPmHidden);
  device const float *w = routeW + ulong(row) * kPmTopK;
  float4 acc = float4(((device const bfloat4 *)(sharedOutBf + ulong(row) * kPmHidden))[d4]) * sharedGate[row];
  for (uint k = 0; k < kPmTopK; ++k) {
    acc = fma(float4(src[k * (kPmHidden >> 2) + d4]), float4(w[k]), acc);
  }
  ((device bfloat4 *)(branchBf + ulong(row) * kPmHidden))[d4] = bfloat4(acc);
}

#define DEF_PMGU(TG, TU) template [[host_name("prefill_moe_gu_silu_" #TG "_" #TU)]] kernel void prefill_moe_gu_silu<TG, TU>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device const uint*, device const uint*, device bfloat*, uint, uint, uint);
DEF_PMGU(17, 17)
DEF_PMGU(17, 18)
DEF_PMGU(17, 21)
DEF_PMGU(17, 22)
DEF_PMGU(18, 17)
DEF_PMGU(18, 18)
DEF_PMGU(18, 21)
DEF_PMGU(18, 22)
DEF_PMGU(21, 17)
DEF_PMGU(21, 18)
DEF_PMGU(21, 21)
DEF_PMGU(21, 22)
DEF_PMGU(22, 17)
DEF_PMGU(22, 18)
DEF_PMGU(22, 21)
DEF_PMGU(22, 22)

#define DEF_PMDN(TD) template [[host_name("prefill_moe_down_" #TD)]] kernel void prefill_moe_down<TD>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device const uint*, device const uint*, device bfloat*, uint2, uint, uint);
DEF_PMDN(18)
DEF_PMDN(21)
DEF_PMDN(22)
