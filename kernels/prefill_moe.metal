// Chunked prefill MoE kernels on execution_simdgroup matmul2d(16, 32, 16) over native tile-of-64 IQ planes.
//
// Round 5:
//   - Router: exact BF16->FP32 Metal 4 matmul2d (64x64 / 16x32 tiles, 4 SGs, NO half rounding!).
//   - Gate+Up+SiLU: 16 SGs/TG (512 threads, 1 SG per 32-col tile of N=512), ZERO TG, ZERO barriers.
//     Single-pass fused Gate+Up: reads X ONCE and reuses the left cooperative tensor across both G and U,
//     holds only 4 slotRow indices per lane (down from 32), and skips the 2nd M=16 half when nRows <= 16.
//   - Down: 16 SGs/TG (512 threads, 4 N-groups of 512 cols = 2048), ZERO TG, ZERO barriers.
//     Reads contiguous expActBf directly with clamped row pointers (no OOB past nRows).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "iq_entry.h"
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
inline ushort2 pm_lane_quad(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                 ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

// 1. Exact BF16 -> FP32 router matmul on Metal 4 matmul2d (NO half rounding!).
template <ushort kM, ushort kN>
inline void prefill_moe_router_impl(device const bfloat *routerBf16, device const bfloat *xBf, device float *logits,
                                    uint rows, uint2 tg) {
  const uint mBase = tg.y * uint(kM);
  if (mBase >= rows) return;
  const uint nBase = tg.x * uint(kN);
  const uint validM = min(uint(kM), rows - mBase);
  device bfloat *xPtr = const_cast<device bfloat *>(xBf + ulong(mBase) * kPmHidden);
  device bfloat *wPtr = const_cast<device bfloat *>(routerBf16 + ulong(nBase) * kPmHidden);
  device float *yPtr = logits + ulong(mBase) * kPmExperts + nBase;

  auto xt = tensor(xPtr, dextents<int, 2>{int(kPmHidden), int(validM)}, array<int, 2>{1, int(kPmHidden)});
  auto wt = tensor(wPtr, dextents<int, 2>{int(kPmHidden), int(kN)}, array<int, 2>{1, int(kPmHidden)});
  auto yt = tensor(yPtr, dextents<int, 2>{int(kN), int(validM)}, array<int, 2>{1, int(kPmExperts)});
  constexpr auto desc = matmul2d_descriptor(kM, kN, kPmHidden, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto x0 = xt.template slice<kPmHidden, kM>(0, 0);
  auto w0 = wt.template slice<kPmHidden, kN>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
  op.run(x0, w0, acc);
  acc.store(yt);
}

// Grid: (256 / 64, ceil(rows / 64)), Group: (128).
kernel void prefill_moe_router(device const bfloat *routerBf16 [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                               device float *logits [[buffer(2)]], constant uint &rows [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
  prefill_moe_router_impl<64, 64>(routerBf16, xBf, logits, rows, tg);
}

// 1b. Small-batch exact BF16 -> FP32 router matmul: 16x32 tile, 4 SGs (NO half rounding!).
// Grid: (256 / 32, ceil(rows / 16)), Group: (128).
kernel void prefill_moe_router_16x32(device const bfloat *routerBf16 [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                                     device float *logits [[buffer(2)]], constant uint &rows [[buffer(3)]],
                                     uint2 tg [[threadgroup_position_in_grid]]) {
  prefill_moe_router_impl<16, 32>(routerBf16, xBf, logits, rows, tg);
}

// 1c. Small-batch K-split exact BF16 -> FP32 router matmul: 16x32 tile, 8 in-TG K-splits of 256 (~2x faster for M<=160!).
// Grid: (256 / 32, ceil(rows / 16)), Group: (256).
kernel void prefill_moe_router_ksplit(device const bfloat *routerBf16 [[buffer(0)]], device const bfloat *xBf [[buffer(1)]],
                                      device float *logits [[buffer(2)]], constant uint &rows [[buffer(3)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[8][16 * 32];
  const uint mBase = tg.y * 16u;
  if (mBase >= rows) return;
  const uint nBase = tg.x * 32u;
  const uint validM = min(16u, rows - mBase);
  const uint k0 = sg * 256u;
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  const array<int, 2> st{1, int(kPmHidden)};
  auto sampleX = tensor(const_cast<device bfloat *>(xBf + ulong(mBase) * kPmHidden), extents<int, 32, 16>(), st);
  auto sampleW = tensor(const_cast<device bfloat *>(routerBf16 + ulong(nBase) * kPmHidden), extents<int, 32, 32>(), st);
  auto acc = op.template get_destination_cooperative_tensor<decltype(sampleX), decltype(sampleW), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;
  for (uint k = k0; k < k0 + 256u; k += 32u) {
    auto xs = tensor(const_cast<device bfloat *>(xBf + ulong(mBase) * kPmHidden + k), extents<int, 32, 16>(), st);
    auto ws = tensor(const_cast<device bfloat *>(routerBf16 + ulong(nBase) * kPmHidden + k), extents<int, 32, 32>(), st);
    op.run(xs, ws, acc);
  }
  auto pt = tensor(parts[sg], extents<int, 32, 16>(), array<int, 2>{1, 32});
  acc.store(pt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = sg * 32u + lane;
  for (uint idx = tid; idx < validM * 32u; idx += 256u) {
    const uint r = idx >> 5, c = idx & 31u;
    float s = 0.f;
#pragma unroll
    for (uint i = 0; i < 8u; ++i) s += parts[i][idx];
    logits[ulong(mBase + r) * kPmExperts + nBase + c] = s;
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

// 3. Group all routed slots by expert and partition 32-row tile meta into r16 (<=16 rows) then r32 (>16 rows).
kernel void prefill_moe_group(device const uint *ids [[buffer(0)]], device uint *expSlots [[buffer(1)]],
                              device uint *expSlotRows [[buffer(2)]], device uint *tileBuf [[buffer(3)]],
                              constant uint &rows [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[kPmExperts];
  threadgroup atomic_uint cursors[kPmExperts];
  threadgroup uint sTot[8], t16Tot[8], t32Tot[8], gN16[1];
  atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint slots = rows * kPmTopK;
  for (uint s = tid; s < slots; s += 256u)
    atomic_fetch_add_explicit(&counts[ids[s]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cnt = atomic_load_explicit(&counts[tid], memory_order_relaxed);
  const bool forceR16 = (rows <= 256u);
  const uint nFull32 = forceR16 ? 0u : (cnt / kPmTileM);
  const uint rem = cnt - nFull32 * kPmTileM;
  const uint nTiles = forceR16 ? ((cnt + 15u) >> 4) : (nFull32 + (rem ? 1u : 0u));
  const uint n16e = forceR16 ? nTiles : ((rem > 0u && rem <= 16u) ? 1u : 0u);
  const uint n32e = nTiles - n16e;
  const uint sp = simd_prefix_exclusive_sum(cnt);
  const uint p16 = simd_prefix_exclusive_sum(n16e);
  const uint p32 = simd_prefix_exclusive_sum(n32e);
  if (lane == 31u) sTot[sg] = sp + cnt, t16Tot[sg] = p16 + n16e, t32Tot[sg] = p32 + n32e;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sb = 0u, b16 = 0u, b32 = 0u;
  for (uint i = 0; i < sg; ++i) sb += sTot[i], b16 += t16Tot[i], b32 += t32Tot[i];
  const uint myOff = sb + sp;
  const uint my16 = b16 + p16;
  const uint my32 = b32 + p32;
  atomic_store_explicit(&cursors[tid], myOff, memory_order_relaxed);

  if (tid == 255u) {
    const uint n16 = my16 + n16e;
    const uint n32 = my32 + n32e;
    gN16[0] = n16;
    tileBuf[0] = 16u; tileBuf[1] = n16; tileBuf[2] = 1u;  // gu r16 (16x32 cols, n16, 2 SGs/TG)
    tileBuf[3] = 32u; tileBuf[4] = n16; tileBuf[5] = 1u;  // down r16 (32x64 cols, n16, 2 SGs/TG)
    tileBuf[kPrefillTileCount] = n16 + n32;
    tileBuf[kPrefillTileR16Count] = n16;
    tileBuf[kPrefillTileR32Args + 0u] = 16u; tileBuf[kPrefillTileR32Args + 1u] = n32; tileBuf[kPrefillTileR32Args + 2u] = 1u;
    tileBuf[kPrefillTileR32Args + 3u] = 32u; tileBuf[kPrefillTileR32Args + 4u] = n32; tileBuf[kPrefillTileR32Args + 5u] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n16All = gN16[0];
  if (forceR16) {
    for (uint t = 0; t < n16e; ++t) {
      const uint base = kPrefillTileHeader + (my16 + t) * 3u;
      tileBuf[base + 0u] = tid;
      tileBuf[base + 1u] = myOff + t * 16u;
      tileBuf[base + 2u] = min(16u, cnt - t * 16u);
    }
  } else {
    for (uint t = 0; t < nFull32; ++t) {
      const uint base = kPrefillTileHeader + (n16All + my32 + t) * 3u;
      tileBuf[base + 0u] = tid;
      tileBuf[base + 1u] = myOff + t * kPmTileM;
      tileBuf[base + 2u] = kPmTileM;
    }
    if (rem > 0u) {
      const uint idx = (rem <= 16u) ? my16 : (n16All + my32 + nFull32);
      const uint base = kPrefillTileHeader + idx * 3u;
      tileBuf[base + 0u] = tid;
      tileBuf[base + 1u] = myOff + nFull32 * kPmTileM;
      tileBuf[base + 2u] = rem;
    }
  }
  for (uint s = tid; s < slots; s += 256u) {
    const uint e = ids[s];
    const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
    expSlots[pos] = s;
    expSlotRows[pos] = s / kPmTopK;
  }
}

// 4. Split Gate/Up + SiLU on execution_simdgroup matmul2d(16, 32, 16): 2 SGs/TG (sg 0 = gate, sg 1 = up).
//    HAS_M1=false handles <=16 rows with 1 accumulator + 1 KB TG (and a hoisted <=8-row fast path!).
//    Indirect grid: (16, nTiles, 1), Group: (64 = 2 SGs per 32-col tile of N=512).
template <uint TG, uint TU, bool HAS_M1>
inline void prefill_moe_gu_silu_impl(device const uchar *gp0, device const uchar *gp1, device const uchar *gm,
                                     device const uchar *up0, device const uchar *up1, device const uchar *um,
                                     device const bfloat *xBf, device const uint *expSlotRows,
                                     device const uint *tileBuf, device bfloat *actBf,
                                     uint2 tg, uint sg, uint lane, threadgroup bfloat (*tgGate)[32]) {
  const uint tIdx = HAS_M1 ? (tileBuf[kPrefillTileR16Count] + tg.y) : tg.y;
  const uint base = kPrefillTileHeader + tIdx * 3u;
  const uint expert = tileBuf[base + 0u];
  const uint start = tileBuf[base + 1u];
  const uint nRows = tileBuf[base + 2u];
  const uint col0 = tg.x * 32u;
  const ushort2 coord = pm_lane_quad(ushort(lane));
  const ushort l = coord.x >> 2;
  const bool gt8 = nRows > 8u;
  const bool hasM1 = HAS_M1 && (nRows > 16u);
  const bool gt24 = HAS_M1 && (nRows > 24u);

  const uint r00 = expSlotRows[start + min(uint(coord.y), nRows - 1u)];
  const uint r01 = gt8 ? expSlotRows[start + min(uint(coord.y) + 8u, nRows - 1u)] : r00;
  const uint r10 = hasM1 ? expSlotRows[start + min(uint(coord.y) + 16u, nRows - 1u)] : r00;
  const uint r11 = gt24 ? expSlotRows[start + min(uint(coord.y) + 24u, nRows - 1u)] : r10;

  constexpr uint G = kPmHidden >> 5; // 64
  constexpr uint U = kPmHidden >> 8; // 8
  const ulong tileIdx = ulong(expert) * (kPmInter >> 6) + (col0 >> 6);
  const uint rowInTile = (col0 & 63u) + coord.y;

  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto rA = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto rB = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(left), decltype(rA), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(left), decltype(rA), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    acc0[e] = 0.f;
    if constexpr (HAS_M1) acc1[e] = 0.f;
  }

  device const uint4 *x00 = (device const uint4 *)(xBf + ulong(r00) * kPmHidden + 2u * coord.x);
  device const uint4 *x01 = (device const uint4 *)(xBf + ulong(r01) * kPmHidden + 2u * coord.x);
  device const uint4 *x10 = (device const uint4 *)(xBf + ulong(r10) * kPmHidden + 2u * coord.x);
  device const uint4 *x11 = (device const uint4 *)(xBf + ulong(r11) * kPmHidden + 2u * coord.x);

  const auto runMatR8 = [&](auto tag, device const uchar *p0, device const uchar *p1, device const uchar *pm) {
    using F = decltype(tag);
    device const uchar *c0 = p0 + (tileIdx * G * kPmTileRows + rowInTile) * F::P0;
    device const uchar *c1 = p1 + (tileIdx * G * kPmTileRows + rowInTile) * F::P1;
    device const uchar *cm = pm + (tileIdx * U * kPmTileRows + rowInTile) * F::MB;
    for (uint u = 0; u < U; ++u) {
      typename F::SuperMeta sm[4];
      device const uchar *um2 = cm + ulong(u) * kPmTileRows * F::MB;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) sm[j] = F::loadMeta(um2 + 8u * j * F::MB);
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
        const uint4 v0 = x00[g * 4u];
        const bfloat4 a0 = as_type<bfloat4>(v0.xy);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = a0[i], left[4u + i] = a0[i];
        op.run(left, rA, acc0);
        const bfloat4 b0 = as_type<bfloat4>(v0.zw);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = b0[i], left[4u + i] = b0[i];
        op.run(left, rB, acc0);
      }
    }
  };

  const auto runMat = [&](auto tag, device const uchar *p0, device const uchar *p1, device const uchar *pm) {
    using F = decltype(tag);
    device const uchar *c0 = p0 + (tileIdx * G * kPmTileRows + rowInTile) * F::P0;
    device const uchar *c1 = p1 + (tileIdx * G * kPmTileRows + rowInTile) * F::P1;
    device const uchar *cm = pm + (tileIdx * U * kPmTileRows + rowInTile) * F::MB;
    for (uint u = 0; u < U; ++u) {
      typename F::SuperMeta sm[4];
      device const uchar *um2 = cm + ulong(u) * kPmTileRows * F::MB;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) sm[j] = F::loadMeta(um2 + 8u * j * F::MB);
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
          const uint4 v0 = x00[g * 4u];
          const uint4 v1 = x01[g * 4u];
          const bfloat4 a0 = as_type<bfloat4>(v0.xy), a1 = as_type<bfloat4>(v1.xy);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) left[i] = a0[i], left[4u + i] = a1[i];
          op.run(left, rA, acc0);
          const bfloat4 b0 = as_type<bfloat4>(v0.zw), b1 = as_type<bfloat4>(v1.zw);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) left[i] = b0[i], left[4u + i] = b1[i];
          op.run(left, rB, acc0);
        }
        if constexpr (HAS_M1) {
          if (hasM1) {
            const uint4 v0 = x10[g * 4u];
            const uint4 v1 = gt24 ? x11[g * 4u] : v0;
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
    }
  };
  if constexpr (!HAS_M1) {
    if (!gt8) {
      if (sg == 0u) runMatR8(IqFmtTraits<TG>{}, gp0, gp1, gm);
      else          runMatR8(IqFmtTraits<TU>{}, up0, up1, um);
      if (sg == 0u && uint(coord.y) < nRows) {
        *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x]) =
            bfloat4(bfloat(acc0[0]), bfloat(acc0[1]), bfloat(acc0[2]), bfloat(acc0[3]));
        *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x + 16u]) =
            bfloat4(bfloat(acc0[8]), bfloat(acc0[9]), bfloat(acc0[10]), bfloat(acc0[11]));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 1u && uint(coord.y) < nRows) {
        const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x]);
        const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x + 16u]);
        device bfloat *dst = actBf + ulong(start + uint(coord.y)) * kPmInter + col0 + coord.x;
        *(device bfloat4 *)dst =
            bfloat4(bfloat(pm_silu(float(ga.x)) * float(bfloat(acc0[0]))),
                    bfloat(pm_silu(float(ga.y)) * float(bfloat(acc0[1]))),
                    bfloat(pm_silu(float(ga.z)) * float(bfloat(acc0[2]))),
                    bfloat(pm_silu(float(ga.w)) * float(bfloat(acc0[3]))));
        *(device bfloat4 *)(dst + 16u) =
            bfloat4(bfloat(pm_silu(float(gb.x)) * float(bfloat(acc0[8]))),
                    bfloat(pm_silu(float(gb.y)) * float(bfloat(acc0[9]))),
                    bfloat(pm_silu(float(gb.z)) * float(bfloat(acc0[10]))),
                    bfloat(pm_silu(float(gb.w)) * float(bfloat(acc0[11]))));
      }
      return;
    }
  }
  if (sg == 0u) runMat(IqFmtTraits<TG>{}, gp0, gp1, gm);
  else          runMat(IqFmtTraits<TU>{}, up0, up1, um);

  const auto flushPhase = [&](uint rOff, thread const decltype(acc0) &ac) {
    if (sg == 0u) {
      if (rOff + uint(coord.y) < nRows) {
        *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x]) =
            bfloat4(bfloat(ac[0]), bfloat(ac[1]), bfloat(ac[2]), bfloat(ac[3]));
        *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x + 16u]) =
            bfloat4(bfloat(ac[8]), bfloat(ac[9]), bfloat(ac[10]), bfloat(ac[11]));
      }
      if (rOff + uint(coord.y) + 8u < nRows) {
        *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x]) =
            bfloat4(bfloat(ac[4]), bfloat(ac[5]), bfloat(ac[6]), bfloat(ac[7]));
        *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x + 16u]) =
            bfloat4(bfloat(ac[12]), bfloat(ac[13]), bfloat(ac[14]), bfloat(ac[15]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
      const uint r0 = rOff + uint(coord.y), r1 = r0 + 8u;
      if (r0 < nRows) {
        const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x]);
        const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x + 16u]);
        device bfloat *dst = actBf + ulong(start + r0) * kPmInter + col0 + coord.x;
        *(device bfloat4 *)dst =
            bfloat4(bfloat(pm_silu(float(ga.x)) * float(bfloat(ac[0]))),
                    bfloat(pm_silu(float(ga.y)) * float(bfloat(ac[1]))),
                    bfloat(pm_silu(float(ga.z)) * float(bfloat(ac[2]))),
                    bfloat(pm_silu(float(ga.w)) * float(bfloat(ac[3]))));
        *(device bfloat4 *)(dst + 16u) =
            bfloat4(bfloat(pm_silu(float(gb.x)) * float(bfloat(ac[8]))),
                    bfloat(pm_silu(float(gb.y)) * float(bfloat(ac[9]))),
                    bfloat(pm_silu(float(gb.z)) * float(bfloat(ac[10]))),
                    bfloat(pm_silu(float(gb.w)) * float(bfloat(ac[11]))));
      }
      if (r1 < nRows) {
        const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x]);
        const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x + 16u]);
        device bfloat *dst = actBf + ulong(start + r1) * kPmInter + col0 + coord.x;
        *(device bfloat4 *)dst =
            bfloat4(bfloat(pm_silu(float(ga.x)) * float(bfloat(ac[4]))),
                    bfloat(pm_silu(float(ga.y)) * float(bfloat(ac[5]))),
                    bfloat(pm_silu(float(ga.z)) * float(bfloat(ac[6]))),
                    bfloat(pm_silu(float(ga.w)) * float(bfloat(ac[7]))));
        *(device bfloat4 *)(dst + 16u) =
            bfloat4(bfloat(pm_silu(float(gb.x)) * float(bfloat(ac[12]))),
                    bfloat(pm_silu(float(gb.y)) * float(bfloat(ac[13]))),
                    bfloat(pm_silu(float(gb.z)) * float(bfloat(ac[14]))),
                    bfloat(pm_silu(float(gb.w)) * float(bfloat(ac[15]))));
      }
    }
  };
  flushPhase(0u, acc0);
  if constexpr (HAS_M1) {
    if (hasM1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      flushPhase(16u, acc1);
    }
  }
}

template <uint TG, uint TU>
kernel void prefill_moe_gu_silu(device const uchar *gp0 [[buffer(0)]], device const uchar *gp1 [[buffer(1)]],
                                device const uchar *gm [[buffer(2)]], device const uchar *up0 [[buffer(3)]],
                                device const uchar *up1 [[buffer(4)]], device const uchar *um [[buffer(5)]],
                                device const bfloat *xBf [[buffer(6)]], device const uint *expSlotRows [[buffer(7)]],
                                device const uint *tileBuf [[buffer(8)]], device bfloat *actBf [[buffer(9)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tgGate[16][32];
  prefill_moe_gu_silu_impl<TG, TU, true>(gp0, gp1, gm, up0, up1, um, xBf, expSlotRows, tileBuf, actBf, tg, sg, lane, tgGate);
}

template <uint TG, uint TU>
kernel void prefill_moe_gu_silu_r16(device const uchar *gp0 [[buffer(0)]], device const uchar *gp1 [[buffer(1)]],
                                    device const uchar *gm [[buffer(2)]], device const uchar *up0 [[buffer(3)]],
                                    device const uchar *up1 [[buffer(4)]], device const uchar *um [[buffer(5)]],
                                    device const bfloat *xBf [[buffer(6)]], device const uint *expSlotRows [[buffer(7)]],
                                    device const uint *tileBuf [[buffer(8)]], device bfloat *actBf [[buffer(9)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tgGate[16][32];
  prefill_moe_gu_silu_impl<TG, TU, false>(gp0, gp1, gm, up0, up1, um, xBf, expSlotRows, tileBuf, actBf, tg, sg, lane, tgGate);
}

// 5. Routed Down on execution_simdgroup matmul2d(16, 32, 16) reading contiguous expActBf directly!
// Indirect grid: (32, nTiles, 1), Group: (64 = 2 SGs per 64-col tile of 2048 cols).
template <uint TD, uint SG_PER_TG, bool HAS_M1>
inline void prefill_moe_down_impl(device const uchar *dp0, device const uchar *dp1, device const uchar *dm,
                                  device const bfloat *actBf, device const uint *expSlots,
                                  device const uint *tileBuf, device bfloat *expOutBf,
                                  uint2 tg, uint sg, uint lane) {
  using F = IqFmtTraits<TD>;
  const uint tIdx = HAS_M1 ? (tileBuf[kPrefillTileR16Count] + tg.y) : tg.y;
  const uint base = kPrefillTileHeader + tIdx * 3u;
  const uint expert = tileBuf[base + 0u];
  const uint start = tileBuf[base + 1u];
  const uint nRows = tileBuf[base + 2u];
  const uint col0 = (tg.x * SG_PER_TG + sg) * 32u;
  const ushort2 coord = pm_lane_quad(ushort(lane));
  const ushort l = coord.x >> 2;
  const bool hasM1 = HAS_M1 && (nRows > 16u);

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
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(left), decltype(rA), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(left), decltype(rA), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    acc0[e] = 0.f;
    if constexpr (HAS_M1) acc1[e] = 0.f;
  }

  device const bfloat *x0 = actBf + ulong(start) * kPmInter;
  const bool gt8 = nRows > 8u, gt24 = HAS_M1 && (nRows > 24u);
  device const uint4 *p00 = (device const uint4 *)(x0 + ulong(min(uint(coord.y), nRows - 1u)) * kPmInter + 2u * coord.x);
  device const uint4 *p01 = (device const uint4 *)(x0 + ulong(min(uint(coord.y) + 8u, nRows - 1u)) * kPmInter + 2u * coord.x);
  device const uint4 *p10 = (device const uint4 *)(x0 + ulong(min(uint(coord.y) + 16u, nRows - 1u)) * kPmInter + 2u * coord.x);
  device const uint4 *p11 = (device const uint4 *)(x0 + ulong(min(uint(coord.y) + 24u, nRows - 1u)) * kPmInter + 2u * coord.x);
  if constexpr (!HAS_M1) {
    if (!gt8) {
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
          const uint4 v0 = p00[g * 4u];
          const bfloat4 a0 = as_type<bfloat4>(v0.xy);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) left[i] = a0[i], left[4u + i] = a0[i];
          op.run(left, rA, acc0);
          const bfloat4 b0 = as_type<bfloat4>(v0.zw);
#pragma unroll
          for (ushort i = 0; i < 4; ++i) left[i] = b0[i], left[4u + i] = b0[i];
          op.run(left, rB, acc0);
        }
      }
      const uint r0 = coord.y;
      if (r0 < nRows) {
        device bfloat *dst = expOutBf + ulong(expSlots[start + r0]) * kPmHidden + col0 + coord.x;
        *(device bfloat4 *)dst = bfloat4(bfloat(acc0[0]), bfloat(acc0[1]), bfloat(acc0[2]), bfloat(acc0[3]));
        *(device bfloat4 *)(dst + 16u) = bfloat4(bfloat(acc0[8]), bfloat(acc0[9]), bfloat(acc0[10]), bfloat(acc0[11]));
      }
      return;
    }
  }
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
        const uint4 v1 = p01[g * 4u];
        const bfloat4 a0 = as_type<bfloat4>(v0.xy), a1 = as_type<bfloat4>(v1.xy);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = a0[i], left[4u + i] = a1[i];
        op.run(left, rA, acc0);
        const bfloat4 b0 = as_type<bfloat4>(v0.zw), b1 = as_type<bfloat4>(v1.zw);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) left[i] = b0[i], left[4u + i] = b1[i];
        op.run(left, rB, acc0);
      }
      if constexpr (HAS_M1) {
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
  }

  const auto writeHalf = [&](uint rOff, thread const decltype(acc0) &ac) {
    const uint r0 = rOff + coord.y, r1 = r0 + 8u;
    if (r0 < nRows) {
      device bfloat *dst = expOutBf + ulong(expSlots[start + r0]) * kPmHidden + col0 + coord.x;
      *(device bfloat4 *)dst = bfloat4(bfloat(ac[0]), bfloat(ac[1]), bfloat(ac[2]), bfloat(ac[3]));
      *(device bfloat4 *)(dst + 16u) = bfloat4(bfloat(ac[8]), bfloat(ac[9]), bfloat(ac[10]), bfloat(ac[11]));
    }
    if (r1 < nRows) {
      device bfloat *dst = expOutBf + ulong(expSlots[start + r1]) * kPmHidden + col0 + coord.x;
      *(device bfloat4 *)dst = bfloat4(bfloat(ac[4]), bfloat(ac[5]), bfloat(ac[6]), bfloat(ac[7]));
      *(device bfloat4 *)(dst + 16u) = bfloat4(bfloat(ac[12]), bfloat(ac[13]), bfloat(ac[14]), bfloat(ac[15]));
    }
  };
  writeHalf(0u, acc0);
  if constexpr (HAS_M1) if (hasM1) writeHalf(16u, acc1);
}

template <uint TD>
kernel void prefill_moe_down(device const uchar *dp0 [[buffer(0)]], device const uchar *dp1 [[buffer(1)]],
                             device const uchar *dm [[buffer(2)]], device const bfloat *actBf [[buffer(3)]],
                             device const uint *expSlots [[buffer(4)]], device const uint *tileBuf [[buffer(5)]],
                             device bfloat *expOutBf [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  prefill_moe_down_impl<TD, 2u, true>(dp0, dp1, dm, actBf, expSlots, tileBuf, expOutBf, tg, sg, lane);
}

template <uint TD>
kernel void prefill_moe_down_r16(device const uchar *dp0 [[buffer(0)]], device const uchar *dp1 [[buffer(1)]],
                                 device const uchar *dm [[buffer(2)]], device const bfloat *actBf [[buffer(3)]],
                                 device const uint *expSlots [[buffer(4)]], device const uint *tileBuf [[buffer(5)]],
                                 device bfloat *expOutBf [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  prefill_moe_down_impl<TD, 2u, false>(dp0, dp1, dm, actBf, expSlots, tileBuf, expOutBf, tg, sg, lane);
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

#define DEF_PMGU(TG, TU) \
  template [[host_name("prefill_moe_gu_silu_" #TG "_" #TU)]] kernel void prefill_moe_gu_silu<TG, TU>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device const uint*, device const uint*, device bfloat*, uint2, uint, uint); \
  template [[host_name("prefill_moe_gu_silu_r16_" #TG "_" #TU)]] kernel void prefill_moe_gu_silu_r16<TG, TU>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device const uint*, device const uint*, device bfloat*, uint2, uint, uint);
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

#define DEF_PMDN(TD) \
  template [[host_name("prefill_moe_down_" #TD)]] kernel void prefill_moe_down<TD>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device const uint*, device const uint*, device bfloat*, uint2, uint, uint); \
  template [[host_name("prefill_moe_down_r16_" #TD)]] kernel void prefill_moe_down_r16<TD>( \
  device const uchar*, device const uchar*, device const uchar*, \
  device const bfloat*, device const uint*, device const uint*, device bfloat*, uint2, uint, uint);
DEF_PMDN(18)
DEF_PMDN(21)
DEF_PMDN(22)
