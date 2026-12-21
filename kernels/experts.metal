// Grouped routed experts and routing/grouping kernels.
//
// moe_group_fast partitions each active expert's slots into work items of at
// most 2 slots each (packed as expert | (s0 << 8) | (s1 << 16), s1 == 0xFF for
// a 1-slot item) stored at groups[kGroupItems..], count at groups[kGroupNItems].
// For 8 verify rows (64 routed slots across ~31 experts), ~43 items run in
// parallel with no long-tail stall on popular experts, and the repeated ~2.7 MB
// of popular expert weights hits L2 cache.
//
// experts_hybrid_<TYPE> runs each work item on plain FMAs with threadgroup-
// cached IQ grids. Every slot uses the exact same per-lane decode, FMA order,
// and butterfly reduction order regardless of which or how many other slots
// share its expert, so speculative verification is bit-identical to greedy.
#include <metal_stdlib>
#include "quant.h"
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kExpSimds = 4;
constant constexpr uint kExpRows = 8; // 8 rows/simdgroup => 32 rows/threadgroup
constant constexpr uint kGroupNItems = 400; // unused tail of slot list (max routed slots = 16*8 = 128 -> 257..384)
constant constexpr uint kGroupItems = 530;  // up to 128 packed items in [530..657]
constant constexpr float kExpLog2e = 1.44269504089f;

inline float exp_simd_sum(float v) {
  v += simd_shuffle_xor(v, 16);
  v += simd_shuffle_xor(v, 8);
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

inline float exp_dot8(float4 wa, float4 wb, float4 xa, float4 xb) {
#pragma clang fp reassociate(off)
  return fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w,
         fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, wb.w * xb.w)))))));
}

template <uint TYPE>
inline void exp_load_grid_tg(uint tid, threadgroup half4 *g3s, threadgroup half4 *g3x,
                             threadgroup ulong *g2x, threadgroup ulong *g2s) {
  if (TYPE == GGML_IQ3_S) {
    for (uint i = tid; i < 512; i += 32 * kExpSimds) {
      const uint g = kIQ3SGrid[i];
      g3s[i] = half4(half(uchar(g)), half(uchar(g >> 8)), half(uchar(g >> 16)), half(uchar(g >> 24)));
    }
  } else if (TYPE == GGML_IQ3_XXS) {
    for (uint i = tid; i < 256; i += 32 * kExpSimds) {
      const uint g = kIQ3XXSGrid[i];
      g3x[i] = half4(half(uchar(g)), half(uchar(g >> 8)), half(uchar(g >> 16)), half(uchar(g >> 24)));
    }
  } else if (TYPE == GGML_IQ2_XS) {
    for (uint i = tid; i < 512; i += 32 * kExpSimds) g2x[i] = kIQ2XSGrid[i];
  } else {
    for (uint i = tid; i < 1024; i += 32 * kExpSimds) g2s[i] = kIQ2SGrid[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TYPE>
inline void exp_decode8_tg(device const uchar *we, uint row, ulong rowBytes, uint kb, uint lane,
                           threadgroup const half4 *g3s, threadgroup const half4 *g3x,
                           threadgroup const ulong *g2x, threadgroup const ulong *g2s,
                           thread float4 &wa, thread float4 &wb, thread float &db) {
  const uint ib = lane >> 2, l = lane & 3;
  if (TYPE == GGML_IQ3_S) {
    device const uchar *b = we + ulong(row) * rowBytes + 110 * kb;
    const uint h = b[66 + ib];
    const uchar sc = b[106 + (ib >> 1)];
    db = rdh(b) * float(1 + 2 * ((ib & 1) ? (sc >> 4) : (sc & 0xF)));
    const uint s = b[74 + lane];
    const uint q = rd16(b + 2 + 2 * lane);
    wa = float4(g3s[(q & 255u) | ((h << (8 - 2 * l)) & 256u)]);
    wb = float4(g3s[(q >> 8) | ((h << (7 - 2 * l)) & 256u)]);
    wa *= float4((s & 1) ? -1.f : 1.f, (s & 2) ? -1.f : 1.f, (s & 4) ? -1.f : 1.f, (s & 8) ? -1.f : 1.f);
    wb *= float4((s & 16) ? -1.f : 1.f, (s & 32) ? -1.f : 1.f, (s & 64) ? -1.f : 1.f, (s & 128) ? -1.f : 1.f);
  } else if (TYPE == GGML_IQ3_XXS) {
    device const uchar *b = we + ulong(row) * rowBytes + 98 * kb;
    device const uchar *ss = b + 66 + 4 * ib;
    const uint aux = uint(ss[0]) | (uint(ss[1]) << 8) | (uint(ss[2]) << 16) | (uint(ss[3]) << 24);
    db = rdh(b) * (0.5f + float(aux >> 28)) * 0.5f;
    const uint s = signs7((aux >> (7 * l)) & 127u);
    const uint q = rd16(b + 2 + 2 * lane);
    wa = float4(g3x[q & 255u]);
    wb = float4(g3x[q >> 8]);
    wa *= float4((s & 1) ? -1.f : 1.f, (s & 2) ? -1.f : 1.f, (s & 4) ? -1.f : 1.f, (s & 8) ? -1.f : 1.f);
    wb *= float4((s & 16) ? -1.f : 1.f, (s & 32) ? -1.f : 1.f, (s & 64) ? -1.f : 1.f, (s & 128) ? -1.f : 1.f);
  } else if (TYPE == GGML_IQ2_XS) {
    device const uchar *b = we + ulong(row) * rowBytes + 74 * kb;
    const uchar sc = b[66 + ib];
    db = rdh(b) * (0.5f + float((l < 2) ? (sc & 0xF) : (sc >> 4))) * 0.25f;
    const uint q = rd16(b + 2 + 2 * lane);
    const ulong g = g2x[q & 511u];
    const uint s = signs7(q >> 9);
    wa = float4(float(uchar(g)), float(uchar(g >> 8)), float(uchar(g >> 16)), float(uchar(g >> 24))) *
         float4((s & 1) ? -1.f : 1.f, (s & 2) ? -1.f : 1.f, (s & 4) ? -1.f : 1.f, (s & 8) ? -1.f : 1.f);
    wb = float4(float(uchar(g >> 32)), float(uchar(g >> 40)), float(uchar(g >> 48)), float(uchar(g >> 56))) *
         float4((s & 16) ? -1.f : 1.f, (s & 32) ? -1.f : 1.f, (s & 64) ? -1.f : 1.f, (s & 128) ? -1.f : 1.f);
  } else { // GGML_IQ2_S
    device const uchar *b = we + ulong(row) * rowBytes + 82 * kb;
    const uchar sc = b[74 + ib];
    db = rdh(b) * (0.5f + float((l < 2) ? (sc & 0xF) : (sc >> 4))) * 0.25f;
    const uint qh = b[66 + ib];
    const ulong g = g2s[b[2 + lane] | ((qh << (8 - 2 * l)) & 0x300u)];
    const uint s = b[34 + lane];
    wa = float4(float(uchar(g)), float(uchar(g >> 8)), float(uchar(g >> 16)), float(uchar(g >> 24))) *
         float4((s & 1) ? -1.f : 1.f, (s & 2) ? -1.f : 1.f, (s & 4) ? -1.f : 1.f, (s & 8) ? -1.f : 1.f);
    wb = float4(float(uchar(g >> 32)), float(uchar(g >> 40)), float(uchar(g >> 48)), float(uchar(g >> 56))) *
         float4((s & 16) ? -1.f : 1.f, (s & 32) ? -1.f : 1.f, (s & 64) ? -1.f : 1.f, (s & 128) ? -1.f : 1.f);
  }
}

template <uint TYPE>
kernel void experts_hybrid(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                           device float *Y [[buffer(2)]], constant MatmulArgs &a [[buffer(3)]],
                           device const uint *groups [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint tid [[thread_index_in_threadgroup]]) {
#pragma clang fp reassociate(off)
  const uint nItems = groups[kGroupNItems];
  if (tg.y >= nItems) return;
  threadgroup half4 g3s[TYPE == GGML_IQ3_S ? 512 : 1];
  threadgroup half4 g3x[TYPE == GGML_IQ3_XXS ? 256 : 1];
  threadgroup ulong g2x[TYPE == GGML_IQ2_XS ? 512 : 1];
  threadgroup ulong g2s[TYPE == GGML_IQ2_S ? 1024 : 1];
  exp_load_grid_tg<TYPE>(tid, g3s, g3x, g2x, g2s);

  const uint row0 = (tg.x * kExpSimds + simd) * kExpRows;
  if (row0 >= a.N) return;
  const uint item = groups[kGroupItems + tg.y];
  const uint expert = item & 0xFFu;
  const uint s0 = (item >> 8) & 0xFFu;
  const uint s1 = (item >> 16) & 0xFFu;
  device const uchar *we = W + ulong(expert) * a.expertBytes;
  device const float *x0p = X + ulong(a.xPerSlot ? s0 : s0 / a.slotsPerX) * a.xStride + 8 * lane;
  const uint blkPerRow = a.K / 256;

  if (s1 == 0xFFu) {
    float acc0[kExpRows];
    for (uint r = 0; r < kExpRows; ++r) acc0[r] = 0.f;
    for (uint kb = 0; kb < blkPerRow; ++kb) {
      const float4 x0a = *(device const float4 *)(x0p + kb * 256);
      const float4 x0b = *(device const float4 *)(x0p + kb * 256 + 4);
      for (uint r = 0; r < kExpRows; ++r) {
        const uint row = min(row0 + r, a.N - 1);
        float4 wa, wb; float db;
        exp_decode8_tg<TYPE>(we, row, a.rowBytes, kb, lane, g3s, g3x, g2x, g2s, wa, wb, db);
        acc0[r] = fma(db, exp_dot8(wa, wb, x0a, x0b), acc0[r]);
      }
    }
    for (uint r = 0; r < kExpRows; ++r) {
      if (row0 + r >= a.N) break;
      const float v0 = exp_simd_sum(acc0[r]);
      if (lane == 0) Y[ulong(s0) * a.yStride + row0 + r] = float(bfloat(v0));
    }
  } else {
    device const float *x1p = X + ulong(a.xPerSlot ? s1 : s1 / a.slotsPerX) * a.xStride + 8 * lane;
    for (uint r0 = 0; r0 < kExpRows; r0 += 4) {
      const uint base = row0 + r0;
      if (base >= a.N) break;
      float acc0[4] = {}, acc1[4] = {};
      for (uint kb = 0; kb < blkPerRow; ++kb) {
        const float4 x0a = *(device const float4 *)(x0p + kb * 256);
        const float4 x0b = *(device const float4 *)(x0p + kb * 256 + 4);
        const float4 x1a = *(device const float4 *)(x1p + kb * 256);
        const float4 x1b = *(device const float4 *)(x1p + kb * 256 + 4);
        for (uint r = 0; r < 4; ++r) {
          const uint row = min(base + r, a.N - 1);
          float4 wa, wb; float db;
          exp_decode8_tg<TYPE>(we, row, a.rowBytes, kb, lane, g3s, g3x, g2x, g2s, wa, wb, db);
          acc0[r] = fma(db, exp_dot8(wa, wb, x0a, x0b), acc0[r]);
          acc1[r] = fma(db, exp_dot8(wa, wb, x1a, x1b), acc1[r]);
        }
      }
      for (uint r = 0; r < 4; ++r) {
        if (base + r >= a.N) break;
        const float v0 = exp_simd_sum(acc0[r]);
        const float v1 = exp_simd_sum(acc1[r]);
        if (lane == 0) {
          Y[ulong(s0) * a.yStride + base + r] = float(bfloat(v0));
          Y[ulong(s1) * a.yStride + base + r] = float(bfloat(v1));
        }
      }
    }
  }
}

// Fast moe_group using threadgroup bitmasks and simd prefix sums (same bits
// for mma_grouped), AND emitting packed <=2-slot work items for experts_hybrid.
kernel void moe_group_fast(device const uint *ids [[buffer(0)]], device uint *groups [[buffer(1)]],
                           constant uint &rows [[buffer(2)]], uint e [[thread_position_in_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint mask[256][5]; // bit s of expert e set if ids[s] == e (up to 160 slots)
  threadgroup uint sFirst[8], sAct[8], sIt[8];
  const uint nWords = (rows <= 8) ? 3u : 5u; // rows*9 <= 72 fits in 3 uint32 words
  for (uint w = 0; w < nWords; ++w) atomic_store_explicit(&mask[e][w], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint totalSlots = rows * 9;
  if (e < totalSlots) {
    const uint id = ids[e];
    if (id < 256) atomic_fetch_or_explicit(&mask[id][e >> 5], 1u << (e & 31), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint mw[5] = {};
  uint n = 0;
  for (uint w = 0; w < nWords; ++w) {
    mw[w] = atomic_load_explicit(&mask[e][w], memory_order_relaxed);
    n += popcount(mw[w]);
  }
  const uint isAct = n != 0 ? 1u : 0u;
  const uint nIt = (n + 1u) >> 1; // ceil(n / 2) work items of <= 2 slots each

  uint pf = simd_prefix_exclusive_sum(n);
  uint pa = simd_prefix_exclusive_sum(isAct);
  uint pi = simd_prefix_exclusive_sum(nIt);
  if (lane == 31) {
    sFirst[simd] = pf + n;
    sAct[simd] = pa + isAct;
    sIt[simd] = pi + nIt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint bf = 0, ba = 0, bi = 0;
  for (uint i = 0; i < simd; ++i) bf += sFirst[i], ba += sAct[i], bi += sIt[i];
  const uint first = bf + pf;
  const uint rank = ba + pa;
  uint itAt = bi + pi;
  groups[e] = first;
  if (isAct) groups[kGroupActive + 1 + rank] = e;
  if (e == 255) {
    groups[256] = first + n;
    groups[kGroupActive] = rank + isAct;
    groups[kGroupNItems] = itAt + nIt;
  }
  if (n) {
    uint at = 257 + first;
    uint have = 0, prevSlot = 0;
    for (uint w = 0; w < nWords; ++w) {
      uint bits = mw[w];
      while (bits) {
        const uint b = ctz(bits);
        const uint sl = w * 32 + b;
        groups[at++] = sl;
        if (have) {
          groups[kGroupItems + itAt++] = e | (prevSlot << 8) | (sl << 16);
          have = 0;
        } else {
          prevSlot = sl;
          have = 1;
        }
        bits &= bits - 1;
      }
    }
    if (have) groups[kGroupItems + itAt++] = e | (prevSlot << 8) | (0xFFu << 16);
  }
}

// Fast moe_route: each simdgroup finds its top-8 in registers (0 barriers),
// then simdgroup 0 merges the 64 candidates in registers (0 barriers).
// Exact same bits (ties to lower id, identical softmax and tg_sum order).
kernel void moe_route_fast(device const float *logits [[buffer(0)]], device const float *y [[buffer(1)]],
                           device const float *sharedGate [[buffer(2)]], device uint *ids [[buffer(3)]],
                           device float *weights [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[8];
  threadgroup float candV[64];
  threadgroup uint candI[64];
  threadgroup float chosenV[8];
  threadgroup uint chosenI[8];

  const float my = logits[row * 256 + tid];
  bool taken = false;
  for (uint r = 0; r < 8; ++r) {
    const float cand = taken ? -INFINITY : my;
    const float m = simd_max(cand);
    const uint idx = simd_min(cand == m && !taken ? tid : 0xFFFFFFFFu);
    if (lane == 0) {
      candV[simd * 8 + r] = m;
      candI[simd * 8 + r] = idx;
    }
    if (tid == idx) taken = true;
  }
  float part = 0.f;
  for (uint i = 0; i < 8; ++i) part += y[row * 2048 + tid + 256 * i] * sharedGate[tid + 256 * i];
  const float pv = simd_sum(part);
  if (lane == 0) scratch[simd] = pv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0) {
    const float v0 = candV[lane], v1 = candV[lane + 32];
    const uint i0 = candI[lane], i1 = candI[lane + 32];
    bool t0 = false, t1 = false;
    for (uint r = 0; r < 8; ++r) {
      const float c0 = t0 ? -INFINITY : v0;
      const float c1 = t1 ? -INFINITY : v1;
      const float best = c0 >= c1 ? c0 : c1;
      const uint bestIdx = (c0 > c1 || (c0 == c1 && i0 < i1)) ? i0 : i1;
      const float m = simd_max(best);
      const uint idx = simd_min(best == m ? bestIdx : 0xFFFFFFFFu);
      if (lane == 0) {
        chosenV[r] = m;
        chosenI[r] = idx;
      }
      if (i0 == idx) t0 = true;
      if (i1 == idx) t1 = true;
    }
    if (lane == 0) {
      float gate = 0.f;
      for (uint k = 0; k < 8; ++k) gate += scratch[k];
      const float lmax = chosenV[0];
      float e[8], sum = 0.f;
      for (uint r = 0; r < 8; ++r) e[r] = fast::exp2((chosenV[r] - lmax) * kExpLog2e), sum += e[r];
      for (uint r = 0; r < 8; ++r) {
        ids[row * 9 + r] = chosenI[r];
        weights[row * 9 + r] = e[r] / sum;
      }
      ids[row * 9 + 8] = 256;
      weights[row * 9 + 8] = 1.f / (1.f + fast::exp2(-kExpLog2e * gate));
    }
  }
}

#define INSTANTIATE_HYBRID(T) \
  template [[host_name("experts_hybrid_" #T)]] kernel void experts_hybrid<T>( \
      device const uchar *, device const float *, device float *, constant MatmulArgs &, device const uint *, uint2, \
      uint, uint, uint);
#define INSTANTIATE_H(T) INSTANTIATE_HYBRID(T)

INSTANTIATE_H(GGML_IQ2_XS)
INSTANTIATE_H(GGML_IQ2_S)
INSTANTIATE_H(GGML_IQ3_XXS)
INSTANTIATE_H(GGML_IQ3_S)
