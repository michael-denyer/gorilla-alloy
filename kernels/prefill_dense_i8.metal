// Splash-style staged INT8 prefill dense kernels for Q8_0 (8), Q5_K (13), and IQ4_XS (23).
//
// Each threadgroup (128 threads = 4 SGs) double-buffers one 256-input superblock
// (8 groups of 32 inputs x 32 output columns = 9 KiB/stage) in threadgroup memory
// and shares it across 4 distinct 32-row tiles (128 rows total) — cutting weight
// decodes by 4x while multiplying with M5 Pro native int8xint8->int32 matmul2d(16,32,16).
//
// Q5_K defers its min term to one FP16 matmul2d(32,32,16) per 512 inputs (2 superblocks).
// IQ4_XS uses exact signed int8 codebook values (kIQ4NLValues) with zero min term.
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "common.h"
#include "prefill_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;
using namespace mpp::tensor_ops;

namespace pi8 {

constant constexpr uint kStageGroups = 8u;   // 256 inputs / 32
constant constexpr uint kStageTerms = 16u;   // 512 inputs / 32 (2 superblocks)
constant constexpr uint kFragRows = 16u;
constant constexpr uint kFragN = 32u;
constant constexpr uint kFragK = 16u;
constant constexpr uint kTileRows = 32u;
constant constexpr uint kStack = 4u;
constant constexpr int kRowFrags = 2;
constant constexpr int kElements = 16;

// Pair table for IQ4_XS: byte -> (int8(val[lo]) | (int8(val[hi]) << 8)).
struct IQ4Int8Pairs {
  ushort entries[256];
};
constexpr IQ4Int8Pairs make_iq4_pairs() {
  IQ4Int8Pairs p{};
  for (uint i = 0; i < 256u; ++i)
    p.entries[i] = ushort((int(kIQ4NLValues[i & 15u]) & 0xFF) | ((int(kIQ4NLValues[i >> 4]) & 0xFF) << 8));
  return p;
}
constant constexpr IQ4Int8Pairs kIQ4Pairs = make_iq4_pairs();

__attribute__((always_inline)) inline uint2 out_offset(uint e) {
  return uint2(((e >> 3) & 1u) * 16u + (e & 3u),
               ((e >> 2) & 1u) * 8u);
}

template <class T>
__attribute__((always_inline)) inline void int8_put(thread T &ct, int base, uint word) {
  const char4 b = as_type<char4>(word);
  *reinterpret_cast<thread char2 *>(&ct[base]) = b.xy;
  *reinterpret_cast<thread char2 *>(&ct[base + 2]) = b.zw;
}

struct Int8Block {
  float scale;
  float inverse;
};
__attribute__((always_inline)) inline Int8Block make_block(ushort largest) {
  const float m = float(as_type<bfloat>(largest));
  const bool coded = m > 0x1p-100f;
  return {coded ? precise::divide(m, 127.0f) : 0.0f,
          coded ? precise::divide(127.0f, m) : 0.0f};
}

__attribute__((always_inline)) inline float4 finite_or_nan(float4 v, bool4 ok) {
  return as_type<float4>(select(uint4(0x7fc00000u), as_type<uint4>(v), ok));
}

__attribute__((always_inline)) inline half4 q5k_mins(uint4 hdr, bool upper) {
  const uint mn = upper ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
                        : (hdr.z & 0x3F3F3F3Fu);
  return half4(as_type<uchar4>(mn)) * as_type<half>(ushort(hdr.x >> 16));
}

template <uint SCALES = 1u>
struct WeightStage {
  uint4 codes[kStageGroups * 64u];
  float4 scales[kStageGroups * SCALES * kFragN / 4u];
};

template <uint TYPE>
__attribute__((always_inline)) inline void stage_superblock(
    threadgroup uint2 *codes, threadgroup float *scales,
    device const uchar *p0, device const uchar *p1,
    device const uchar *meta, uint sg, ushort lane) {
  for (uint h = sg; h < kStageGroups; h += kStack) {
    if constexpr (TYPE == GGML_Q8_0) {
      device const uint2 *w = reinterpret_cast<device const uint2 *>(p0 + h * 64u * 32u);
#pragma unroll
      for (ushort x = 0u; x < 4u; ++x)
        codes[h * 128u + (lane & 7u) * 16u + x * 4u + (lane >> 3)] = w[x];
      scales[h * kFragN + lane] = float(*reinterpret_cast<device const half *>(meta + h * 64u * 2u));
    } else if constexpr (TYPE == GGML_IQ4_XS) {
      const uint4 w = *reinterpret_cast<device const uint4 *>(p0 + h * 64u * 16u);
      constant const ushort *pairs = kIQ4Pairs.entries;
#pragma unroll
      for (ushort x = 0; x < 4u; ++x) {
        const uchar4 b = as_type<uchar4>(w[x]);
        codes[h * 128u + (lane & 7u) * 16u + x * 4u + (lane >> 3)] =
            uint2(as_type<uint>(ushort2(pairs[b.x], pairs[b.y])),
                  as_type<uint>(ushort2(pairs[b.z], pairs[b.w])));
      }
      const uint2 mt = *reinterpret_cast<device const uint2 *>(meta);
      const float d = float(as_type<half>(ushort(mt.x & 0xFFFFu)));
      const uint sh = mt.x >> 16;
      const int ls = int((mt.y >> (4u * h)) & 0xFu) | int(((sh >> (2u * h)) & 3u) << 4);
      scales[h * kFragN + lane] = d * float(ls - 32);
    } else if constexpr (TYPE == GGML_Q6_K) {
      const uint4 w0 = *reinterpret_cast<device const uint4 *>(p0 + h * 64u * 16u);
      const ushort4 w1 = *reinterpret_cast<device const ushort4 *>(p1 + h * 64u * 8u);
      const float d = float(*reinterpret_cast<device const half *>(meta + 16u));
      const char2 sc = *reinterpret_cast<device const char2 *>(meta + 2u * h);
#pragma unroll
      for (ushort x = 0u; x < 4u; ++x) {
        const uint q = w0[x];
        const uint hb = uint(w1[x]);
        const uint sp = (hb & 0x3333u) | ((hb & 0xCCCCu) << 14);
        const uint4 q6 = (((uint4(q) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) << 2) |
                         ((uint4(sp) >> uint4(0u, 4u, 8u, 12u)) & 0x00030003u);
        const uint4 s6 = ((q6 & 0x003F003Fu) + 0x00600060u) ^ 0x00800080u;
        const uint4 bytes = (s6 | (s6 >> 8)) & 0xFFFFu;
        codes[h * 128u + (lane & 7u) * 16u + x * 4u + (lane >> 3)] = bytes.xz | (bytes.yw << 16);
      }
      scales[(h * 2u) * kFragN + lane] = d * float(sc.x);
      scales[(h * 2u + 1u) * kFragN + lane] = d * float(sc.y);
    } else { // GGML_Q5_K
      const uint4 w0 = *reinterpret_cast<device const uint4 *>(p0 + h * 64u * 16u);
      const uint b1 = *reinterpret_cast<device const uint *>(p1 + h * 64u * 4u);
      const uint4 hdr = *reinterpret_cast<device const uint4 *>(meta);
#pragma unroll
      for (ushort x = 0; x < 4u; ++x) {
        const uint q = w0[x];
        const uint hb = (b1 >> (8u * x)) & 0xFFu;
        const uint sp = (hb & 0x55u) | ((hb & 0xAAu) << 15);
        const uint4 q5 = ((uint4(q) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) |
                         (((uint4(sp) >> uint4(0u, 2u, 4u, 6u)) & 0x00010001u) << 4);
        const uint4 bytes = (q5 | (q5 >> 8)) & 0xFFFFu;
        codes[h * 128u + (lane & 7u) * 16u + x * 4u + (lane >> 3)] = bytes.xz | (bytes.yw << 16);
      }
      uint sc;
      if (h < 4u) {
        sc = (hdr.y >> (8u * h)) & 63u;
      } else {
        const uint sh = 8u * (h - 4u);
        sc = ((hdr.w >> sh) & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
      }
      const float d = float(as_type<half>(ushort(hdr.x & 0xFFFFu)));
      scales[h * kFragN + lane] = d * float(sc);
    }
  }
}

__attribute__((always_inline)) inline void stage_mins(
    device const uint4 *headers, device const bfloat4 *terms,
    uint superblocks, uint x, uint unit, thread float (&sums)[kRowFrags][kElements]) {
  constexpr auto desc = matmul2d_descriptor(kTileRows, kFragN, kStageTerms, false, true, false);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto b = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto prod = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  bfloat4 term[4] = {};
  half4 mins[4] = {};
  const uint sb = 2u * unit + (x >> 1);
  if (sb < superblocks) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      term[i] = terms[(kStageTerms * unit + 4u * x + uint(i)) * 8u];
      mins[i] = q5k_mins(headers[sb * 64u + uint(8 * i)], (x & 1u) != 0u);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[4 * j + i] = term[i][j];
      b[4 * i + j] = mins[i][j];
    }
  }
  op.run(a, b, prod);
#pragma unroll
  for (int f = 0; f < kRowFrags; ++f) {
#pragma unroll
    for (int e = 0; e < kElements; ++e)
      sums[f][e] -= prod[kElements * f + e];
  }
}

template <uint TYPE, bool SILU_MUL = false>
inline void run_staged_i8(device const uint4 *codes, device const float4 *scales,
                          device const bfloat4 *terms,
                          device const uchar *p0, device const uchar *p1, device const uchar *meta,
                          device bfloat *Y, constant PrefillI8DenseArgs &a,
                          uint2 tg, uint sg, ushort lane,
                          threadgroup WeightStage<(TYPE == GGML_Q6_K) ? 2u : 1u> *stages,
                          device const bfloat *gateIn = nullptr) {
  constexpr uint kScales = (TYPE == GGML_Q6_K) ? 2u : 1u;
  constexpr uint kP0 = (TYPE == GGML_Q8_0) ? 32u : 16u;
  constexpr uint kP1 = (TYPE == GGML_Q5_K) ? 4u : ((TYPE == GGML_Q6_K) ? 8u : 0u);
  constexpr uint kMB = (TYPE == GGML_Q6_K) ? 20u : ((TYPE == GGML_Q5_K) ? 16u : ((TYPE == GGML_IQ4_XS) ? 8u : 2u));
  constexpr uint kMetaGroups = (TYPE == GGML_Q8_0) ? 1u : 8u;
  constexpr auto desc = matmul2d_descriptor(kFragRows, kFragN, kFragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto descSet = matmul2d_descriptor(kFragRows, kFragN, kFragK, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<descSet, execution_simdgroup> opSet;
  auto ctA = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ctB = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ctA), decltype(ctB), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ctA), decltype(ctB), int32_t>();

  float sums[kRowFrags][kElements];
#pragma unroll
  for (int f = 0; f < kRowFrags; ++f)
#pragma unroll
    for (int e = 0; e < kElements; ++e) sums[f][e] = 0.0f;

  const ushort2 coord = lane_quad(lane);
  const uint x = coord.x >> 2;
  const uint y = coord.y;
  const uint col0 = tg.x * kFragN;
  const uint tile = tg.y * kStack + sg;
  const uint row0 = tile * kTileRows;
  const uint steps = a.K >> 8;
  const uint groups = steps * kStageGroups;
  const bool live = row0 < a.rows;

  const uint ptile = col0 >> 6;
  const uint prBase = col0 & 63u;
  device const uchar *w0 = p0 + (ulong(ptile) * groups * 64u + prBase + lane) * kP0;
  device const uchar *w1 = p1 + (ulong(ptile) * groups * 64u + prBase + lane) * kP1;
  const uint metaUnits = groups / kMetaGroups;
  device const uchar *wm = meta + (ulong(ptile) * metaUnits * 64u + prBase + lane) * kMB;

  device const uint4 *headers = reinterpret_cast<device const uint4 *>(meta) +
                                ulong(ptile) * steps * 64u + prBase + y;
  codes += ((ulong(tile) * groups) * 8u + y) * 8u + x * 2u;
  scales += (ulong(tile) * groups) * 8u + y;
  terms += (ulong(tile) * groups) * 8u + y;

  const auto lookUp = [&](uint step) __attribute__((always_inline)) {
    stage_superblock<TYPE>(reinterpret_cast<threadgroup uint2 *>(stages[step & 1u].codes),
                           reinterpret_cast<threadgroup float *>(stages[step & 1u].scales),
                           w0 + ulong(step) * (kStageGroups * 64u * kP0),
                           w1 + ulong(step) * (kStageGroups * 64u * kP1),
                           wm + ulong(step) * ((kStageGroups / kMetaGroups) * 64u * kMB),
                           sg, lane);
  };
  const auto put = [&](uint4 b0, uint4 b1, uint2 av, int t) __attribute__((always_inline)) {
    int8_put(ctB, 0, b0[t]);
    int8_put(ctB, 4, b0[2 + t]);
    int8_put(ctB, 8, b1[t]);
    int8_put(ctB, 12, b1[2 + t]);
    int8_put(ctA, 0, av.x);
    int8_put(ctA, 4, av.y);
  };
  const auto multiply = [&](uint4 b0, uint4 b1, uint4 av, int t, bool first) __attribute__((always_inline)) {
    put(b0, b1, av.xy, t);
    if (first) opSet.run(ctA, ctB, acc0); else op.run(ctA, ctB, acc0);
    put(b0, b1, av.zw, t);
    if (first) opSet.run(ctA, ctB, acc1); else op.run(ctA, ctB, acc1);
  };

  lookUp(0u);
  for (uint step = 0u; step < steps; ++step) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1u < steps) lookUp(step + 1u);
    if (!live) continue;
    threadgroup const WeightStage<kScales> &stage = stages[step & 1u];
    threadgroup const uint4 *weights = stage.codes + (y * 4u + x) * 2u;
    threadgroup const float4 *runs = stage.scales + x;
    struct ActRows { uint4 t0, t1; float4 sa; };
    ActRows nxt = {codes[step * kStageGroups * 64u], codes[step * kStageGroups * 64u + 1u],
                   scales[step * kStageGroups * 8u]};
    if constexpr (kScales == 2u) {
#pragma clang loop unroll(disable)
      for (int h = 0; h < int(kStageGroups); ++h) {
        const uint at = step * kStageGroups + uint(h);
        const ActRows own = nxt;
        const uint4 b0 = weights[h * 64];
        const uint4 b1 = weights[h * 64 + 1];
        const uint atN = min(at + 1u, groups - 1u);
        nxt = {codes[atN * 64u], codes[atN * 64u + 1u], scales[atN * 8u]};
        const float4 s0 = runs[h * 16];
        const float4 s1 = runs[h * 16 + 4];
        const float4 t0 = runs[h * 16 + 8];
        const float4 t1 = runs[h * 16 + 12];
        multiply(b0, b1, own.t0, 0, true);
#pragma unroll
        for (int e = 0; e < kElements; ++e) {
          const float sw = (e >= 8 ? s1 : s0)[e & 3];
          sums[0][e] = fma(own.sa[(e >> 2) & 1] * sw, float(acc0[e]), sums[0][e]);
          sums[1][e] = fma(own.sa[2 + ((e >> 2) & 1)] * sw, float(acc1[e]), sums[1][e]);
        }
        multiply(b0, b1, own.t1, 1, true);
#pragma unroll
        for (int e = 0; e < kElements; ++e) {
          const float sw = (e >= 8 ? t1 : t0)[e & 3];
          sums[0][e] = fma(own.sa[(e >> 2) & 1] * sw, float(acc0[e]), sums[0][e]);
          sums[1][e] = fma(own.sa[2 + ((e >> 2) & 1)] * sw, float(acc1[e]), sums[1][e]);
        }
      }
    } else {
#pragma clang loop unroll(disable)
      for (int pair = 0; pair < int(kStageGroups); pair += 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int h = pair + i;
          const uint at = step * kStageGroups + uint(h);
          const ActRows own = nxt;
          const uint4 b0 = weights[h * 64];
          const uint4 b1 = weights[h * 64 + 1];
          const uint atN = min(at + 1u, groups - 1u);
          nxt = {codes[atN * 64u], codes[atN * 64u + 1u], scales[atN * 8u]};
          const float4 s0 = runs[h * 8];
          const float4 s1 = runs[h * 8 + 4];
          multiply(b0, b1, own.t0, 0, true);
          multiply(b0, b1, own.t1, 1, false);
#pragma unroll
          for (int e = 0; e < kElements; ++e) {
            const float sw = (e >= 8 ? s1 : s0)[e & 3];
            sums[0][e] = fma(own.sa[(e >> 2) & 1] * sw, float(acc0[e]), sums[0][e]);
            sums[1][e] = fma(own.sa[2 + ((e >> 2) & 1)] * sw, float(acc1[e]), sums[1][e]);
          }
        }
      }
    }
    if constexpr (TYPE == GGML_Q5_K) {
      if ((step & 1u) == 1u || step + 1u == steps)
        stage_mins(headers, terms, steps, x, step >> 1, sums);
    }
  }
  if (!live) return;
#pragma unroll
  for (int f = 0; f < kRowFrags; ++f) {
#pragma unroll
    for (uint e = 0; e < uint(kElements); ++e) {
      const uint2 off = out_offset(e);
      const uint m = row0 + y + uint(f) * kFragRows + off.y;
      if (m >= a.rows) continue;
      const ulong o = ulong(m) * a.yStride + col0 + coord.x + off.x;
      if constexpr (SILU_MUL) {
        const float gv = float(gateIn[o]);
        Y[o] = bfloat(silu(gv) * sums[f][e]);
      } else {
        Y[o] = bfloat(sums[f][e]);
      }
    }
  }
}

} // namespace pi8

// Tiled activation quantizer (32-input groups, exact matmul2d lane-quad layout, bfloat4 terms).
// Grid: (ceil(K/32, 32), ceil(rows, 32)), Group: (256 = 8 SGs).
kernel void prefill_i8_quantize_tiles(device const bfloat4 *input [[buffer(0)]],
                                      device uint4 *codes [[buffer(1)]],
                                      device float4 *scales [[buffer(2)]],
                                      device bfloat4 *terms [[buffer(3)]],
                                      constant PrefillI8QuantArgs &a [[buffer(4)]],
                                      uint2 tid [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort y [[simdgroup_index_in_threadgroup]]) {
  const uint groups = a.K >> 5;
  const uint xGroups = a.xStride >> 5;
  const uint group = tid.x * 32u + lane;
  const uint row0 = tid.y * pi8::kTileRows + y;
  const bool live = group < groups;
  if (row0 >= a.rows) {
    if (live) {
      const ulong sAt = (ulong(tid.y) * groups + group) * 8u + y;
      const ulong cBase = sAt * 8u;
#pragma unroll
      for (uint w = 0u; w < 8u; ++w) codes[cBase + (w & 3u) * 2u + (w >> 2)] = uint4(0u);
      scales[sAt] = float4(0.f);
      terms[sAt] = bfloat4(0.0bf);
    }
    return;
  }
  const bool4 rowsOk = row0 + uint4(0u, 8u, 16u, 24u) < a.rows;

  bfloat4 xv[4][8];
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
#pragma unroll
    for (uint w = 0u; w < 8u; ++w)
      xv[r][w] = (live && rowsOk[r]) ? input[(ulong(row0 + 8u * r) * xGroups + group) * 8u + w]
                                     : bfloat4(0.0bf);
  }

  uint4 words[8] = {};
  float4 sc, sum;
  bool4 finite;
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    ushort4 bits = 0;
#pragma unroll
    for (uint w = 0u; w < 8u; ++w) bits = max(bits, as_type<ushort4>(xv[r][w]) & ushort(0x7fffu));
    const ushort largest = max(max(bits.x, bits.y), max(bits.z, bits.w));
    const pi8::Int8Block blk = pi8::make_block(largest);
    int4 total = 0;
#pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
      const int4 q = int4(clamp(rint(float4(xv[r][w]) * blk.inverse), -127.0f, 127.0f));
      words[w] = select(words[w], uint4(as_type<uint>(char4(q))), uint4(0u, 1u, 2u, 3u) == r);
      total += q;
    }
    const int csum = total.x + total.y + total.z + total.w;
    sc[r] = blk.scale;
    sum[r] = blk.scale * float(csum);
    finite[r] = (largest < 0x7f80u);
  }
  if (!live) return;

  const ulong cBase = ((ulong(tid.y) * groups + group) * 8u + y) * 8u;
#pragma unroll
  for (uint w = 0u; w < 8u; ++w)
    codes[cBase + (w & 3u) * 2u + (w >> 2)] = words[w];
  const ulong sAt = (ulong(tid.y) * groups + group) * 8u + y;
  scales[sAt] = pi8::finite_or_nan(sc, finite);
  terms[sAt] = bfloat4(pi8::finite_or_nan(sum, finite));
}

kernel void prefill_dense_i8_13(device const uint4 *codes [[buffer(0)]],
                                device const float4 *scales [[buffer(1)]],
                                device const bfloat4 *terms [[buffer(2)]],
                                device const uchar *p0 [[buffer(3)]],
                                device const uchar *p1 [[buffer(4)]],
                                device const uchar *meta [[buffer(5)]],
                                device bfloat *Y [[buffer(6)]],
                                constant PrefillI8DenseArgs &a [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup pi8::WeightStage<1u> stages[2];
  pi8::run_staged_i8<GGML_Q5_K>(codes, scales, terms, p0, p1, meta, Y, a, tg, sg, ushort(lane), stages);
}

kernel void prefill_dense_i8_14(device const uint4 *codes [[buffer(0)]],
                                device const float4 *scales [[buffer(1)]],
                                device const bfloat4 *terms [[buffer(2)]],
                                device const uchar *p0 [[buffer(3)]],
                                device const uchar *p1 [[buffer(4)]],
                                device const uchar *meta [[buffer(5)]],
                                device bfloat *Y [[buffer(6)]],
                                constant PrefillI8DenseArgs &a [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup pi8::WeightStage<2u> stages[2];
  pi8::run_staged_i8<GGML_Q6_K>(codes, scales, terms, p0, p1, meta, Y, a, tg, sg, ushort(lane), stages);
}

kernel void prefill_dense_i8_23(device const uint4 *codes [[buffer(0)]],
                                device const float4 *scales [[buffer(1)]],
                                device const bfloat4 *terms [[buffer(2)]],
                                device const uchar *p0 [[buffer(3)]],
                                device const uchar *p1 [[buffer(4)]],
                                device const uchar *meta [[buffer(5)]],
                                device bfloat *Y [[buffer(6)]],
                                constant PrefillI8DenseArgs &a [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup pi8::WeightStage<1u> stages[2];
  pi8::run_staged_i8<GGML_IQ4_XS>(codes, scales, terms, p0, p1, meta, Y, a, tg, sg, ushort(lane), stages);
}

kernel void prefill_dense_i8_8(device const uint4 *codes [[buffer(0)]],
                               device const float4 *scales [[buffer(1)]],
                               device const bfloat4 *terms [[buffer(2)]],
                               device const uchar *p0 [[buffer(3)]],
                               device const uchar *p1 [[buffer(4)]],
                               device const uchar *meta [[buffer(5)]],
                               device bfloat *Y [[buffer(6)]],
                               constant PrefillI8DenseArgs &a [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup pi8::WeightStage<1u> stages[2];
  pi8::run_staged_i8<GGML_Q8_0>(codes, scales, terms, p0, p1, meta, Y, a, tg, sg, ushort(lane), stages);
}

kernel void prefill_dense_i8_13_smul(device const uint4 *codes [[buffer(0)]],
                                     device const float4 *scales [[buffer(1)]],
                                     device const bfloat4 *terms [[buffer(2)]],
                                     device const uchar *p0 [[buffer(3)]],
                                     device const uchar *p1 [[buffer(4)]],
                                     device const uchar *meta [[buffer(5)]],
                                     device const bfloat *gateIn [[buffer(6)]],
                                     device bfloat *Y [[buffer(7)]],
                                     constant PrefillI8DenseArgs &a [[buffer(8)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup pi8::WeightStage<1u> stages[2];
  pi8::run_staged_i8<GGML_Q5_K, true>(codes, scales, terms, p0, p1, meta, Y, a, tg, sg, ushort(lane), stages, gateIn);
}

kernel void prefill_dense_i8_23_smul(device const uint4 *codes [[buffer(0)]],
                                     device const float4 *scales [[buffer(1)]],
                                     device const bfloat4 *terms [[buffer(2)]],
                                     device const uchar *p0 [[buffer(3)]],
                                     device const uchar *p1 [[buffer(4)]],
                                     device const uchar *meta [[buffer(5)]],
                                     device const bfloat *gateIn [[buffer(6)]],
                                     device bfloat *Y [[buffer(7)]],
                                     constant PrefillI8DenseArgs &a [[buffer(8)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup pi8::WeightStage<1u> stages[2];
  pi8::run_staged_i8<GGML_IQ4_XS, true>(codes, scales, terms, p0, p1, meta, Y, a, tg, sg, ushort(lane), stages, gateIn);
}
