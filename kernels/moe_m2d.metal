// Metal 4 matmul2d(16, 32, 16) single-dispatch chained routed + shared MoE over lossless
// tile-of-64 planes, plus bfloat4 moe_combine_bf16.
//
// Features:
//   - Lossless native IQ layouts (routed): IQ2_XS (74 B), IQ2_S (82 B), IQ3_XXS (98 B), IQ3_S (110 B) per 256 weights.
//   - Lossless tile-of-64 dense layouts (shared): Q5_K (176 B), Q6_K (212 B), IQ4_XS (136 B) per 256 weights.
//   - Shared expert runs as Tile 0 (heaviest tile first -> never a tail straggler) inside the exact same single
//     indirect dispatch per layer as all active routed experts (40 dispatches total, -80 dispatches vs main!).
//   - Routed IQ uses 1-lane-per-8-element entry decoding + uint4 bfloat X loads; shared uses chunk-order + uint2 X loads;
//     both hoist super-block metadata out of the 8-group inner loop and skip rows 8..15 loads when nRows <= 8.
//   - Uniform matmul2d(16, 32, 16) across 1..16 slots guarantees exact batch invariance (layer_check bits:* & spec==greedy).
//   - bfloat expOutBf16 halves down-output write + combine read bandwidth (bit-identical to float bf16r expOut).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "../src/kernel_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr uint kM2dTileRows = 64u;
constant constexpr uint kM2dGuCols = 16u;       // 512 / 32
constant constexpr uint kM2dDownCols = 32u;     // 2048 / 64
constant constexpr uint kM2dChainedGridOff = 0u;
constant constexpr uint kM2dNTilesIdx = 4u;
constant constexpr uint kM2dTilesOff = 16u;     // 16..402 (up to 129 * 3)
constant constexpr uint kM2dSlotsOff = 416u;    // 416..559 (up to 16 * 9)
constant constexpr uint kM2dCountersOff = 576u; // 576..4832 (up to 129 * 33)
constant constexpr uint kM2dSharedExpert = 256u;
constant constexpr uint kM2dReady = 1u;
constant constexpr uint kM2dGivenUp = 2u;
constant constexpr uint kM2dPolls = 4096u;
constant constexpr float kM2dLog2e = 1.44269504089f;

inline float m2d_bf16r(float x) { return float(bfloat(x)); }
inline float m2d_silu(float x) { return x / (1.f + fast::exp2(-kM2dLog2e * x)); }

// Apple10 matmul2d(16, 32, 16) lane coordinate (x in {0,4,8,12}, y in {0..7}).
inline ushort2 m2d_lane_quad(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                 ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

inline uint m2d_signs7(uint idx) { return idx | ((popcount(idx) & 1u) << 7); }

inline void m2d_signed_entry(uint2 grid, uint signs, float s, thread half4 &lo, thread half4 &hi) {
  lo = half4(float4(as_type<uchar4>(grid.x)) * s);
  hi = half4(float4(as_type<uchar4>(grid.y)) * s);
  lo = select(lo, -lo, bool4(signs & 1u, signs & 2u, signs & 4u, signs & 8u));
  hi = select(hi, -hi, bool4(signs & 16u, signs & 32u, signs & 64u, signs & 128u));
}

inline uint m2d_spread1(uint b) { return (b & 0x55u) | ((b & 0xAAu) << 15); }
inline uint m2d_spread2(uint u) { return (u & 0x3333u) | ((u & 0xCCCCu) << 14); }
inline uint4 m2d_nibble_pairs(uint w) { return (uint4(w) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu; }

// ---- Routed IQ entry-order format traits ----
template <uint TYPE> struct MoeFmtTraits;

template <> struct MoeFmtTraits<GGML_IQ2_XS> {
  static constexpr constant uint P0 = 8u, P1 = 1u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta)};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = uint(*(device const ushort *)(p0 + 2u * l));
    const uint sc = (uint(*p1) >> (4u * (l >> 1))) & 0xFu;
    m2d_signed_entry(as_type<uint2>(kIQ2XSGrid[e & 511u]), m2d_signs7(e >> 9),
                     m.d * float(1u + 2u * sc) * 0.125f, lo, hi);
  }
};

template <> struct MoeFmtTraits<GGML_IQ2_S> {
  static constexpr constant uint P0 = 8u, P1 = 2u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta)};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint qs_sg = uint(*(device const ushort *)(p0 + 2u * l));
    const uint q = uint(*(device const ushort *)p1);
    const uint sc = (q >> (8u + 4u * (l >> 1))) & 0xFu;
    const uint idx = (qs_sg & 0xFFu) | (((q >> (2u * l)) & 3u) << 8);
    m2d_signed_entry(as_type<uint2>(kIQ2SGrid[idx]), qs_sg >> 8,
                     m.d * float(1u + 2u * sc) * 0.125f, lo, hi);
  }
};

template <> struct MoeFmtTraits<GGML_IQ3_XXS> {
  static constexpr constant uint P0 = 8u, P1 = 4u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta)};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint aux = *(device const uint *)p1;
    const uint sg = m2d_signs7((aux >> (7u * l)) & 127u);
    const float s = m.d * float(1u + 2u * (aux >> 28)) * 0.25f;
    m2d_signed_entry(uint2(kIQ3XXSGrid[q & 0xFFu], kIQ3XXSGrid[q >> 8]), sg, s, lo, hi);
  }
};

template <> struct MoeFmtTraits<GGML_IQ3_S> {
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
    m2d_signed_entry(uint2(kIQ3SGrid[i0], kIQ3SGrid[i1]), uint(p0[8u + l]),
                     m.d * float(1u + 2u * sc), lo, hi);
  }
};

// ---- Shared expert chunk-order format traits (Q5_K, Q6_K, IQ4_XS) ----
template <uint TYPE> struct SharedFmtTraits;

template <> struct SharedFmtTraits<GGML_Q5_K> {
  static constexpr constant uint P0 = 16u, P1 = 4u, MB = 16u;
  struct SuperMeta { uint4 hdr; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {*(device const uint4 *)meta};
  }
  static inline void decodeChunk(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint jg, ushort c, thread half4 &lo, thread half4 &hi) {
    uint sc, mn;
    if (jg < 4u) {
      const uint sh = 8u * jg;
      sc = (m.hdr.y >> sh) & 63u;
      mn = (m.hdr.z >> sh) & 63u;
    } else {
      const uint sh = 8u * (jg - 4u), w = m.hdr.w >> sh;
      sc = (w & 0xFu) | (((m.hdr.y >> sh) >> 6) & 3u) << 4;
      mn = ((w >> 4) & 0xFu) | (((m.hdr.z >> sh) >> 6) & 3u) << 4;
    }
    const float d = float(as_type<half>(ushort(m.hdr.x & 0xFFFFu)));
    const float dm = float(as_type<half>(ushort(m.hdr.x >> 16)));
    const float s = d * float(sc) * 0x1p24f;
    const float off = -dm * float(mn);
    const uint q0 = *(device const uint *)(p0 + 4u * c);
    const uint q1 = m2d_spread1(uint(p1[c]));
    const uint4 codes = m2d_nibble_pairs(q0) | (((uint4(q1) >> uint4(0u, 2u, 4u, 6u)) & 0x00010001u) << 4);
    lo = half4(fma(float4(as_type<half4>(codes.xy)), float4(s), float4(off)));
    hi = half4(fma(float4(as_type<half4>(codes.zw)), float4(s), float4(off)));
  }
};

template <> struct SharedFmtTraits<GGML_Q6_K> {
  static constexpr constant uint P0 = 16u, P1 = 8u, MB = 20u;
  struct SuperMeta { uint4 sc; float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    const uint4 sc = uint4(*(device const packed_uint4 *)meta);
    const float d = float(*(device const half *)(meta + 16u));
    return {sc, d};
  }
  static inline void decodeChunk(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint jg, ushort c, thread half4 &lo, thread half4 &hi) {
    const uint w = (jg < 2u) ? m.sc.x : (jg < 4u) ? m.sc.y : (jg < 6u) ? m.sc.z : m.sc.w;
    const uint pair = w >> (16u * (jg & 1u));
    const float s0 = m.d * float(as_type<char>(uchar(pair & 0xFFu)));
    const float s1 = m.d * float(as_type<char>(uchar((pair >> 8) & 0xFFu)));
    const uint q0 = *(device const uint *)(p0 + 4u * c);
    const uint q1 = m2d_spread2(uint(*(device const ushort *)(p1 + 2u * c)));
    const uint4 codes = m2d_nibble_pairs(q0) | (((uint4(q1) >> uint4(0u, 4u, 8u, 12u)) & 0x00030003u) << 4);
    lo = half4(fma(float4(as_type<half4>(codes.xy)), float4(s0 * 0x1p24f), float4(-32.0f * s0)));
    hi = half4(fma(float4(as_type<half4>(codes.zw)), float4(s1 * 0x1p24f), float4(-32.0f * s1)));
  }
};

template <> struct SharedFmtTraits<GGML_IQ4_XS> {
  static constexpr constant uint P0 = 16u, P1 = 0u, MB = 8u;
  struct SuperMeta { float d; uint sh; uint sl; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    const uint2 u = *(device const uint2 *)meta;
    return {float(as_type<half>(ushort(u.x & 0xFFFFu))), u.x >> 16, u.y};
  }
  static inline void decodeChunk(device const uchar *p0, device const uchar * /*p1*/, SuperMeta m,
                                 uint jg, ushort c, thread half4 &lo, thread half4 &hi) {
    const int ls = int((m.sl >> (4u * jg)) & 0xFu) | int(((m.sh >> (2u * jg)) & 3u) << 4);
    const float s = m.d * float(ls - 32);
    const uchar4 b = as_type<uchar4>(*(device const uint *)(p0 + 4u * c));
    lo = half4(float4(float(kIQ4NLValues[b.x & 15u]), float(kIQ4NLValues[b.x >> 4]),
                      float(kIQ4NLValues[b.y & 15u]), float(kIQ4NLValues[b.y >> 4])) * s);
    hi = half4(float4(float(kIQ4NLValues[b.z & 15u]), float(kIQ4NLValues[b.z >> 4]),
                      float(kIQ4NLValues[b.w & 15u]), float(kIQ4NLValues[b.w >> 4])) * s);
  }
};

// Core routed matmul2d(16, 32, 16) walk (entry-order uint4 bfloat X loads, hoisted meta).
template <uint TYPE, bool GT8, class XPtr>
inline void moe_m2d_walk(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                         XPtr x0, XPtr x1,
                         uint expert, uint col0, uint N, uint K, ushort lane,
                         thread float (&out)[16]) {
  using F = MoeFmtTraits<TYPE>;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc[e] = 0.0f;

  const ushort2 coord = m2d_lane_quad(lane);
  const ushort l = coord.x >> 2;
  const uint G = K >> 5, U = K >> 8;
  const uint tilesPerExp = N >> 6;
  const ulong tileIdx = ulong(expert) * tilesPerExp + (col0 >> 6);
  const uint rowInTile = (col0 & 63u) + coord.y;

  device const uchar *c0 = p0 + (tileIdx * G * kM2dTileRows + rowInTile) * F::P0;
  device const uchar *c1 = p1 + (tileIdx * G * kM2dTileRows + rowInTile) * F::P1;
  device const uchar *cm = meta + (tileIdx * U * kM2dTileRows + rowInTile) * F::MB;

  for (uint u = 0; u < U; ++u) {
    device const uchar *um = cm + ulong(u) * kM2dTileRows * F::MB;
    typename F::SuperMeta sm[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) sm[j] = F::loadMeta(um + 8u * j * F::MB);

    for (uint jg = 0; jg < 8u; ++jg) {
      const uint g = u * 8u + jg;
      device const uchar *g0 = c0 + ulong(g) * kM2dTileRows * F::P0;
      device const uchar *g1 = c1 + ulong(g) * kM2dTileRows * F::P1;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        half4 lo, hi;
        F::decodeEntry(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, sm[j], jg, l, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          first[4u * j + i] = lo[i];
          second[4u * j + i] = hi[i];
        }
      }
      const uint4 v0 = x0[g * 4u];
      const uint4 v1 = GT8 ? x1[g * 4u] : v0;
      {
        const bfloat4 a0 = as_type<bfloat4>(v0.xy), a1 = as_type<bfloat4>(v1.xy);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = a0[i];
          left[4u + i] = a1[i];
        }
        op.run(left, first, acc);
      }
      {
        const bfloat4 b0 = as_type<bfloat4>(v0.zw), b1 = as_type<bfloat4>(v1.zw);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = b0[i];
          left[4u + i] = b1[i];
        }
        op.run(left, second, acc);
      }
    }
  }
#pragma unroll
  for (ushort e = 0; e < 16; ++e) out[e] = acc[e];
}

// Core shared-expert matmul2d(16, 32, 16) walk (chunk-order uint2 bfloat X loads, hoisted meta).
template <uint TYPE, bool GT8, class XPtr2>
inline void moe_m2d_walk_shared(device const uchar *p0, device const uchar *p1, device const uchar *meta,
                                XPtr2 x0, XPtr2 x1,
                                uint col0, uint K, ushort lane,
                                thread float (&out)[16]) {
  using F = SharedFmtTraits<TYPE>;
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < 16; ++e) acc[e] = 0.0f;

  const ushort2 coord = m2d_lane_quad(lane);
  const ushort c = coord.x >> 2;
  const uint G = K >> 5, U = K >> 8;
  const ulong tileIdx = ulong(col0 >> 6);
  const uint rowInTile = (col0 & 63u) + coord.y;

  device const uchar *c0 = p0 + (tileIdx * G * kM2dTileRows + rowInTile) * F::P0;
  device const uchar *c1 = p1 + (tileIdx * G * kM2dTileRows + rowInTile) * F::P1;
  device const uchar *cm = meta + (tileIdx * U * kM2dTileRows + rowInTile) * F::MB;

  for (uint u = 0; u < U; ++u) {
    device const uchar *um = cm + ulong(u) * kM2dTileRows * F::MB;
    typename F::SuperMeta sm[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) sm[j] = F::loadMeta(um + 8u * j * F::MB);

    for (uint jg = 0; jg < 8u; ++jg) {
      const uint g = u * 8u + jg;
      device const uchar *g0 = c0 + ulong(g) * kM2dTileRows * F::P0;
      device const uchar *g1 = c1 + ulong(g) * kM2dTileRows * F::P1;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        half4 lo, hi;
        F::decodeChunk(g0 + 8u * j * F::P0, g1 + 8u * j * F::P1, sm[j], jg, c, lo, hi);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          first[4u * j + i] = lo[i];
          second[4u * j + i] = hi[i];
        }
      }
      {
        const uint2 v0 = x0[g * 8u];
        const uint2 v1 = GT8 ? x1[g * 8u] : v0;
        const bfloat4 a0 = as_type<bfloat4>(v0), a1 = as_type<bfloat4>(v1);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = a0[i];
          left[4u + i] = a1[i];
        }
        op.run(left, first, acc);
      }
      {
        const uint2 v0 = x0[g * 8u + 4u];
        const uint2 v1 = GT8 ? x1[g * 8u + 4u] : v0;
        const bfloat4 b0 = as_type<bfloat4>(v0), b1 = as_type<bfloat4>(v1);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = b0[i];
          left[4u + i] = b1[i];
        }
        op.run(left, second, acc);
      }
    }
  }
#pragma unroll
  for (ushort e = 0; e < 16; ++e) out[e] = acc[e];
}

// One gate+up+SwiGLU column tile (32 cols) of tile `t` (t==0 shared expert 256, t>0 routed expert).
template <uint TYPE_G, uint TYPE_U, uint SH_G, uint SH_U>
inline void moe_m2d_gu_tile(device const uchar *gp0, device const uchar *gp1, device const uchar *gmeta,
                            device const uchar *up0, device const uchar *up1, device const uchar *umeta,
                            device const uchar *sgp0, device const uchar *sgp1, device const uchar *sgmeta,
                            device const uchar *sup0, device const uchar *sup1, device const uchar *sumeta,
                            device const bfloat *xBf16, device coherent(device) bfloat *actBf16,
                            device const uint *groups, uint t, uint gx, uint simd, uint lane,
                            threadgroup bfloat (*tgGate)[32]) {
  const uint tBase = kM2dTilesOff + t * 3u;
  const uint expert = groups[tBase + 0u];
  const uint nRows = groups[tBase + 1u];
  const uint firstSlot = groups[tBase + 2u];
  const uint col0 = gx * 32u;
  const ushort2 coord = m2d_lane_quad(ushort(lane));

  float sums[16];
  if (expert == kM2dSharedExpert) {
    const uint r0 = min(uint(coord.y), nRows - 1u);
    device const uint2 *x0 = (device const uint2 *)(xBf16 + ulong(r0) * 2048u + coord.x);
    if (nRows <= 8u) {
      if (simd == 0u) moe_m2d_walk_shared<SH_G, false>(sgp0, sgp1, sgmeta, x0, x0, col0, 2048u, ushort(lane), sums);
      else            moe_m2d_walk_shared<SH_U, false>(sup0, sup1, sumeta, x0, x0, col0, 2048u, ushort(lane), sums);
    } else {
      const uint r1 = min(uint(coord.y) + 8u, nRows - 1u);
      device const uint2 *x1 = (device const uint2 *)(xBf16 + ulong(r1) * 2048u + coord.x);
      if (simd == 0u) moe_m2d_walk_shared<SH_G, true>(sgp0, sgp1, sgmeta, x0, x1, col0, 2048u, ushort(lane), sums);
      else            moe_m2d_walk_shared<SH_U, true>(sup0, sup1, sumeta, x0, x1, col0, 2048u, ushort(lane), sums);
    }
  } else {
    const uint r0 = min(uint(coord.y), nRows - 1u);
    const uint row0 = groups[kM2dSlotsOff + firstSlot + r0] / 9u;
    device const uint4 *x0 = (device const uint4 *)(xBf16 + ulong(row0) * 2048u + 2u * coord.x);
    if (nRows <= 8u) {
      if (simd == 0u) moe_m2d_walk<TYPE_G, false>(gp0, gp1, gmeta, x0, x0, expert, col0, 512u, 2048u, ushort(lane), sums);
      else            moe_m2d_walk<TYPE_U, false>(up0, up1, umeta, x0, x0, expert, col0, 512u, 2048u, ushort(lane), sums);
    } else {
      const uint r1 = min(uint(coord.y) + 8u, nRows - 1u);
      const uint row1 = groups[kM2dSlotsOff + firstSlot + r1] / 9u;
      device const uint4 *x1 = (device const uint4 *)(xBf16 + ulong(row1) * 2048u + 2u * coord.x);
      if (simd == 0u) moe_m2d_walk<TYPE_G, true>(gp0, gp1, gmeta, x0, x1, expert, col0, 512u, 2048u, ushort(lane), sums);
      else            moe_m2d_walk<TYPE_U, true>(up0, up1, umeta, x0, x1, expert, col0, 512u, 2048u, ushort(lane), sums);
    }
  }

  if (simd == 0u) {
    if (uint(coord.y) < nRows) {
      *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x]) =
          bfloat4(bfloat(sums[0]), bfloat(sums[1]), bfloat(sums[2]), bfloat(sums[3]));
      *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x + 16u]) =
          bfloat4(bfloat(sums[8]), bfloat(sums[9]), bfloat(sums[10]), bfloat(sums[11]));
    }
    if (uint(coord.y) + 8u < nRows) {
      *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x]) =
          bfloat4(bfloat(sums[4]), bfloat(sums[5]), bfloat(sums[6]), bfloat(sums[7]));
      *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x + 16u]) =
          bfloat4(bfloat(sums[12]), bfloat(sums[13]), bfloat(sums[14]), bfloat(sums[15]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 1u) {
    if (uint(coord.y) < nRows) {
      const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x]);
      const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[coord.y][coord.x + 16u]);
      device coherent(device) bfloat *p = actBf16 + ulong(firstSlot + coord.y) * 512u + col0 + coord.x;
      p[0]  = bfloat(float(bfloat(sums[0]))  * m2d_silu(float(ga.x)));
      p[1]  = bfloat(float(bfloat(sums[1]))  * m2d_silu(float(ga.y)));
      p[2]  = bfloat(float(bfloat(sums[2]))  * m2d_silu(float(ga.z)));
      p[3]  = bfloat(float(bfloat(sums[3]))  * m2d_silu(float(ga.w)));
      p[16] = bfloat(float(bfloat(sums[8]))  * m2d_silu(float(gb.x)));
      p[17] = bfloat(float(bfloat(sums[9]))  * m2d_silu(float(gb.y)));
      p[18] = bfloat(float(bfloat(sums[10])) * m2d_silu(float(gb.z)));
      p[19] = bfloat(float(bfloat(sums[11])) * m2d_silu(float(gb.w)));
    }
    if (uint(coord.y) + 8u < nRows) {
      const bfloat4 ga = *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x]);
      const bfloat4 gb = *(threadgroup bfloat4 *)(&tgGate[coord.y + 8u][coord.x + 16u]);
      device coherent(device) bfloat *p = actBf16 + ulong(firstSlot + coord.y + 8u) * 512u + col0 + coord.x;
      p[0]  = bfloat(float(bfloat(sums[4]))  * m2d_silu(float(ga.x)));
      p[1]  = bfloat(float(bfloat(sums[5]))  * m2d_silu(float(ga.y)));
      p[2]  = bfloat(float(bfloat(sums[6]))  * m2d_silu(float(ga.z)));
      p[3]  = bfloat(float(bfloat(sums[7]))  * m2d_silu(float(ga.w)));
      p[16] = bfloat(float(bfloat(sums[12])) * m2d_silu(float(gb.x)));
      p[17] = bfloat(float(bfloat(sums[13])) * m2d_silu(float(gb.y)));
      p[18] = bfloat(float(bfloat(sums[14])) * m2d_silu(float(gb.z)));
      p[19] = bfloat(float(bfloat(sums[15])) * m2d_silu(float(gb.w)));
    }
  }
}

// One 64-column down tile (2 simdgroups x 32 cols = 1 plane tile) of tile `t`.
// Writes bfloat4 directly to expOutBf16[slot][col0..col0+31].
template <uint TYPE_D, uint SH_D>
inline void moe_m2d_down_tile(device const uchar *dp0, device const uchar *dp1, device const uchar *dmeta,
                              device const uchar *sdp0, device const uchar *sdp1, device const uchar *sdmeta,
                              device coherent(device) const bfloat *actBf16, device bfloat *expOutBf16,
                              device const uint *groups, uint t, uint dx, uint simd, uint lane) {
  const uint tBase = kM2dTilesOff + t * 3u;
  const uint expert = groups[tBase + 0u];
  const uint nRows = groups[tBase + 1u];
  const uint firstSlot = groups[tBase + 2u];
  const uint col0 = dx * 64u + simd * 32u;
  const ushort2 coord = m2d_lane_quad(ushort(lane));

  float sums[16];
  if (expert == kM2dSharedExpert) {
    const uint r0 = min(uint(coord.y), nRows - 1u);
    auto x0 = (device coherent(device) const uint2 *)(actBf16 + ulong(firstSlot + r0) * 512u + coord.x);
    if (nRows <= 8u) {
      moe_m2d_walk_shared<SH_D, false>(sdp0, sdp1, sdmeta, x0, x0, col0, 512u, ushort(lane), sums);
    } else {
      const uint r1 = min(uint(coord.y) + 8u, nRows - 1u);
      auto x1 = (device coherent(device) const uint2 *)(actBf16 + ulong(firstSlot + r1) * 512u + coord.x);
      moe_m2d_walk_shared<SH_D, true>(sdp0, sdp1, sdmeta, x0, x1, col0, 512u, ushort(lane), sums);
    }
  } else {
    const uint r0 = min(uint(coord.y), nRows - 1u);
    auto x0 = (device coherent(device) const uint4 *)(actBf16 + ulong(firstSlot + r0) * 512u + 2u * coord.x);
    if (nRows <= 8u) {
      moe_m2d_walk<TYPE_D, false>(dp0, dp1, dmeta, x0, x0, expert, col0, 2048u, 512u, ushort(lane), sums);
    } else {
      const uint r1 = min(uint(coord.y) + 8u, nRows - 1u);
      auto x1 = (device coherent(device) const uint4 *)(actBf16 + ulong(firstSlot + r1) * 512u + 2u * coord.x);
      moe_m2d_walk<TYPE_D, true>(dp0, dp1, dmeta, x0, x1, expert, col0, 2048u, 512u, ushort(lane), sums);
    }
  }

  if (uint(coord.y) < nRows) {
    const uint slot0 = groups[kM2dSlotsOff + firstSlot + coord.y];
    const ulong dst = ulong(slot0) * 2048u + col0 + coord.x;
    *(device bfloat4 *)(expOutBf16 + dst) =
        bfloat4(bfloat(sums[0]), bfloat(sums[1]), bfloat(sums[2]), bfloat(sums[3]));
    *(device bfloat4 *)(expOutBf16 + dst + 16u) =
        bfloat4(bfloat(sums[8]), bfloat(sums[9]), bfloat(sums[10]), bfloat(sums[11]));
  }
  if (uint(coord.y) + 8u < nRows) {
    const uint slot1 = groups[kM2dSlotsOff + firstSlot + coord.y + 8u];
    const ulong dst = ulong(slot1) * 2048u + col0 + coord.x;
    *(device bfloat4 *)(expOutBf16 + dst) =
        bfloat4(bfloat(sums[4]), bfloat(sums[5]), bfloat(sums[6]), bfloat(sums[7]));
    *(device bfloat4 *)(expOutBf16 + dst + 16u) =
        bfloat4(bfloat(sums[12]), bfloat(sums[13]), bfloat(sums[14]), bfloat(sums[15]));
  }
}

// Fused top-8 routing + shared-expert scalar gate + x->xBf16 conversion
// + last-TG grouping with Tile 0 = shared expert (256), Tiles 1..nActive = routed experts,
// indirect grid emission, and chained counter zeroing. Grid: (rows), group: (256).
kernel void moe_route_group_m2d(device const float *logits [[buffer(0)]], device const float *y [[buffer(1)]],
                                device const float *sharedGate [[buffer(2)]], device uint *ids [[buffer(3)]],
                                device float *weights [[buffer(4)]], device bfloat *xBf16 [[buffer(5)]],
                                device uint *groups [[buffer(6)]], device atomic_uint *done [[buffer(7)]],
                                constant uint &rows [[buffer(8)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[8];
  threadgroup float candV[64];
  threadgroup uint candI[64];
  threadgroup float chosenV[8];
  threadgroup uint chosenI[8];
  threadgroup uint isLast[1];

  const float my = logits[row * 256u + tid];
  bool taken = false;
  for (uint r = 0; r < 8u; ++r) {
    const float cand = taken ? -INFINITY : my;
    const float m = simd_max(cand);
    const uint idx = simd_min(cand == m && !taken ? tid : 0xFFFFFFFFu);
    if (lane == 0) {
      candV[simd * 8u + r] = m;
      candI[simd * 8u + r] = idx;
    }
    if (tid == idx) taken = true;
  }

  float part = 0.f;
  const ulong rowOff = ulong(row) * 2048u;
  for (uint i = 0; i < 8u; ++i) {
    const uint d = tid + 256u * i;
    const float xv = y[rowOff + d];
    xBf16[rowOff + d] = bfloat(xv);
    part += xv * sharedGate[d];
  }
  const float pv = simd_sum(part);
  if (lane == 0) scratch[simd] = pv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0) {
    const float v0 = candV[lane], v1 = candV[lane + 32u];
    const uint i0 = candI[lane], i1 = candI[lane + 32u];
    bool t0 = false, t1 = false;
    for (uint r = 0; r < 8u; ++r) {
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
      for (uint k = 0; k < 8u; ++k) gate += scratch[k];
      const float lmax = chosenV[0];
      float e[8], sum = 0.f;
      for (uint r = 0; r < 8u; ++r) e[r] = fast::exp2((chosenV[r] - lmax) * kM2dLog2e), sum += e[r];
      for (uint r = 0; r < 8u; ++r) {
        ids[row * 9u + r] = chosenI[r];
        weights[row * 9u + r] = e[r] / sum;
      }
      ids[row * 9u + 8u] = kM2dSharedExpert;
      weights[row * 9u + 8u] = 1.f / (1.f + fast::exp2(-kM2dLog2e * gate));
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      const uint prev = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed);
      isLast[0] = (prev == rows - 1u) ? 1u : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!isLast[0]) return;

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (tid == 0) atomic_store_explicit(done, 0u, memory_order_relaxed);

  // Tile 0: shared expert (expert=256, nRows=rows, firstSlot=0, slots r*9+8).
  if (tid == 0u) {
    groups[kM2dTilesOff + 0u] = kM2dSharedExpert;
    groups[kM2dTilesOff + 1u] = rows;
    groups[kM2dTilesOff + 2u] = 0u;
  }
  if (tid < rows) groups[kM2dSlotsOff + tid] = tid * 9u + 8u;

  threadgroup atomic_uint mask[256][5];
  threadgroup uint sFirst[8], sAct[8], tgNTiles[1];
  const uint nWords = (rows <= 8u) ? 3u : 5u;
  for (uint w = 0; w < nWords; ++w) atomic_store_explicit(&mask[tid][w], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint totalSlots = rows * 9u;
  if (tid < totalSlots) {
    const uint id = ids[tid];
    if (id < 256u) atomic_fetch_or_explicit(&mask[id][tid >> 5], 1u << (tid & 31u), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint mw[5] = {};
  uint n = 0;
  for (uint w = 0; w < nWords; ++w) {
    mw[w] = atomic_load_explicit(&mask[tid][w], memory_order_relaxed);
    n += popcount(mw[w]);
  }
  const uint isAct = n != 0u ? 1u : 0u;
  const uint pf = simd_prefix_exclusive_sum(n);
  const uint pa = simd_prefix_exclusive_sum(isAct);
  if (lane == 31u) {
    sFirst[simd] = pf + n;
    sAct[simd] = pa + isAct;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint bf = 0, ba = 0;
  for (uint i = 0; i < simd; ++i) bf += sFirst[i], ba += sAct[i];
  const uint first = rows + bf + pf;
  const uint tileRank = 1u + ba + pa; // tile 0 is shared expert

  if (isAct) {
    const uint base = kM2dTilesOff + tileRank * 3u;
    groups[base + 0u] = tid;
    groups[base + 1u] = n;
    groups[base + 2u] = first;
    uint at = kM2dSlotsOff + first;
    for (uint w = 0; w < nWords; ++w) {
      uint bits = mw[w];
      while (bits) {
        const uint b = ctz(bits);
        groups[at++] = w * 32u + b;
        bits &= bits - 1u;
      }
    }
  }
  if (tid == 255u) {
    const uint nTiles = 1u + ba + pa + isAct;
    tgNTiles[0] = nTiles;
    groups[kM2dNTilesIdx] = nTiles;
    groups[kM2dChainedGridOff + 0u] = nTiles * (kM2dGuCols + kM2dDownCols);
    groups[kM2dChainedGridOff + 1u] = 1u;
    groups[kM2dChainedGridOff + 2u] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint counterWords = tgNTiles[0] * (1u + kM2dDownCols);
  for (uint i = tid; i < counterWords; i += 256u) groups[kM2dCountersOff + i] = 0u;
}

inline uint2 m2d_mma_lane(uint lane) {
  const uint qid = lane >> 2;
  return uint2((qid & 4u) | ((lane >> 1) & 3u), ((qid & 2u) << 1) | ((lane & 1u) << 1));
}

// Fused exact BF16->FP32 router matmul (simdgroup_float8x8, 8 in-TG K-splits) + shared-expert scalar gate
// + x->xBf16 + last-TG parallel top-8 routing, shared+routed grouping, indirect grid, and counter zeroing.
// Grid: (32), group: (256). Each TG owns 8 experts; its 8 simdgroups split K=2048 into 8x256 chunks and
// reduce in deterministic order 0..7 (100% exact BF16->FP32, 100% batch-invariant across T=1..16).
template <uint T>
kernel void moe_router_route_group_m2d(device const bfloat *routerBf16 [[buffer(0)]],
                                       device const float *x [[buffer(1)]],
                                       device const float *sharedGate [[buffer(2)]],
                                       device coherent(device) float *logits [[buffer(3)]],
                                       device uint *ids [[buffer(4)]], device float *weights [[buffer(5)]],
                                       device bfloat *xBf16 [[buffer(6)]], device uint *groups [[buffer(7)]],
                                       device atomic_uint *done [[buffer(8)]], constant uint &rows [[buffer(9)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float2 part[8][T * 32];
  threadgroup float sgScratch[8];
  threadgroup uint isLast[1];

  const uint2 f = m2d_mma_lane(lane);
  const uint fm = f.x, fn = f.y, c = fn >> 1;
  const uint row0 = tg * 8u;
  device const bfloat *wr = routerBf16 + ulong(row0 + fm) * 2048u;
  device const float *xr[T * 2];
#pragma unroll
  for (uint i = 0; i < T * 2; ++i)
    xr[i] = x + ulong(min((i >> 1) * 8u + fn + (i & 1u), rows - 1u)) * 2048u + 32u * (fm >> 1) + 16u * (fm & 1u);

  float2 acc[T];
#pragma unroll
  for (uint t = 0; t < T; ++t) acc[t] = float2(0.f);

  const uint kBegin = simd * 256u;
  for (uint k0 = kBegin; k0 < kBegin + 256u; k0 += 128u) {
    float w[32];
    device const bfloat4 *wp = (device const bfloat4 *)(wr + k0 + 32u * c);
#pragma unroll
    for (uint j = 0; j < 8u; ++j) {
      const float4 wf = float4(wp[j]);
      w[4u * j + 0u] = wf.x;
      w[4u * j + 1u] = wf.y;
      w[4u * j + 2u] = wf.z;
      w[4u * j + 3u] = wf.w;
    }
#pragma unroll
    for (uint t = 0; t < T; ++t) {
      simdgroup_float8x8 d;
      d.thread_elements()[0] = acc[t].x;
      d.thread_elements()[1] = acc[t].y;
      for (uint j4 = 0; j4 < 16u; j4 += 4u) {
        const float4 x0 = float4(*(device const packed_float4 *)(xr[t * 2u] + k0 + j4));
        const float4 x1 = float4(*(device const packed_float4 *)(xr[t * 2u + 1u] + k0 + j4));
#pragma unroll
        for (uint jj = 0; jj < 4u; ++jj) {
          simdgroup_float8x8 m, xm;
          m.thread_elements()[0] = w[j4 + jj];
          m.thread_elements()[1] = w[j4 + jj + 16u];
          xm.thread_elements()[0] = x0[jj];
          xm.thread_elements()[1] = x1[jj];
          simdgroup_multiply_accumulate(d, m, xm, d);
        }
      }
      acc[t] = float2(d.thread_elements()[0], d.thread_elements()[1]);
    }
  }
#pragma unroll
  for (uint t = 0; t < T; ++t) part[simd][t * 32u + lane] = acc[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0u) {
#pragma unroll
    for (uint t = 0; t < T; ++t) {
      float sx = 0.f, sy = 0.f;
      for (uint i = 0; i < 8u; ++i) {
        const float2 p = part[i][t * 32u + lane];
        sx += p.x;
        sy += p.y;
      }
      const uint b0 = t * 8u + fn;
      if (b0 < rows) logits[ulong(b0) * 256u + row0 + fm] = sx;
      if (b0 + 1u < rows) logits[ulong(b0 + 1u) * 256u + row0 + fm] = sy;
    }
  }

  if (tg < rows) {
    float part = 0.f;
    const ulong rowOff = ulong(tg) * 2048u;
    for (uint i = 0; i < 8u; ++i) {
      const uint d = tid + 256u * i;
      const float xv = x[rowOff + d];
      xBf16[rowOff + d] = bfloat(xv);
      part += xv * sharedGate[d];
    }
    const float pv = simd_sum(part);
    if (lane == 0u) sgScratch[simd] = pv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float gate = 0.f;
      for (uint k = 0; k < 8u; ++k) gate += sgScratch[k];
      ids[tg * 9u + 8u] = kM2dSharedExpert;
      weights[tg * 9u + 8u] = 1.f / (1.f + fast::exp2(-kM2dLog2e * gate));
    }
  }

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    const uint prev = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed);
    isLast[0] = (prev == 31u) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!isLast[0]) return;

  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (tid == 0u) atomic_store_explicit(done, 0u, memory_order_relaxed);

  threadgroup uint tgIds[16 * 8];
  // Top-8 selection: 1-wave 16-lane sub-group per row for T=2 (rows 9..16), 32-lane per row for T=1.
  if constexpr (T == 1u) {
    for (uint r = simd; r < rows; r += 8u) {
      float v[8];
#pragma unroll
      for (uint k = 0; k < 8u; ++k) v[k] = logits[ulong(r) * 256u + lane + 32u * k];
      uint taken = 0u;
      float chosenV[8];
      uint chosenI[8];
      for (uint rank = 0; rank < 8u; ++rank) {
        float bestV = -INFINITY;
        uint bestIdx = 0xFFFFFFFFu;
#pragma unroll
        for (uint k = 0; k < 8u; ++k) {
          if (!((taken >> k) & 1u)) {
            const float val = v[k];
            const uint idx = lane + 32u * k;
            if (val > bestV || (val == bestV && idx < bestIdx)) {
              bestV = val;
              bestIdx = idx;
            }
          }
        }
        const float m = simd_max(bestV);
        const uint win = simd_min(bestV == m ? bestIdx : 0xFFFFFFFFu);
        chosenV[rank] = m;
        chosenI[rank] = win;
        if ((win & 31u) == lane) taken |= 1u << (win >> 5);
      }
      if (lane == 0u) {
        const float lmax = chosenV[0];
        float ev[8], sum = 0.f;
        for (uint k = 0; k < 8u; ++k) ev[k] = fast::exp2((chosenV[k] - lmax) * kM2dLog2e), sum += ev[k];
        for (uint k = 0; k < 8u; ++k) {
          ids[r * 9u + k] = chosenI[k];
          weights[r * 9u + k] = ev[k] / sum;
          tgIds[r * 8u + k] = chosenI[k];
        }
      }
    }
  } else {
    const uint halfId = lane >> 4;
    const uint hl = lane & 15u;
    const uint r = simd * 2u + halfId;
    const bool active = r < rows;
    const uint rr = active ? r : 0u;
    float v[16];
#pragma unroll
    for (uint k = 0; k < 16u; ++k) v[k] = logits[ulong(rr) * 256u + hl + 16u * k];
    uint taken = 0u;
    float chosenV[8];
    uint chosenI[8];
    for (uint rank = 0; rank < 8u; ++rank) {
      float bestV = -INFINITY;
      uint bestIdx = 0xFFFFFFFFu;
#pragma unroll
      for (uint k = 0; k < 16u; ++k) {
        if (!((taken >> k) & 1u)) {
          const float val = v[k];
          const uint idx = hl + 16u * k;
          if (val > bestV || (val == bestV && idx < bestIdx)) {
            bestV = val;
            bestIdx = idx;
          }
        }
      }
      float m = bestV;
      m = max(m, simd_shuffle_xor(m, 8u));
      m = max(m, simd_shuffle_xor(m, 4u));
      m = max(m, simd_shuffle_xor(m, 2u));
      m = max(m, simd_shuffle_xor(m, 1u));
      uint win = (bestV == m) ? bestIdx : 0xFFFFFFFFu;
      win = min(win, simd_shuffle_xor(win, 8u));
      win = min(win, simd_shuffle_xor(win, 4u));
      win = min(win, simd_shuffle_xor(win, 2u));
      win = min(win, simd_shuffle_xor(win, 1u));
      chosenV[rank] = m;
      chosenI[rank] = win;
      if ((win & 15u) == hl) taken |= 1u << (win >> 4);
    }
    if (active && hl == 0u) {
      const float lmax = chosenV[0];
      float ev[8], sum = 0.f;
      for (uint k = 0; k < 8u; ++k) ev[k] = fast::exp2((chosenV[k] - lmax) * kM2dLog2e), sum += ev[k];
      for (uint k = 0; k < 8u; ++k) {
        ids[r * 9u + k] = chosenI[k];
        weights[r * 9u + k] = ev[k] / sum;
        tgIds[r * 8u + k] = chosenI[k];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Tile 0: shared expert (expert=256, nRows=rows, firstSlot=0, slots r*9+8).
  if (tid == 0u) {
    groups[kM2dTilesOff + 0u] = kM2dSharedExpert;
    groups[kM2dTilesOff + 1u] = rows;
    groups[kM2dTilesOff + 2u] = 0u;
  }
  if (tid < rows) groups[kM2dSlotsOff + tid] = tid * 9u + 8u;

  threadgroup atomic_uint mask[256][5];
  threadgroup uint sFirst[8], sAct[8], tgNTiles[1];
  const uint nWords = (rows <= 8u) ? 3u : 5u;
  for (uint w = 0; w < nWords; ++w) atomic_store_explicit(&mask[tid][w], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint routedSlots = rows * 8u;
  if (tid < routedSlots) {
    const uint id = tgIds[tid];
    const uint slot = (tid >> 3) * 9u + (tid & 7u);
    atomic_fetch_or_explicit(&mask[id][slot >> 5], 1u << (slot & 31u), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint mw[5] = {};
  uint n = 0;
  for (uint w = 0; w < nWords; ++w) {
    mw[w] = atomic_load_explicit(&mask[tid][w], memory_order_relaxed);
    n += popcount(mw[w]);
  }
  const uint isAct = n != 0u ? 1u : 0u;
  const uint pf = simd_prefix_exclusive_sum(n);
  const uint pa = simd_prefix_exclusive_sum(isAct);
  if (lane == 31u) {
    sFirst[simd] = pf + n;
    sAct[simd] = pa + isAct;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint bf = 0, ba = 0;
  for (uint i = 0; i < simd; ++i) bf += sFirst[i], ba += sAct[i];
  const uint first = rows + bf + pf;
  const uint tileRank = 1u + ba + pa;

  if (isAct) {
    const uint base = kM2dTilesOff + tileRank * 3u;
    groups[base + 0u] = tid;
    groups[base + 1u] = n;
    groups[base + 2u] = first;
    uint at = kM2dSlotsOff + first;
    for (uint w = 0; w < nWords; ++w) {
      uint bits = mw[w];
      while (bits) {
        const uint b = ctz(bits);
        groups[at++] = w * 32u + b;
        bits &= bits - 1u;
      }
    }
  }
  if (tid == 255u) {
    const uint nTiles = 1u + ba + pa + isAct;
    tgNTiles[0] = nTiles;
    groups[kM2dNTilesIdx] = nTiles;
    groups[kM2dChainedGridOff + 0u] = nTiles * (kM2dGuCols + kM2dDownCols);
    groups[kM2dChainedGridOff + 1u] = 1u;
    groups[kM2dChainedGridOff + 2u] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint counterWords = tgNTiles[0] * (1u + kM2dDownCols);
  for (uint i = tid; i < counterWords; i += 256u) groups[kM2dCountersOff + i] = 0u;
}

template [[host_name("moe_router_route_group_m2d_r8")]] kernel void moe_router_route_group_m2d<1u>(
    device const bfloat *, device const float *, device const float *, device coherent(device) float *,
    device uint *, device float *, device bfloat *, device uint *, device atomic_uint *, constant uint &,
    uint, uint, uint, uint);
template [[host_name("moe_router_route_group_m2d_r16")]] kernel void moe_router_route_group_m2d<2u>(
    device const bfloat *, device const float *, device const float *, device coherent(device) float *,
    device uint *, device float *, device bfloat *, device uint *, device atomic_uint *, constant uint &,
    uint, uint, uint, uint);

// Single-dispatch chained routed + shared MoE: gate/up + SwiGLU + down in 1 indirect dispatch.
template <uint TYPE_G, uint TYPE_U, uint TYPE_D, uint SH_G, uint SH_U, uint SH_D>
kernel void moe_m2d_chained(device const uchar *gp0 [[buffer(0)]], device const uchar *gp1 [[buffer(1)]],
                            device const uchar *gmeta [[buffer(2)]], device const uchar *up0 [[buffer(3)]],
                            device const uchar *up1 [[buffer(4)]], device const uchar *umeta [[buffer(5)]],
                            device const uchar *dp0 [[buffer(6)]], device const uchar *dp1 [[buffer(7)]],
                            device const uchar *dmeta [[buffer(8)]],
                            device const uchar *sgp0 [[buffer(9)]], device const uchar *sgp1 [[buffer(10)]],
                            device const uchar *sgmeta [[buffer(11)]], device const uchar *sup0 [[buffer(12)]],
                            device const uchar *sup1 [[buffer(13)]], device const uchar *sumeta [[buffer(14)]],
                            device const uchar *sdp0 [[buffer(15)]], device const uchar *sdp1 [[buffer(16)]],
                            device const uchar *sdmeta [[buffer(17)]],
                            device const bfloat *xBf16 [[buffer(18)]],
                            device coherent(device) bfloat *actBf16 [[buffer(19)]],
                            device bfloat *expOutBf16 [[buffer(20)]], device uint *groups [[buffer(21)]],
                            uint i [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint CStride = 1u + kM2dDownCols;
  threadgroup bfloat tgGate[16][32];
  threadgroup uint arrival[1];
  threadgroup uint marks[kM2dDownCols];

  const uint nTiles = groups[kM2dNTilesIdx];
  device atomic_uint *counters = (device atomic_uint *)(groups + kM2dCountersOff);

  if (i < kM2dGuCols * nTiles) {
    const uint y = i / kM2dGuCols, gx = i % kM2dGuCols;
    moe_m2d_gu_tile<TYPE_G, TYPE_U, SH_G, SH_U>(gp0, gp1, gmeta, up0, up1, umeta,
                                                sgp0, sgp1, sgmeta, sup0, sup1, sumeta,
                                                xBf16, actBf16, groups, y, gx, simd, lane, tgGate);
    device atomic_uint *tile = counters + y * CStride;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_none);
    if (tid == 0u) arrival[0] = atomic_fetch_add_explicit(tile, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (arrival[0] != kM2dGuCols - 1u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < kM2dDownCols) marks[tid] = atomic_exchange_explicit(tile + 1u + tid, kM2dReady, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dx = 0; dx < kM2dDownCols; ++dx) {
      if (marks[dx] == kM2dGivenUp) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_m2d_down_tile<TYPE_D, SH_D>(dp0, dp1, dmeta, sdp0, sdp1, sdmeta,
                                        (device coherent(device) const bfloat *)actBf16,
                                        expOutBf16, groups, y, dx, simd, lane);
      }
    }
    return;
  }

  const uint j = i - kM2dGuCols * nTiles;
  const uint y = j / kM2dDownCols, dx = j % kM2dDownCols;
  device atomic_uint *mark = counters + y * CStride + 1u + dx;
  if (tid == 0u) {
    bool ready = false;
    for (uint poll = 0; poll < kM2dPolls && !ready; ++poll)
      ready = atomic_load_explicit(mark, memory_order_relaxed) == kM2dReady;
    arrival[0] = ready || (atomic_exchange_explicit(mark, kM2dGivenUp, memory_order_relaxed) == kM2dReady);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!arrival[0]) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  moe_m2d_down_tile<TYPE_D, SH_D>(dp0, dp1, dmeta, sdp0, sdp1, sdmeta,
                                  (device coherent(device) const bfloat *)actBf16,
                                  expOutBf16, groups, y, dx, simd, lane);
}

// Vectorized bfloat4 MoE combine (exact same bits as moe_combine_f4, 2x less read traffic). Grid: (512, rows).
kernel void moe_combine_bf16(device const bfloat *out [[buffer(0)]], device const float *weights [[buffer(1)]],
                             device float *branch [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, row = gid.y;
  float4 s = float4(0.f);
  for (uint r = 0; r < 9u; ++r) {
    const float w = weights[row * 9u + r];
    const bfloat4 v = *(device const bfloat4 *)(out + (ulong(row) * 9u + r) * 2048u + d4 * 4u);
    s += w * float4(v);
  }
  *(device float4 *)(branch + ulong(row) * 2048u + d4 * 4u) =
      float4(m2d_bf16r(s.x), m2d_bf16r(s.y), m2d_bf16r(s.z), m2d_bf16r(s.w));
}

#define INST_M2D_CHAIN(TG, TU, TD, SG, SU, SD) \
  template [[host_name("moe_m2d_chain_" #TG "_" #TU "_" #TD "_" #SG "_" #SU "_" #SD)]] \
  kernel void moe_m2d_chained<TG, TU, TD, SG, SU, SD>( \
      device const uchar *, device const uchar *, device const uchar *, \
      device const uchar *, device const uchar *, device const uchar *, \
      device const uchar *, device const uchar *, device const uchar *, \
      device const uchar *, device const uchar *, device const uchar *, \
      device const uchar *, device const uchar *, device const uchar *, \
      device const uchar *, device const uchar *, device const uchar *, \
      device const bfloat *, device coherent(device) bfloat *, device bfloat *, device uint *, \
      uint, uint, uint, uint);
#define INST_M2D_CHAIN_H(TG, TU, TD, SG, SU, SD) INST_M2D_CHAIN(TG, TU, TD, SG, SU, SD)

// All 10 (routed g/u/d, shared g/u/d) 6-tuples across the 40 layers of Qwen4-35B-A3B-Ora-3.5bpw:
INST_M2D_CHAIN_H(GGML_IQ2_XS,  GGML_IQ2_S,   GGML_IQ3_XXS, GGML_Q5_K, GGML_IQ4_XS, GGML_Q5_K) // L0
INST_M2D_CHAIN_H(GGML_IQ2_XS,  GGML_IQ2_S,   GGML_IQ2_S,   GGML_Q5_K, GGML_IQ4_XS, GGML_Q5_K) // L1,3,4
INST_M2D_CHAIN_H(GGML_IQ2_XS,  GGML_IQ2_XS,  GGML_IQ2_S,   GGML_Q5_K, GGML_IQ4_XS, GGML_Q5_K) // L2
INST_M2D_CHAIN_H(GGML_IQ2_S,   GGML_IQ2_S,   GGML_IQ3_XXS, GGML_Q5_K, GGML_IQ4_XS, GGML_Q5_K) // L5..14
INST_M2D_CHAIN_H(GGML_IQ3_S,   GGML_IQ3_S,   GGML_IQ3_S,   GGML_Q6_K, GGML_Q5_K,   GGML_Q6_K) // L15
INST_M2D_CHAIN_H(GGML_IQ3_S,   GGML_IQ3_S,   GGML_IQ3_S,   GGML_Q5_K, GGML_Q5_K,   GGML_Q6_K) // L16..24
INST_M2D_CHAIN_H(GGML_IQ3_XXS, GGML_IQ3_S,   GGML_IQ3_S,   GGML_Q5_K, GGML_Q5_K,   GGML_Q6_K) // L25..29
INST_M2D_CHAIN_H(GGML_IQ2_S,   GGML_IQ3_XXS, GGML_IQ3_S,   GGML_Q5_K, GGML_Q5_K,   GGML_Q6_K) // L30..32,34
INST_M2D_CHAIN_H(GGML_IQ2_S,   GGML_IQ3_XXS, GGML_IQ3_S,   GGML_Q5_K, GGML_Q5_K,   GGML_Q5_K) // L33
INST_M2D_CHAIN_H(GGML_IQ3_XXS, GGML_IQ2_S,   GGML_IQ3_XXS, GGML_Q5_K, GGML_Q5_K,   GGML_Q6_K) // L35..39
