// Shared entry-order routed IQ4/IQ3/IQ2 half4 decoders used by both decode
// (kernels/moe_m2d.metal) and chunked prefill (kernels/prefill_moe.metal).
//
// Numerics contract: round the block scale `s` to `half` first before scaling
// the signed grid bytes, so decode and prefill match bit for bit.
#pragma once

#include <metal_stdlib>
#include "../src/kernel_args.h"
#include "../src/quant_tables.h"
#include "../src/types.h"

using namespace metal;

constant constexpr uint kIqTileRows = 64u;

inline uint iq_signs7(uint idx) { return idx | ((popcount(idx) & 1u) << 7); }

constexpr half4 iq_unpack_u32_h4(uint v) {
  return half4(half(v & 0xFFu), half((v >> 8) & 0xFFu), half((v >> 16) & 0xFFu), half(v >> 24));
}

template <uint N> struct IqHalfLut32 {
  half4 v[N];
  constexpr IqHalfLut32(constant const uint32_t *src) : v{} {
    for (uint i = 0; i < N; ++i) v[i] = iq_unpack_u32_h4(src[i]);
  }
};

template <uint N> struct IqHalfLut64 {
  half4 v[N * 2u];
  constexpr IqHalfLut64(constant const uint64_t *src) : v{} {
    for (uint i = 0; i < N; ++i) {
      v[2u * i] = iq_unpack_u32_h4(uint(src[i]));
      v[2u * i + 1u] = iq_unpack_u32_h4(uint(src[i] >> 32));
    }
  }
};

constant constexpr IqHalfLut32<256> kIQ3XXSHalf(kIQ3XXSGrid);
constant constexpr IqHalfLut32<512> kIQ3SHalf(kIQ3SGrid);
constant constexpr IqHalfLut64<512> kIQ2XSHalf(kIQ2XSGrid);
constant constexpr IqHalfLut64<1024> kIQ2SHalf(kIQ2SGrid);

// Where decodeEntry reads its grids. Decode takes the textures: its step waits for these random reads, and the texture unit
// serves them faster than the buffer cache. IQ2_S/IQ2_XS read one packed RGBA32Uint texel (8 halfs) per entry from texels2.
// Prompt processing, with 32 rows a tile, is faster from constant tables.
struct IqGridTexture {
  texture2d<half, access::read> texels;
  texture2d<uint, access::read> texels2;
  template <uint FIRST> half4 read(uint i) const {
    return texels.read(ushort2(ushort(i % kIqGridWidth), ushort((FIRST + i) / kIqGridWidth)));
  }
  template <uint FIRST> void readPair(uint i, thread half4 &g0, thread half4 &g1) const {
    const uint4 v = texels2.read(ushort2(ushort(i & (kIqGridWidth - 1u)), ushort((FIRST + i) / kIqGridWidth)));
    g0 = as_type<half4>(v.xy);
    g1 = as_type<half4>(v.zw);
  }
};
struct IqGridTables {
  template <uint FIRST> half4 read(uint i) const {
    if constexpr (FIRST == kIqGridIq2S) return kIQ2SHalf.v[i];
    else if constexpr (FIRST == kIqGridIq2Xs) return kIQ2XSHalf.v[i];
    else if constexpr (FIRST == kIqGridIq3S) return kIQ3SHalf.v[i];
    else return kIQ3XXSHalf.v[i];
  }
  template <uint FIRST> void readPair(uint i, thread half4 &g0, thread half4 &g1) const {
    if constexpr (FIRST == kIqGridIq2S) {
      g0 = kIQ2SHalf.v[i * 2u];
      g1 = kIQ2SHalf.v[i * 2u + 1u];
    } else {
      g0 = kIQ2XSHalf.v[i * 2u];
      g1 = kIQ2XSHalf.v[i * 2u + 1u];
    }
  }
};

// Multiply unsigned half4 grid entries by signed half(s): bit-exact with select(g, -g, signs) * half(s),
// and computes the sign select off the grid load's critical path.
inline void iq_signed_half4(half4 g0, half4 g1, uint signs, float s, thread half4 &lo, thread half4 &hi) {
  const half sh = half(s);
  const half4 pos = half4(sh), neg = half4(-sh);
  lo = g0 * select(pos, neg, bool4(signs & 1u, signs & 2u, signs & 4u, signs & 8u));
  hi = g1 * select(pos, neg, bool4(signs & 16u, signs & 32u, signs & 64u, signs & 128u));
}

template <uint TYPE> struct IqFmtTraits;

template <> struct IqFmtTraits<GGML_IQ2_XS> {
  static constexpr constant uint P0 = 8u, P1 = 1u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta) * 0.125f};
  }
  template <class Grids>
  static inline void decodeEntry(Grids grids, device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = uint(*(device const ushort *)(p0 + 2u * l));
    const uint sc = (uint(*p1) >> (4u * (l >> 1))) & 0xFu;
    half4 g0, g1;
    grids.template readPair<kIqGrid2Iq2Xs>(e & 511u, g0, g1);
    iq_signed_half4(g0, g1, iq_signs7(e >> 9), m.d * float(1u + 2u * sc), lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ2_S> {
  static constexpr constant uint P0 = 8u, P1 = 2u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta) * 0.125f};
  }
  template <class Grids>
  static inline void decodeEntry(Grids grids, device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint qs_sg = uint(*(device const ushort *)(p0 + 2u * l));
    const uint q = uint(*(device const ushort *)p1);
    const uint sc = (q >> (8u + 4u * (l >> 1))) & 0xFu;
    const uint idx = (qs_sg & 0xFFu) | (((q >> (2u * l)) & 3u) << 8);
    half4 g0, g1;
    grids.template readPair<kIqGrid2Iq2S>(idx, g0, g1);
    iq_signed_half4(g0, g1, qs_sg >> 8, m.d * float(1u + 2u * sc), lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ3_XXS> {
  static constexpr constant uint P0 = 8u, P1 = 4u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta) * 0.25f};
  }
  template <class Grids>
  static inline void decodeEntry(Grids grids, device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint aux = *(device const uint *)p1;
    const uint sg = iq_signs7((aux >> (7u * l)) & 127u);
    const float s = m.d * float(1u + 2u * (aux >> 28));
    iq_signed_half4(grids.template read<kIqGridIq3Xxs>(q & 0xFFu), grids.template read<kIqGridIq3Xxs>(q >> 8), sg, s, lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ3_S> {
  static constexpr constant uint P0 = 12u, P1 = 1u, MB = 6u;
  struct SuperMeta { float d; uint sc; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    const float d = float(*(device const half *)meta);
    const uint sc = uint(*(device const ushort *)(meta + 2u)) | (uint(*(device const ushort *)(meta + 4u)) << 16);
    return {d, sc};
  }
  template <class Grids>
  static inline void decodeEntry(Grids grids, device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint jg, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint sc = (m.sc >> (4u * jg)) & 0xFu;
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint qh = uint(*p1);
    const uint i0 = (q & 0xFFu) | (((qh >> (2u * l)) & 1u) << 8);
    const uint i1 = (q >> 8) | (((qh >> (2u * l + 1u)) & 1u) << 8);
    iq_signed_half4(grids.template read<kIqGridIq3S>(i0), grids.template read<kIqGridIq3S>(i1), uint(p0[8u + l]),
                    m.d * float(1u + 2u * sc), lo, hi);
  }
};
