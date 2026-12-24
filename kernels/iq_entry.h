// Shared entry-order routed IQ4/IQ3/IQ2 half4 decoders used by both decode
// (kernels/moe_m2d.metal) and chunked prefill (kernels/prefill_moe.metal).
//
// Numerics contract: round the block scale `s` to `half` first before scaling
// the signed grid bytes, so decode and prefill match bit for bit.
#pragma once

#include <metal_stdlib>
#include "../src/quant_tables.h"
#include "../src/types.h"

using namespace metal;

constant constexpr uint kIqTileRows = 64u;

inline uint iq_signs7(uint idx) { return idx | ((popcount(idx) & 1u) << 7); }

inline void iq_signed_entry(uint2 grid, uint signs, float s, thread half4 &lo, thread half4 &hi) {
  const half sh = half(s);
  const half4 g0 = half4(as_type<uchar4>(grid.x));
  const half4 g1 = half4(as_type<uchar4>(grid.y));
  lo = select(g0, -g0, bool4(signs & 1u, signs & 2u, signs & 4u, signs & 8u)) * sh;
  hi = select(g1, -g1, bool4(signs & 16u, signs & 32u, signs & 64u, signs & 128u)) * sh;
}

template <uint TYPE> struct IqFmtTraits;

template <> struct IqFmtTraits<GGML_IQ2_XS> {
  static constexpr constant uint P0 = 8u, P1 = 1u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta)};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = uint(*(device const ushort *)(p0 + 2u * l));
    const uint sc = (uint(*p1) >> (4u * (l >> 1))) & 0xFu;
    iq_signed_entry(as_type<uint2>(kIQ2XSGrid[e & 511u]), iq_signs7(e >> 9),
                    m.d * float(1u + 2u * sc) * 0.125f, lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ2_S> {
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
    iq_signed_entry(as_type<uint2>(kIQ2SGrid[idx]), qs_sg >> 8,
                    m.d * float(1u + 2u * sc) * 0.125f, lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ3_XXS> {
  static constexpr constant uint P0 = 8u, P1 = 4u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta)};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint aux = *(device const uint *)p1;
    const uint sg = iq_signs7((aux >> (7u * l)) & 127u);
    const float s = m.d * float(1u + 2u * (aux >> 28)) * 0.25f;
    iq_signed_entry(uint2(kIQ3XXSGrid[q & 0xFFu], kIQ3XXSGrid[q >> 8]), sg, s, lo, hi);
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
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint jg, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint sc = (m.sc >> (4u * jg)) & 0xFu;
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint qh = uint(*p1);
    const uint i0 = (q & 0xFFu) | (((qh >> (2u * l)) & 1u) << 8);
    const uint i1 = (q >> 8) | (((qh >> (2u * l + 1u)) & 1u) << 8);
    iq_signed_entry(uint2(kIQ3SGrid[i0], kIQ3SGrid[i1]), uint(p0[8u + l]),
                    m.d * float(1u + 2u * sc), lo, hi);
  }
};
