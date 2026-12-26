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

constexpr uchar iq_mk_signs7(uint i) {
  uint p = i;
  p ^= p >> 4;
  p ^= p >> 2;
  p ^= p >> 1;
  return uchar(i | ((p & 1u) << 7));
}

constant constexpr uchar kIqSigns7[128] = {
    iq_mk_signs7(0),   iq_mk_signs7(1),   iq_mk_signs7(2),   iq_mk_signs7(3),
    iq_mk_signs7(4),   iq_mk_signs7(5),   iq_mk_signs7(6),   iq_mk_signs7(7),
    iq_mk_signs7(8),   iq_mk_signs7(9),   iq_mk_signs7(10),  iq_mk_signs7(11),
    iq_mk_signs7(12),  iq_mk_signs7(13),  iq_mk_signs7(14),  iq_mk_signs7(15),
    iq_mk_signs7(16),  iq_mk_signs7(17),  iq_mk_signs7(18),  iq_mk_signs7(19),
    iq_mk_signs7(20),  iq_mk_signs7(21),  iq_mk_signs7(22),  iq_mk_signs7(23),
    iq_mk_signs7(24),  iq_mk_signs7(25),  iq_mk_signs7(26),  iq_mk_signs7(27),
    iq_mk_signs7(28),  iq_mk_signs7(29),  iq_mk_signs7(30),  iq_mk_signs7(31),
    iq_mk_signs7(32),  iq_mk_signs7(33),  iq_mk_signs7(34),  iq_mk_signs7(35),
    iq_mk_signs7(36),  iq_mk_signs7(37),  iq_mk_signs7(38),  iq_mk_signs7(39),
    iq_mk_signs7(40),  iq_mk_signs7(41),  iq_mk_signs7(42),  iq_mk_signs7(43),
    iq_mk_signs7(44),  iq_mk_signs7(45),  iq_mk_signs7(46),  iq_mk_signs7(47),
    iq_mk_signs7(48),  iq_mk_signs7(49),  iq_mk_signs7(50),  iq_mk_signs7(51),
    iq_mk_signs7(52),  iq_mk_signs7(53),  iq_mk_signs7(54),  iq_mk_signs7(55),
    iq_mk_signs7(56),  iq_mk_signs7(57),  iq_mk_signs7(58),  iq_mk_signs7(59),
    iq_mk_signs7(60),  iq_mk_signs7(61),  iq_mk_signs7(62),  iq_mk_signs7(63),
    iq_mk_signs7(64),  iq_mk_signs7(65),  iq_mk_signs7(66),  iq_mk_signs7(67),
    iq_mk_signs7(68),  iq_mk_signs7(69),  iq_mk_signs7(70),  iq_mk_signs7(71),
    iq_mk_signs7(72),  iq_mk_signs7(73),  iq_mk_signs7(74),  iq_mk_signs7(75),
    iq_mk_signs7(76),  iq_mk_signs7(77),  iq_mk_signs7(78),  iq_mk_signs7(79),
    iq_mk_signs7(80),  iq_mk_signs7(81),  iq_mk_signs7(82),  iq_mk_signs7(83),
    iq_mk_signs7(84),  iq_mk_signs7(85),  iq_mk_signs7(86),  iq_mk_signs7(87),
    iq_mk_signs7(88),  iq_mk_signs7(89),  iq_mk_signs7(90),  iq_mk_signs7(91),
    iq_mk_signs7(92),  iq_mk_signs7(93),  iq_mk_signs7(94),  iq_mk_signs7(95),
    iq_mk_signs7(96),  iq_mk_signs7(97),  iq_mk_signs7(98),  iq_mk_signs7(99),
    iq_mk_signs7(100), iq_mk_signs7(101), iq_mk_signs7(102), iq_mk_signs7(103),
    iq_mk_signs7(104), iq_mk_signs7(105), iq_mk_signs7(106), iq_mk_signs7(107),
    iq_mk_signs7(108), iq_mk_signs7(109), iq_mk_signs7(110), iq_mk_signs7(111),
    iq_mk_signs7(112), iq_mk_signs7(113), iq_mk_signs7(114), iq_mk_signs7(115),
    iq_mk_signs7(116), iq_mk_signs7(117), iq_mk_signs7(118), iq_mk_signs7(119),
    iq_mk_signs7(120), iq_mk_signs7(121), iq_mk_signs7(122), iq_mk_signs7(123),
    iq_mk_signs7(124), iq_mk_signs7(125), iq_mk_signs7(126), iq_mk_signs7(127),
};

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
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint e = uint(*(device const ushort *)(p0 + 2u * l));
    const uint sc = (uint(*p1) >> (4u * (l >> 1))) & 0xFu;
    const uint idx = (e & 511u) * 2u;
    iq_signed_half4(kIQ2XSHalf.v[idx], kIQ2XSHalf.v[idx + 1u], iq_signs7(e >> 9),
                    m.d * float(1u + 2u * sc), lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ2_S> {
  static constexpr constant uint P0 = 8u, P1 = 2u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta) * 0.125f};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint qs_sg = uint(*(device const ushort *)(p0 + 2u * l));
    const uint q = uint(*(device const ushort *)p1);
    const uint sc = (q >> (8u + 4u * (l >> 1))) & 0xFu;
    const uint idx = ((qs_sg & 0xFFu) | (((q >> (2u * l)) & 3u) << 8)) * 2u;
    iq_signed_half4(kIQ2SHalf.v[idx], kIQ2SHalf.v[idx + 1u], qs_sg >> 8,
                    m.d * float(1u + 2u * sc), lo, hi);
  }
};

template <> struct IqFmtTraits<GGML_IQ3_XXS> {
  static constexpr constant uint P0 = 8u, P1 = 4u, MB = 2u;
  struct SuperMeta { float d; };
  static inline SuperMeta loadMeta(device const uchar *meta) {
    return {float(*(device const half *)meta) * 0.25f};
  }
  static inline void decodeEntry(device const uchar *p0, device const uchar *p1, SuperMeta m,
                                 uint /*jg*/, ushort l, thread half4 &lo, thread half4 &hi) {
    const uint q = uint(*(device const ushort *)(p0 + 2u * l));
    const uint aux = *(device const uint *)p1;
    const uint sg = uint(kIqSigns7[(aux >> (7u * l)) & 127u]);
    const float s = m.d * float(1u + 2u * (aux >> 28));
    iq_signed_half4(kIQ3XXSHalf.v[q & 0xFFu], kIQ3XXSHalf.v[q >> 8], sg, s, lo, hi);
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
    iq_signed_half4(kIQ3SHalf.v[i0], kIQ3SHalf.v[i1], uint(p0[8u + l]),
                    m.d * float(1u + 2u * sc), lo, hi);
  }
};
