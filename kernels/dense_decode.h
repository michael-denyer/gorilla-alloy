// How the dense and shared-expert kernels read the weight planes of src/dense_m2d_pack.hpp: chunk `j` of a column's
// 32-weight group, as the eight half weights that one lane of a cooperative tensor holds.
#pragma once
#include <metal_stdlib>
#include "../src/quant_tables.h"
#include "../src/types.h"
using namespace metal;

template <uint TYPE> struct FmtInfo;

template <> struct FmtInfo<GGML_Q8_0> {
  static constexpr constant uint P0 = 32, P1 = 0, MB = 2, MG = 1, C0 = 8, C1 = 0;
  struct SuperMeta { uint unused; };
  static inline SuperMeta loadMeta(device const uchar *) { return {0u}; }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *gm, SuperMeta, ushort,
                            thread half4 &lo, thread half4 &hi) {
    const half d = *(device const half *)gm;
    const uint2 q = *(device const uint2 *)g0;
    lo = half4(as_type<char4>(q.x)) * d;
    hi = half4(as_type<char4>(q.y)) * d;
  }
  static inline void decodeLut(device const uchar *g0, device const uchar *g1, device const uchar *gm, SuperMeta m,
                               ushort jg, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
    decode(g0, g1, gm, m, jg, lo, hi);
  }
};

template <> struct FmtInfo<GGML_BF16> {
  static constexpr constant uint P0 = 64, P1 = 0, MB = 0, MG = 1, C0 = 16, C1 = 0;
  struct SuperMeta { uint unused; };
  static inline SuperMeta loadMeta(device const uchar *) { return {0u}; }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *, SuperMeta, ushort,
                            thread half4 &lo, thread half4 &hi) {
    const uint4 q = *(device const uint4 *)g0;
    lo = half4(float4(as_type<bfloat4>(q.xy)));
    hi = half4(float4(as_type<bfloat4>(q.zw)));
  }
  static inline void decodeLut(device const uchar *g0, device const uchar *g1, device const uchar *gm, SuperMeta m,
                               ushort jg, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
    decode(g0, g1, gm, m, jg, lo, hi);
  }
};

template <> struct FmtInfo<GGML_IQ4_XS> {
  static constexpr constant uint P0 = 16, P1 = 0, MB = 8, MG = 8, C0 = 4, C1 = 0;
  struct SuperMeta { float d; uint sh; uint sl; };
  static inline SuperMeta loadMeta(device const uchar *gm) {
    const uint2 mt = *(device const uint2 *)gm;
    return {float(as_type<half>(ushort(mt.x & 0xFFFFu))), mt.x >> 16, mt.y};
  }
  static inline float scale(SuperMeta m, ushort jg) {
    const int ls = int((m.sl >> (4u * jg)) & 0xFu) | int(((m.sh >> (2u * jg)) & 3u) << 4);
    return m.d * float(ls - 32);
  }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *, SuperMeta m, ushort jg,
                            thread half4 &lo, thread half4 &hi) {
    const float sc = scale(m, jg);
    const uchar4 b = as_type<uchar4>(*(device const uint *)g0);
    lo = half4(float4(float(kIQ4NLValues[b.x & 15u]), float(kIQ4NLValues[b.x >> 4]),
                      float(kIQ4NLValues[b.y & 15u]), float(kIQ4NLValues[b.y >> 4])) * sc);
    hi = half4(float4(float(kIQ4NLValues[b.z & 15u]), float(kIQ4NLValues[b.z >> 4]),
                      float(kIQ4NLValues[b.w & 15u]), float(kIQ4NLValues[b.w >> 4])) * sc);
  }
  static inline void decodeLut(device const uchar *g0, device const uchar *, device const uchar *, SuperMeta m,
                               ushort jg, threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi) {
    // Note: in Metal's threadgroup address space, a valid TG buffer at offset 0 has pointer value 0,
    // so never test `if (lut)` at runtime. Callers with a TG table call decodeLut; others call decode.
    const float sc = scale(m, jg);
    const uchar4 b = as_type<uchar4>(*(device const uint *)g0);
    lo = half4(half2(float2(lut[b.x]) * sc), half2(float2(lut[b.y]) * sc));
    hi = half4(half2(float2(lut[b.z]) * sc), half2(float2(lut[b.w]) * sc));
  }
  template <class Grids>
  static inline void decodeEntry(Grids, device const uchar *p0, device const uchar *p1, SuperMeta m, uint jg, ushort c,
                                 thread half4 &lo, thread half4 &hi) {
    decode(p0 + uint(c) * C0, p1, nullptr, m, ushort(jg), lo, hi);
  }
};

template <> struct FmtInfo<GGML_Q5_K> {
  static constexpr constant uint P0 = 16, P1 = 4, MB = 16, MG = 8, C0 = 4, C1 = 1;
  struct SuperMeta { uint4 hdr; };
  static inline SuperMeta loadMeta(device const uchar *gm) { return {*(device const uint4 *)gm}; }
  static inline void decode(device const uchar *g0, device const uchar *g1, device const uchar *, SuperMeta m, ushort jg,
                            thread half4 &lo, thread half4 &hi) {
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
    const float s = float(as_type<half>(ushort(m.hdr.x & 0xFFFFu))) * float(sc);
    const float off = -float(as_type<half>(ushort(m.hdr.x >> 16))) * float(mn);
    const uint w0 = *(device const uint *)g0;
    const uint b1 = g1[0];
    const uint sp = (b1 & 0x55u) | ((b1 & 0xAAu) << 15);
    const uint4 q5 = ((uint4(w0) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) |
                     (((uint4(sp) >> uint4(0u, 2u, 4u, 6u)) & 0x00010001u) << 4);
    const float2 c0f = float2(as_type<half2>(q5.x | 0x64006400u) - half2(1024.0h));
    const float2 c1f = float2(as_type<half2>(q5.y | 0x64006400u) - half2(1024.0h));
    const float2 c2f = float2(as_type<half2>(q5.z | 0x64006400u) - half2(1024.0h));
    const float2 c3f = float2(as_type<half2>(q5.w | 0x64006400u) - half2(1024.0h));
    lo = half4(half2(fma(c0f, float2(s), float2(off))), half2(fma(c1f, float2(s), float2(off))));
    hi = half4(half2(fma(c2f, float2(s), float2(off))), half2(fma(c3f, float2(s), float2(off))));
  }
  static inline void decodeLut(device const uchar *g0, device const uchar *g1, device const uchar *gm, SuperMeta m,
                               ushort jg, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
    decode(g0, g1, gm, m, jg, lo, hi);
  }
  template <class Grids>
  static inline void decodeEntry(Grids, device const uchar *p0, device const uchar *p1, SuperMeta m, uint jg, ushort c,
                                 thread half4 &lo, thread half4 &hi) {
    decode(p0 + uint(c) * C0, p1 + uint(c) * C1, nullptr, m, ushort(jg), lo, hi);
  }
};

template <> struct FmtInfo<GGML_Q6_K> {
  static constexpr constant uint P0 = 16, P1 = 8, MB = 20, MG = 8, C0 = 4, C1 = 2;
  struct SuperMeta { uint4 sc; float d; };
  static inline SuperMeta loadMeta(device const uchar *gm) {
    return {uint4(*(device const packed_uint4 *)gm), float(*(device const half *)(gm + 16u))};
  }
  static inline void unpackWords(uint w0, uint w1, float sLo, float sHi, thread half4 &lo, thread half4 &hi) {
    const uint sp = (w1 & 0x3333u) | ((w1 & 0xCCCCu) << 14);
    const uint4 q6 = (((uint4(w0) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu) << 2) |
                     ((uint4(sp) >> uint4(0u, 4u, 8u, 12u)) & 0x00030003u);
    const float2 c0f = float2(as_type<half2>(q6.x | 0x64006400u) - half2(1056.0h));
    const float2 c1f = float2(as_type<half2>(q6.y | 0x64006400u) - half2(1056.0h));
    const float2 c2f = float2(as_type<half2>(q6.z | 0x64006400u) - half2(1056.0h));
    const float2 c3f = float2(as_type<half2>(q6.w | 0x64006400u) - half2(1056.0h));
    lo = half4(half2(c0f * sLo), half2(c1f * sLo));
    hi = half4(half2(c2f * sHi), half2(c3f * sHi));
  }
  static inline void decode(device const uchar *g0, device const uchar *g1, device const uchar *, SuperMeta m, ushort jg,
                            thread half4 &lo, thread half4 &hi) {
    const uint w = (jg < 2u) ? m.sc.x : (jg < 4u) ? m.sc.y : (jg < 6u) ? m.sc.z : m.sc.w;
    const uint pair = w >> (16u * (jg & 1u));
    const float sLo = m.d * float(as_type<char>(uchar(pair & 0xFFu)));
    const float sHi = m.d * float(as_type<char>(uchar((pair >> 8) & 0xFFu)));
    unpackWords(*(device const uint *)g0, *(device const ushort *)g1, sLo, sHi, lo, hi);
  }
  static inline void decodeLut(device const uchar *g0, device const uchar *g1, device const uchar *gm, SuperMeta m,
                               ushort jg, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
    decode(g0, g1, gm, m, jg, lo, hi);
  }
  template <class Grids>
  static inline void decodeEntry(Grids, device const uchar *p0, device const uchar *p1, SuperMeta m, uint jg, ushort c,
                                 thread half4 &lo, thread half4 &hi) {
    decode(p0 + uint(c) * C0, p1 + uint(c) * C1, nullptr, m, ushort(jg), lo, hi);
  }
};

// The upper 4 bits of Q6_K codes, with the lower 2 at their middle.
constant constexpr uint kQ6Upper = 100;
template <> struct FmtInfo<kQ6Upper> {
  static constexpr constant uint P0 = 16, P1 = 0, MB = 20, MG = 8, C0 = 4, C1 = 0;
  struct SuperMeta { ushort scPair; float d; };
  static inline SuperMeta loadMeta(device const uchar *) { return {0u, 0.f}; }
  static inline void decode(device const uchar *g0, device const uchar *, device const uchar *gm, SuperMeta, ushort jg,
                            thread half4 &lo, thread half4 &hi) {
    const uint w0 = *(device const uint *)g0;
    const ushort scPair = *(device const ushort *)(gm + 2u * jg);
    const float d = float(*(device const half *)(gm + 16));
    const float sLo = d * float(as_type<char>(uchar(scPair & 0xFFu)));
    const float sHi = d * float(as_type<char>(uchar(scPair >> 8)));
    const uint4 q = (((uint4(w0) >> uint4(0, 4, 8, 12)) & 0x000F000Fu) << 3) | 0x60036003u;
    lo = half4(half2(float2(as_type<half2>(q.x) - half2(544.0h)) * sLo),
               half2(float2(as_type<half2>(q.y) - half2(544.0h)) * sLo));
    hi = half4(half2(float2(as_type<half2>(q.z) - half2(544.0h)) * sHi),
               half2(float2(as_type<half2>(q.w) - half2(544.0h)) * sHi));
  }
  static inline void decodeLut(device const uchar *g0, device const uchar *g1, device const uchar *gm, SuperMeta m,
                               ushort jg, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
    decode(g0, g1, gm, m, jg, lo, hi);
  }
};

// Per-format chunk decode to (lo, hi) half4.
// g0, g1, gm are pre-offset to (ptile, g, prow, chunk) outside the j=0..3 loop,
// and jg = (begin + sg) & 7 is invariant across the entire K loop (g steps by 8).
template <uint TYPE>
inline void decode_chunk(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg, ushort j,
                         threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi) {
  using FI = FmtInfo<TYPE>;
  device const uchar *mp = gm + (8u * j) * FI::MB;
  if constexpr (TYPE == GGML_Q6_K) {
    // Narrow 2-byte scale-pair load when metadata is not hoisted across jg = 0..7.
    const ushort scPair = *(device const ushort *)(mp + 2u * jg);
    const float d = float(*(device const half *)(mp + 16u));
    const float sLo = d * float(as_type<char>(uchar(scPair & 0xFFu)));
    const float sHi = d * float(as_type<char>(uchar(scPair >> 8)));
    FI::unpackWords(*(device const uint *)(g0 + (8u * j) * 16u), *(device const ushort *)(g1 + (8u * j) * 8u), sLo, sHi,
                    lo, hi);
  } else {
    FI::decodeLut(g0 + (8u * j) * FI::P0, g1 + (8u * j) * FI::P1, mp, FI::loadMeta(mp), jg, lut, lo, hi);
  }
}

// `low`: jg < 4, a constant where the caller knows it.
__attribute__((always_inline)) inline void decode_q5k(bool low, device const uchar *g0, device const uchar *g1,
                                                      device const uchar *gm, ushort jg, ushort j, thread half4 &lo,
                                                      thread half4 &hi) {
  using FI = FmtInfo<GGML_Q5_K>;
  device const uchar *mp = gm + (8u * j) * FI::MB;
  FI::decode(g0 + (8u * j) * FI::P0, g1 + (8u * j) * FI::P1, mp, FI::loadMeta(mp), low ? ushort(jg & 3u) : ushort(4u | (jg & 3u)), lo, hi);
}

// What one lane reads of 32 columns of a weight tile. Its operands of matmul2d(16, 32, 16) are the first and the
// last 16 weights of a group.
template <uint TYPE> struct LaneWeights {
  using FI = FmtInfo<TYPE>;
  device const uchar *p0, *p1, *pm;

  LaneWeights(device const uchar *plane0, device const uchar *plane1, device const uchar *meta, uint col0, uint groups,
              ushort2 xy) {
    const uint tile = col0 >> 6, row = (col0 & 63u) + xy.y, chunk = xy.x >> 2;
    p0 = plane0 + (ulong(tile) * groups * 64u + row) * FI::P0 + chunk * FI::C0;
    p1 = plane1 + (ulong(tile) * groups * 64u + row) * FI::P1 + chunk * FI::C1;
    pm = meta + (ulong(tile) * (groups / FI::MG) * 64u + row) * FI::MB;
  }

  // `jg`: g & 7, which some callers know outside their loop over the groups.
  template <class R>
  __attribute__((always_inline)) void load(uint g, ushort jg, thread R &r0, thread R &r1) const {
    device const uchar *g0 = p0 + ulong(g) * (64u * FI::P0);
    device const uchar *g1 = p1 + ulong(g) * (64u * FI::P1);
    device const uchar *gm = pm + ulong(g / FI::MG) * (64u * FI::MB);
#pragma unroll
    for (ushort j = 0; j < 4u; ++j) {
      half4 lo, hi;
      decode_chunk<TYPE>(g0, g1, gm, jg, j, nullptr, lo, hi);
#pragma unroll
      for (ushort i = 0; i < 4u; ++i) r0[4u * j + i] = lo[i], r1[4u * j + i] = hi[i];
    }
  }
};
