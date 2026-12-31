// How the dense kernels read the weight planes of src/dense_m2d_pack.hpp: chunk `j` of a column's 32-weight group,
// as the eight half weights that one lane of a cooperative tensor holds.
#pragma once
#include <metal_stdlib>
#include "../src/types.h"
using namespace metal;

template <uint TYPE> struct FmtInfo;
template <> struct FmtInfo<GGML_Q8_0>   { static constexpr constant uint P0 = 32, P1 = 0, MB = 2, MG = 1, C0 = 8, C1 = 0; };
template <> struct FmtInfo<GGML_IQ4_XS> { static constexpr constant uint P0 = 16, P1 = 0, MB = 8, MG = 8, C0 = 4, C1 = 0; };
template <> struct FmtInfo<GGML_Q5_K>   { static constexpr constant uint P0 = 16, P1 = 4, MB = 16, MG = 8, C0 = 4, C1 = 1; };
template <> struct FmtInfo<GGML_Q6_K>   { static constexpr constant uint P0 = 16, P1 = 8, MB = 20, MG = 8, C0 = 4, C1 = 2; };
// The upper 4 bits of Q6_K codes, with the lower 2 at their middle.
constant constexpr uint kQ6Upper = 100;
template <> struct FmtInfo<kQ6Upper>    { static constexpr constant uint P0 = 16, P1 = 0, MB = 20, MG = 8, C0 = 4, C1 = 0; };
template <> struct FmtInfo<GGML_BF16>   { static constexpr constant uint P0 = 64, P1 = 0, MB = 0, MG = 1, C0 = 16, C1 = 0; };

// Per-format chunk decode to (lo, hi) half4.
// g0, g1, gm are pre-offset to (ptile, g, prow, chunk) outside the j=0..3 loop,
// and jg = (begin + sg) & 7 is invariant across the entire K loop (g steps by 8).
template <uint TYPE>
inline void decode_chunk(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg, ushort j,
                         threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi);

template <>
inline void decode_chunk<GGML_Q8_0>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const half d = *(device const half *)(gm + (8 * j) * 2);
  const uint2 q = *(device const uint2 *)(g0 + (8 * j) * 32);
  lo = half4(as_type<char4>(q.x)) * d;
  hi = half4(as_type<char4>(q.y)) * d;
}

template <>
inline void decode_chunk<GGML_IQ4_XS>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort jg,
                                      ushort j, threadgroup const half2 *lut, thread half4 &lo, thread half4 &hi) {
  const uint q = *(device const uint *)(g0 + (8 * j) * 16);
  const uint2 mt = *(device const uint2 *)(gm + (8 * j) * 8);
  const float d = float(as_type<half>(ushort(mt.x & 0xFFFFu)));
  const uint sh = mt.x >> 16;
  const int ls = int((mt.y >> (4u * jg)) & 0xFu) | int(((sh >> (2u * jg)) & 3u) << 4);
  const float sc = d * float(ls - 32);
  const uchar4 b = as_type<uchar4>(q);
  lo = half4(half2(float2(lut[b.x]) * sc), half2(float2(lut[b.y]) * sc));
  hi = half4(half2(float2(lut[b.z]) * sc), half2(float2(lut[b.w]) * sc));
}

// `low`: jg < 4, a constant where the caller knows it.
__attribute__((always_inline)) inline void decode_q5k(bool low, device const uchar *g0, device const uchar *g1,
                                                      device const uchar *gm, ushort jg, ushort j, thread half4 &lo,
                                                      thread half4 &hi) {
  const uint w0 = *(device const uint *)(g0 + (8 * j) * 16);
  const uint b1 = g1[(8 * j) * 4];
  const uint4 hdr = *(device const uint4 *)(gm + (8 * j) * 16);
  uint sc, mn;
  if (low) {
    const uint sh = 8u * jg;
    sc = (hdr.y >> sh) & 63u;
    mn = (hdr.z >> sh) & 63u;
  } else {
    const uint sh = 8u * (jg - 4), w = hdr.w >> sh;
    sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
    mn = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
  }
  const float s = float(as_type<half>(ushort(hdr.x & 0xFFFFu))) * float(sc);
  const float m = -float(as_type<half>(ushort(hdr.x >> 16))) * float(mn);
  const uint sp = (b1 & 0x55u) | ((b1 & 0xAAu) << 15);
  const uint4 q5 = ((uint4(w0) >> uint4(0, 4, 8, 12)) & 0x000F000Fu) |
                   (((uint4(sp) >> uint4(0, 2, 4, 6)) & 0x00010001u) << 4);
  const float2 c0f = float2(as_type<half2>(q5.x | 0x64006400u) - half2(1024.0h));
  const float2 c1f = float2(as_type<half2>(q5.y | 0x64006400u) - half2(1024.0h));
  const float2 c2f = float2(as_type<half2>(q5.z | 0x64006400u) - half2(1024.0h));
  const float2 c3f = float2(as_type<half2>(q5.w | 0x64006400u) - half2(1024.0h));
  lo = half4(half2(fma(c0f, float2(s), float2(m))), half2(fma(c1f, float2(s), float2(m))));
  hi = half4(half2(fma(c2f, float2(s), float2(m))), half2(fma(c3f, float2(s), float2(m))));
}

template <>
inline void decode_chunk<GGML_Q5_K>(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  decode_q5k(jg < 4u, g0, g1, gm, jg, j, lo, hi);
}

template <>
inline void decode_chunk<GGML_Q6_K>(device const uchar *g0, device const uchar *g1, device const uchar *gm, ushort jg,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const uint w0 = *(device const uint *)(g0 + (8 * j) * 16);
  const uint w1 = *(device const ushort *)(g1 + (8 * j) * 8);
  device const uchar *mp = gm + (8 * j) * 20;
  const ushort scPair = *(device const ushort *)(mp + 2u * jg);
  const float d = float(*(device const half *)(mp + 16));
  const float sLo = d * float(as_type<char>(uchar(scPair & 0xFFu)));
  const float sHi = d * float(as_type<char>(uchar(scPair >> 8)));
  const uint sp = (w1 & 0x3333u) | ((w1 & 0xCCCCu) << 14);
  const uint4 q6 = (((uint4(w0) >> uint4(0, 4, 8, 12)) & 0x000F000Fu) << 2) |
                   ((uint4(sp) >> uint4(0, 4, 8, 12)) & 0x00030003u);
  const float2 c0f = float2(as_type<half2>(q6.x | 0x64006400u) - half2(1056.0h));
  const float2 c1f = float2(as_type<half2>(q6.y | 0x64006400u) - half2(1056.0h));
  const float2 c2f = float2(as_type<half2>(q6.z | 0x64006400u) - half2(1056.0h));
  const float2 c3f = float2(as_type<half2>(q6.w | 0x64006400u) - half2(1056.0h));
  lo = half4(half2(c0f * sLo), half2(c1f * sLo));
  hi = half4(half2(c2f * sHi), half2(c3f * sHi));
}

template <>
inline void decode_chunk<kQ6Upper>(device const uchar *g0, device const uchar *, device const uchar *gm, ushort jg,
                                   ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const uint w0 = *(device const uint *)(g0 + (8 * j) * 16);
  device const uchar *mp = gm + (8 * j) * 20;
  const ushort scPair = *(device const ushort *)(mp + 2u * jg);
  const float d = float(*(device const half *)(mp + 16));
  const float sLo = d * float(as_type<char>(uchar(scPair & 0xFFu)));
  const float sHi = d * float(as_type<char>(uchar(scPair >> 8)));
  // 512 + 4 * code + 1.5 as a half
  const uint4 q = (((uint4(w0) >> uint4(0, 4, 8, 12)) & 0x000F000Fu) << 3) | 0x60036003u;
  lo = half4(half2(float2(as_type<half2>(q.x) - half2(544.0h)) * sLo),
             half2(float2(as_type<half2>(q.y) - half2(544.0h)) * sLo));
  hi = half4(half2(float2(as_type<half2>(q.z) - half2(544.0h)) * sHi),
             half2(float2(as_type<half2>(q.w) - half2(544.0h)) * sHi));
}

template <>
inline void decode_chunk<GGML_BF16>(device const uchar *g0, device const uchar *, device const uchar *, ushort,
                                    ushort j, threadgroup const half2 *, thread half4 &lo, thread half4 &hi) {
  const uint4 q = *(device const uint4 *)(g0 + (8 * j) * 64);
  lo = half4(float4(as_type<bfloat4>(q.xy)));
  hi = half4(float4(as_type<bfloat4>(q.zw)));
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
