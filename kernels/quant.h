// GGUF block decoding on the GPU: decode32 yields the 32 values of sub-block
// `sb` of a row (sub-blocks are 32 consecutive elements), matching ggml's
// dequantize_row_* bit for bit (tools/dequant_test.cpp checks the CPU twin).
#pragma once

#include <metal_stdlib>
#include "../src/quant_tables.h"
#include "../src/types.h"

using namespace metal;

inline float rdh(device const uchar *p) { return float(as_type<half>(ushort(p[0] | (p[1] << 8)))); }
inline uint rd16(device const uchar *p) { return uint(p[0] | (p[1] << 8)); }
inline uint signs7(uint i) { return i | ((popcount(i) & 1) << 7); }
inline float sgn(uint s, uint bit) { return (s >> bit) & 1 ? -1.f : 1.f; }

inline void scale_min_k4(uint j, device const uchar *q, thread uint &d, thread uint &m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

template <uint TYPE> inline void decode32(device const uchar *row, uint sb, thread float *y);

template <> inline void decode32<GGML_F32>(device const uchar *row, uint sb, thread float *y) {
  device const float *p = (device const float *)row + 32 * sb;
  for (uint j = 0; j < 32; ++j) y[j] = p[j];
}

template <> inline void decode32<GGML_BF16>(device const uchar *row, uint sb, thread float *y) {
  device const ushort *p = (device const ushort *)row + 32 * sb;
  for (uint j = 0; j < 32; ++j) y[j] = as_type<float>(uint(p[j]) << 16);
}

template <> inline void decode32<GGML_Q8_0>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 34 * sb;
  const float d = rdh(b);
  for (uint j = 0; j < 32; ++j) y[j] = d * float(as_type<char>(b[2 + j]));
}

template <> inline void decode32<GGML_IQ4_NL>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 18 * sb;
  const float d = rdh(b);
  for (uint j = 0; j < 16; ++j) {
    y[j] = d * float(kIQ4NLValues[b[2 + j] & 0xF]);
    y[j + 16] = d * float(kIQ4NLValues[b[2 + j] >> 4]);
  }
}

template <> inline void decode32<GGML_Q4_K>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 144 * (sb / 8);
  const uint ib = sb % 8, g = ib / 2, h = ib % 2;
  uint s, m;
  scale_min_k4(ib, b + 4, s, m);
  const float d = rdh(b) * float(s), mn = rdh(b + 2) * float(m);
  device const uchar *q = b + 16 + 32 * g;
  for (uint l = 0; l < 32; ++l) y[l] = d * float(h ? (q[l] >> 4) : (q[l] & 0xF)) - mn;
}

template <> inline void decode32<GGML_Q5_K>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 176 * (sb / 8);
  const uint ib = sb % 8, g = ib / 2, h = ib % 2;
  uint s, m;
  scale_min_k4(ib, b + 4, s, m);
  const float d = rdh(b) * float(s), mn = rdh(b + 2) * float(m);
  // Four values a 32-bit word: byte e of word w is value 4w + e (blocks are
  // 176 bytes from a 32-aligned tensor, so qh and ql are word aligned).
  device const uint *qh = (device const uint *)(b + 16), *ql = (device const uint *)(b + 48 + 32 * g);
  for (uint w = 0; w < 8; ++w) {
    const uint q = ((ql[w] >> (4 * h)) & 0x0F0F0F0Fu) | (((qh[w] >> ib) & 0x01010101u) << 4);
    for (uint e = 0; e < 4; ++e) y[4 * w + e] = d * float((q >> (8 * e)) & 0xFF) - mn;
  }
}

template <> inline void decode32<GGML_Q6_K>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 210 * (sb / 8);
  const uint ib = sb % 8, n = ib / 4, q = ib % 4;
  // Two values a 16-bit word (blocks are 210 bytes, so ql and qh are 2-byte aligned).
  device const ushort *ql = (device const ushort *)(b + 64 * n + (q & 1) * 32);
  device const ushort *qh = (device const ushort *)(b + 128 + 32 * n);
  device const char *sc = (device const char *)(b + 192) + 8 * n + 2 * q;
  const float d = rdh(b + 208);
  const uint shift = 2 * q, nib = q < 2 ? 0 : 4;
  for (uint w = 0; w < 16; ++w) {
    const uint lw = ql[w] >> nib, hw = qh[w] >> shift;
    for (uint e = 0; e < 2; ++e) {
      const int v = int(((lw >> (8 * e)) & 0xF) | (((hw >> (8 * e)) & 3) << 4)) - 32;
      y[2 * w + e] = d * float(sc[w / 8]) * float(v);
    }
  }
}

template <> inline void decode32<GGML_IQ4_XS>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 136 * (sb / 8);
  const uint ib = sb % 8;
  const uint sh = rd16(b + 2);
  const int ls = int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
  const float dl = rdh(b) * float(ls - 32);
  device const uchar *qs = b + 8 + 16 * ib;
  for (uint j = 0; j < 16; ++j) {
    y[j] = dl * float(kIQ4NLValues[qs[j] & 0xF]);
    y[j + 16] = dl * float(kIQ4NLValues[qs[j] >> 4]);
  }
}

template <> inline void decode32<GGML_IQ2_XS>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 74 * (sb / 8);
  const uint ib = sb % 8;
  const float d = rdh(b);
  const uchar sc = b[66 + ib];
  const float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f, db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
  for (uint l = 0; l < 4; ++l) {
    const uint q = rd16(b + 2 + 2 * (4 * ib + l));
    const ulong grid = kIQ2XSGrid[q & 511];
    const uint s = signs7(q >> 9);
    const float db = l < 2 ? db0 : db1;
    for (uint j = 0; j < 8; ++j) y[8 * l + j] = db * float(uchar(grid >> (8 * j))) * sgn(s, j);
  }
}

template <> inline void decode32<GGML_IQ2_S>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 82 * (sb / 8);
  const uint ib = sb % 8;
  const float d = rdh(b);
  device const uchar *qs = b + 2 + 4 * ib, *signs = b + 34 + 4 * ib;
  const uint qh = b[66 + ib];
  const uchar sc = b[74 + ib];
  const float db0 = d * (0.5f + float(sc & 0xF)) * 0.25f, db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
  for (uint l = 0; l < 4; ++l) {
    const ulong grid = kIQ2SGrid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
    const float db = l < 2 ? db0 : db1;
    for (uint j = 0; j < 8; ++j) y[8 * l + j] = db * float(uchar(grid >> (8 * j))) * sgn(signs[l], j);
  }
}

template <> inline void decode32<GGML_IQ3_XXS>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 98 * (sb / 8);
  const uint ib = sb % 8;
  const float d = rdh(b);
  device const uchar *qs = b + 2 + 8 * ib, *ss = b + 66 + 4 * ib;
  const uint aux = uint(ss[0]) | uint(ss[1]) << 8 | uint(ss[2]) << 16 | uint(ss[3]) << 24;
  const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
  for (uint l = 0; l < 4; ++l) {
    const uint s = signs7((aux >> (7 * l)) & 127);
    const uint g1 = kIQ3XXSGrid[qs[2 * l]], g2 = kIQ3XXSGrid[qs[2 * l + 1]];
    for (uint j = 0; j < 4; ++j) {
      y[8 * l + j] = db * float(uchar(g1 >> (8 * j))) * sgn(s, j);
      y[8 * l + j + 4] = db * float(uchar(g2 >> (8 * j))) * sgn(s, j + 4);
    }
  }
}

template <> inline void decode32<GGML_IQ3_S>(device const uchar *row, uint sb, thread float *y) {
  device const uchar *b = row + 110 * (sb / 8);
  const uint ib = sb % 8;
  const float d = rdh(b);
  device const uchar *qs = b + 2 + 8 * ib, *signs = b + 74 + 4 * ib;
  const uint h = b[66 + ib];
  const uchar sc = b[106 + ib / 2];
  const float db = d * float(1 + 2 * ((ib & 1) ? (sc >> 4) : (sc & 0xF)));
  for (uint l = 0; l < 4; ++l) {
    const uint g1 = kIQ3SGrid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)];
    const uint g2 = kIQ3SGrid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
    for (uint j = 0; j < 4; ++j) {
      y[8 * l + j] = db * float(uchar(g1 >> (8 * j))) * sgn(signs[l], j);
      y[8 * l + j + 4] = db * float(uchar(g2 >> (8 * j))) * sgn(signs[l], j + 4);
    }
  }
}
