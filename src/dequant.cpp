#include "dequant.hpp"

#include "quant_tables.h"

#include <cstring>
#include <stdexcept>

namespace q4e {

float halfToFloat(uint16_t h) {
  _Float16 f;
  std::memcpy(&f, &h, 2);
  return float(f);
}

float bf16ToFloat(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

namespace {

uint16_t rd16(const uint8_t *p) { return uint16_t(p[0] | (p[1] << 8)); }
float rdh(const uint8_t *p) { return halfToFloat(rd16(p)); }
uint8_t gridByte(uint64_t entry, int j) { return uint8_t(entry >> (8 * j)); }
uint8_t signs7(uint32_t i) { return uint8_t(i | ((__builtin_popcount(i) & 1) << 7)); }

void scaleMinK4(int j, const uint8_t *q, uint8_t &d, uint8_t &m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void blockQ8_0(const uint8_t *b, float *y) {
  const float d = rdh(b);
  for (int j = 0; j < 32; ++j) y[j] = d * float(int8_t(b[2 + j]));
}

void blockQ4_K(const uint8_t *b, float *y) {
  const float d = rdh(b), mn = rdh(b + 2);
  const uint8_t *sc = b + 4, *q = b + 16;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    uint8_t s1, m1, s2, m2;
    scaleMinK4(is, sc, s1, m1);
    scaleMinK4(is + 1, sc, s2, m2);
    const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
    for (int l = 0; l < 32; ++l) *y++ = d1 * float(q[l] & 0xF) - mm1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * float(q[l] >> 4) - mm2;
    q += 32;
    is += 2;
  }
}

void blockQ5_K(const uint8_t *b, float *y) {
  const float d = rdh(b), mn = rdh(b + 2);
  const uint8_t *sc = b + 4, *qh = b + 16, *ql = b + 48;
  int is = 0;
  uint8_t u1 = 1, u2 = 2;
  for (int j = 0; j < 256; j += 64) {
    uint8_t s1, m1, s2, m2;
    scaleMinK4(is, sc, s1, m1);
    scaleMinK4(is + 1, sc, s2, m2);
    const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
    for (int l = 0; l < 32; ++l) *y++ = d1 * float((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - mm1;
    for (int l = 0; l < 32; ++l) *y++ = d2 * float((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - mm2;
    ql += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

void blockQ6_K(const uint8_t *b, float *y) {
  const uint8_t *ql = b, *qh = b + 128;
  const int8_t *sc = reinterpret_cast<const int8_t *>(b + 192);
  const float d = rdh(b + 208);
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[l] = d * float(sc[is]) * float(q1);
      y[l + 32] = d * float(sc[is + 2]) * float(q2);
      y[l + 64] = d * float(sc[is + 4]) * float(q3);
      y[l + 96] = d * float(sc[is + 6]) * float(q4);
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

void blockIQ4_NL(const uint8_t *b, float *y) {
  const float d = rdh(b);
  for (int j = 0; j < 16; ++j) {
    y[j] = d * float(kIQ4NLValues[b[2 + j] & 0xF]);
    y[j + 16] = d * float(kIQ4NLValues[b[2 + j] >> 4]);
  }
}

void blockIQ4_XS(const uint8_t *b, float *y) {
  const float d = rdh(b);
  const uint16_t sh = rd16(b + 2);
  const uint8_t *sl = b + 4, *qs = b + 8;
  for (int ib = 0; ib < 8; ++ib) {
    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    for (int j = 0; j < 16; ++j) {
      y[j] = dl * float(kIQ4NLValues[qs[j] & 0xF]);
      y[j + 16] = dl * float(kIQ4NLValues[qs[j] >> 4]);
    }
    y += 32;
    qs += 16;
  }
}

void blockIQ2_XS(const uint8_t *b, float *y) {
  const float d = rdh(b);
  const uint8_t *qs = b + 2, *scales = b + 66;
  for (int ib = 0; ib < 8; ++ib) {
    const float db[2] = {d * (0.5f + float(scales[ib] & 0xF)) * 0.25f, d * (0.5f + float(scales[ib] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
      const uint16_t q = rd16(qs + 2 * (4 * ib + l));
      const uint64_t grid = kIQ2XSGrid[q & 511];
      const uint8_t s = signs7(q >> 9);
      for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * float(gridByte(grid, j)) * (s & (1 << j) ? -1.f : 1.f);
      y += 8;
    }
  }
}

void blockIQ2_S(const uint8_t *b, float *y) {
  const float d = rdh(b);
  const uint8_t *qs = b + 2, *signs = b + 34, *qh = b + 66, *scales = b + 74;
  for (int ib = 0; ib < 8; ++ib) {
    const float db[2] = {d * (0.5f + float(scales[ib] & 0xF)) * 0.25f, d * (0.5f + float(scales[ib] >> 4)) * 0.25f};
    for (int l = 0; l < 4; ++l) {
      const uint64_t grid = kIQ2SGrid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
      for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * float(gridByte(grid, j)) * (signs[l] & (1 << j) ? -1.f : 1.f);
      y += 8;
    }
    qs += 4;
    signs += 4;
  }
}

void blockIQ3_XXS(const uint8_t *b, float *y) {
  const float d = rdh(b);
  const uint8_t *qs = b + 2, *ss = b + 66;
  for (int ib = 0; ib < 8; ++ib) {
    uint32_t aux;
    std::memcpy(&aux, ss + 4 * ib, 4);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t s = signs7((aux >> (7 * l)) & 127);
      const uint32_t g1 = kIQ3XXSGrid[qs[2 * l]], g2 = kIQ3XXSGrid[qs[2 * l + 1]];
      for (int j = 0; j < 4; ++j) {
        y[j] = db * float(gridByte(g1, j)) * (s & (1 << j) ? -1.f : 1.f);
        y[j + 4] = db * float(gridByte(g2, j)) * (s & (1 << (j + 4)) ? -1.f : 1.f);
      }
      y += 8;
    }
    qs += 8;
  }
}

void blockIQ3_S(const uint8_t *b, float *y) {
  const float d = rdh(b);
  const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
  for (int ib = 0; ib < 8; ib += 2) {
    const float dbs[2] = {d * float(1 + 2 * (scales[ib / 2] & 0xF)), d * float(1 + 2 * (scales[ib / 2] >> 4))};
    for (int half = 0; half < 2; ++half) {
      const float db = dbs[half];
      const uint8_t h = qh[half];
      for (int l = 0; l < 4; ++l) {
        const uint32_t g1 = kIQ3SGrid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)];
        const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
        for (int j = 0; j < 4; ++j) {
          y[j] = db * float(gridByte(g1, j)) * (signs[l] & (1 << j) ? -1.f : 1.f);
          y[j + 4] = db * float(gridByte(g2, j)) * (signs[l] & (1 << (j + 4)) ? -1.f : 1.f);
        }
        y += 8;
      }
      qs += 8;
      signs += 4;
    }
    qh += 2;
  }
}

} // namespace

void dequantize(GgmlType type, const uint8_t *data, uint64_t first, uint64_t count, float *out) {
  const BlockShape s = blockShape(type);
  if (first % s.elements || count % s.elements) throw std::runtime_error("dequantize: not block aligned");
  const uint8_t *b = data + first / s.elements * s.bytes;
  for (uint64_t i = 0; i < count; i += s.elements, b += s.bytes, out += s.elements) {
    switch (type) {
    case GgmlType::F32: std::memcpy(out, b, 4); break;
    case GgmlType::F16: *out = rdh(b); break;
    case GgmlType::BF16: *out = bf16ToFloat(rd16(b)); break;
    case GgmlType::Q8_0: blockQ8_0(b, out); break;
    case GgmlType::Q4_K: blockQ4_K(b, out); break;
    case GgmlType::Q5_K: blockQ5_K(b, out); break;
    case GgmlType::Q6_K: blockQ6_K(b, out); break;
    case GgmlType::IQ4_NL: blockIQ4_NL(b, out); break;
    case GgmlType::IQ4_XS: blockIQ4_XS(b, out); break;
    case GgmlType::IQ2_XS: blockIQ2_XS(b, out); break;
    case GgmlType::IQ2_S: blockIQ2_S(b, out); break;
    case GgmlType::IQ3_XXS: blockIQ3_XXS(b, out); break;
    case GgmlType::IQ3_S: blockIQ3_S(b, out); break;
    }
  }
}

void dequantizeRow(const Tensor &t, uint64_t row, float *out) {
  dequantize(t.type, t.data, row * t.dims[0], t.dims[0], out);
}

} // namespace q4e
