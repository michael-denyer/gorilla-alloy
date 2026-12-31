// Lossless plane-of-64 weight packing for Metal 4 matmul2d(16, 32, 16) dense kernels.
//
// Each [N, K] tensor (N % 64 == 0, K % 256 == 0, G = K / 32) is stored in a single
// contiguous buffer [plane0 | plane1 | meta] in 64-row tiles:
//   plane0: [N / 64][G][64][P0]
//   plane1: [N / 64][G][64][P1]           (omitted when P1 == 0)
//   meta:   [N / 64][G / MG][64][MetaB]   (omitted when MetaB == 0)
//
// Inside each 32-element group, elements are ordered into 4 lane-owned chunks c = 0..3,
// where chunk c holds pairs p = 0..3:
//   p = 0: (4c + 0, 4c + 1),  p = 1: (4c + 2, 4c + 3)
//   p = 2: (16 + 4c + 0, 16 + 4c + 1),  p = 3: (16 + 4c + 2, 16 + 4c + 3)
// matching matmul2d(16, 32, 16) right-operand cooperative tensor lane ownership on Apple10+.
#pragma once

#include "types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4e {

struct DenseM2dLayout {
  uint32_t p0Bytes = 0;
  uint32_t p1Bytes = 0;
  uint32_t metaBytes = 0;
  uint32_t metaGroups = 1;
};

inline DenseM2dLayout denseM2dLayout(uint32_t type) {
  switch (type) {
    case GGML_Q8_0:   return {32, 0, 2, 1};
    case GGML_IQ4_XS: return {16, 0, 8, 8};
    case GGML_Q5_K:   return {16, 4, 16, 8};
    case GGML_Q6_K:   return {16, 8, 20, 8};
    case GGML_BF16:   return {64, 0, 0, 1};
    default:          return {};
  }
}

inline uint64_t alignUp16(uint64_t x) { return (x + 15u) & ~uint64_t(15u); }

// A repacked matrix's size, and where its second plane and its metadata start.
struct PlaneShape {
  uint64_t bytes = 0, p1Off = 0, metaOff = 0;
};

inline PlaneShape denseM2dShape(uint32_t type, uint32_t K, uint32_t N) {
  const DenseM2dLayout L = denseM2dLayout(type);
  const uint64_t groups = uint64_t(N) * (K / 32);
  PlaneShape s{groups * L.p0Bytes};
  if (L.p1Bytes) {
    s.p1Off = alignUp16(s.bytes);
    s.bytes = s.p1Off + groups * L.p1Bytes;
  }
  if (L.metaBytes) {
    s.metaOff = alignUp16(s.bytes);
    s.bytes = s.metaOff + groups / L.metaGroups * L.metaBytes;
  }
  return s;
}

inline bool denseM2dSupported(uint32_t type, uint32_t K, uint32_t N) {
  const DenseM2dLayout L = denseM2dLayout(type);
  return L.p0Bytes != 0 && (N % 64 == 0) && (K % 256 == 0);
}

inline bool hasDensePairKernel(uint32_t t0, uint32_t t1) {
  return (t0 == GGML_Q5_K && t1 == GGML_Q8_0) || (t0 == GGML_IQ4_XS && t1 == GGML_Q8_0);
}

inline bool hasDenseTripleKernel(uint32_t t0, uint32_t t1, uint32_t t2) {
  return (t0 == GGML_Q5_K && t1 == GGML_Q6_K && t2 == GGML_Q8_0) ||
         (t0 == GGML_IQ4_XS && t1 == GGML_Q6_K && t2 == GGML_Q8_0) ||
         (t0 == GGML_IQ4_XS && t1 == GGML_Q5_K && t2 == GGML_Q6_K) ||
         (t0 == GGML_IQ4_XS && t1 == GGML_Q6_K && t2 == GGML_Q6_K);
}

inline void denseM2dPackTileRange(uint32_t type, const uint8_t *src, uint8_t *plane0, uint8_t *plane1, uint8_t *meta,
                                  uint32_t K, uint64_t rowBytes, uint32_t tBegin, uint32_t tEnd) {
  const uint32_t G = K / 32;
  const uint32_t S = G / 8;

  if (type == GGML_Q8_0) {
    for (uint32_t pt = tBegin; pt < tEnd; ++pt) {
      for (uint32_t pr = 0; pr < 64; ++pr) {
        const uint8_t *row = src + uint64_t(pt * 64 + pr) * rowBytes;
        for (uint32_t g = 0; g < G; ++g) {
          const uint8_t *b = row + uint64_t(g) * 34;
          const uint64_t idx = (uint64_t(pt) * G + g) * 64 + pr;
          std::memcpy(meta + idx * 2, b, 2);
          uint8_t *out = plane0 + idx * 32;
          const uint8_t *qs = b + 2;
          for (uint32_t c = 0; c < 4; ++c) {
            std::memcpy(out + 8 * c + 0, qs + 4 * c, 4);
            std::memcpy(out + 8 * c + 4, qs + 16 + 4 * c, 4);
          }
        }
      }
    }
    return;
  }

  if (type == GGML_IQ4_XS) {
    for (uint32_t pt = tBegin; pt < tEnd; ++pt) {
      for (uint32_t pr = 0; pr < 64; ++pr) {
        const uint8_t *row = src + uint64_t(pt * 64 + pr) * rowBytes;
        for (uint32_t sb = 0; sb < S; ++sb) {
          const uint8_t *b = row + uint64_t(sb) * 136;
          std::memcpy(meta + ((uint64_t(pt) * S + sb) * 64 + pr) * 8, b, 8);
          for (uint32_t jg = 0; jg < 8; ++jg) {
            const uint8_t *qs = b + 8 + 16 * jg;
            uint8_t *out = plane0 + ((uint64_t(pt) * G + sb * 8 + jg) * 64 + pr) * 16;
            for (uint32_t c = 0; c < 4; ++c) {
              out[4 * c + 0] = uint8_t((qs[4 * c + 0] & 0xFu) | ((qs[4 * c + 1] & 0xFu) << 4));
              out[4 * c + 1] = uint8_t((qs[4 * c + 2] & 0xFu) | ((qs[4 * c + 3] & 0xFu) << 4));
              out[4 * c + 2] = uint8_t((qs[4 * c + 0] >> 4) | ((qs[4 * c + 1] >> 4) << 4));
              out[4 * c + 3] = uint8_t((qs[4 * c + 2] >> 4) | ((qs[4 * c + 3] >> 4) << 4));
            }
          }
        }
      }
    }
    return;
  }

  if (type == GGML_Q5_K) {
    for (uint32_t pt = tBegin; pt < tEnd; ++pt) {
      for (uint32_t pr = 0; pr < 64; ++pr) {
        const uint8_t *row = src + uint64_t(pt * 64 + pr) * rowBytes;
        for (uint32_t sb = 0; sb < S; ++sb) {
          const uint8_t *b = row + uint64_t(sb) * 176;
          std::memcpy(meta + ((uint64_t(pt) * S + sb) * 64 + pr) * 16, b, 16);
          const uint8_t *qh = b + 16;
          for (uint32_t jg = 0; jg < 8; ++jg) {
            const uint8_t *ql = b + 48 + 32 * (jg >> 1);
            const uint32_t hi = jg & 1u;
            const uint64_t gidx = (uint64_t(pt) * G + sb * 8 + jg) * 64 + pr;
            auto *out0 = reinterpret_cast<uint32_t *>(plane0 + gidx * 16);
            uint8_t *out1 = plane1 + gidx * 4;
            for (uint32_t c = 0; c < 4; ++c) {
              uint32_t w0 = 0;
              uint8_t b1 = 0;
              for (uint32_t p = 0; p < 4; ++p) {
                const uint32_t e0 = (p >= 2 ? 16u : 0u) + 4u * c + 2u * (p & 1u);
                const uint32_t e1 = e0 + 1u;
                const uint32_t l0 = hi ? (ql[e0] >> 4) : (ql[e0] & 0xFu);
                const uint32_t l1 = hi ? (ql[e1] >> 4) : (ql[e1] & 0xFu);
                w0 |= (l0 << (4u * p)) | (l1 << (16u + 4u * p));
                const uint32_t h0 = (qh[e0] >> jg) & 1u;
                const uint32_t h1 = (qh[e1] >> jg) & 1u;
                b1 |= uint8_t((h0 << (2u * p)) | (h1 << (2u * p + 1u)));
              }
              out0[c] = w0;
              out1[c] = b1;
            }
          }
        }
      }
    }
    return;
  }

  if (type == GGML_Q6_K) {
    for (uint32_t pt = tBegin; pt < tEnd; ++pt) {
      for (uint32_t pr = 0; pr < 64; ++pr) {
        const uint8_t *row = src + uint64_t(pt * 64 + pr) * rowBytes;
        for (uint32_t sb = 0; sb < S; ++sb) {
          const uint8_t *b = row + uint64_t(sb) * 210;
          uint8_t *mdst = meta + ((uint64_t(pt) * S + sb) * 64 + pr) * 20;
          std::memcpy(mdst, b + 192, 16);
          std::memcpy(mdst + 16, b + 208, 2);
          mdst[18] = 0;
          mdst[19] = 0;
          for (uint32_t jg = 0; jg < 8; ++jg) {
            const uint32_t n = jg >> 2, q = jg & 3u;
            const uint8_t *ql = b + 64 * n + (q & 1u) * 32;
            const uint8_t *qh = b + 128 + 32 * n;
            const uint32_t nib = q < 2 ? 0u : 4u;
            const uint32_t hshift = 2u * q;
            const uint64_t gidx = (uint64_t(pt) * G + sb * 8 + jg) * 64 + pr;
            auto *out0 = reinterpret_cast<uint32_t *>(plane0 + gidx * 16);
            auto *out1 = reinterpret_cast<uint16_t *>(plane1 + gidx * 8);
            for (uint32_t c = 0; c < 4; ++c) {
              uint32_t w0 = 0;
              uint16_t w1 = 0;
              for (uint32_t p = 0; p < 4; ++p) {
                const uint32_t e0 = (p >= 2 ? 16u : 0u) + 4u * c + 2u * (p & 1u);
                const uint32_t e1 = e0 + 1u;
                const uint32_t q0 = ((ql[e0] >> nib) & 0xFu) | ((qh[e0] >> hshift) & 3u) << 4;
                const uint32_t q1 = ((ql[e1] >> nib) & 0xFu) | ((qh[e1] >> hshift) & 3u) << 4;
                w0 |= (q0 >> 2) << (4u * p) | (q1 >> 2) << (16u + 4u * p);
                w1 |= uint16_t((q0 & 3u) << (4u * p) | (q1 & 3u) << (4u * p + 2u));
              }
              out0[c] = w0;
              out1[c] = w1;
            }
          }
        }
      }
    }
    return;
  }

  if (type == GGML_BF16) {
    for (uint32_t pt = tBegin; pt < tEnd; ++pt) {
      for (uint32_t pr = 0; pr < 64; ++pr) {
        const uint8_t *row = src + uint64_t(pt * 64 + pr) * rowBytes;
        for (uint32_t g = 0; g < G; ++g) {
          const uint8_t *b = row + uint64_t(g) * 64;
          uint8_t *out = plane0 + ((uint64_t(pt) * G + g) * 64 + pr) * 64;
          for (uint32_t c = 0; c < 4; ++c) {
            std::memcpy(out + 16 * c + 0, b + 8 * c, 8);
            std::memcpy(out + 16 * c + 8, b + 32 + 8 * c, 8);
          }
        }
      }
    }
  }
}

// For rows of Q6_K blocks: a bound on the length of what their codes' upper 4 bits leave out (kernels/dense_m2d.metal,
// "The output head"). Decoding both weights to binary16 matches the GPU's half operands (including subnormal scales);
// the second term covers the float32 dot-product accumulation rounding of both products with x.
inline void q6UpperErrorNorms(const uint8_t *src, uint64_t rowBytes, uint32_t begin, uint32_t end, float *norms) {
  for (uint32_t r = begin; r < end; ++r) {
    double error = 0, length = 0;
    for (const uint8_t *b = src + r * rowBytes, *last = b + rowBytes; b < last; b += 210) {
      _Float16 d;
      std::memcpy(&d, b + 208, 2);
      for (uint32_t s = 0; s < 16; ++s) {
        const uint8_t *lo = b + 64 * (s >> 3) + 32 * ((s >> 1) & 1u) + 16 * (s & 1u);
        const uint8_t *hi = b + 128 + 32 * (s >> 3) + 16 * (s & 1u);
        const uint32_t quarter = (s >> 1) & 3u;
        const float step = float(d) * float(int8_t(b[192 + s]));
        for (uint32_t i = 0; i < 16; ++i) {
          const uint32_t code = ((lo[i] >> (quarter & 2u ? 4 : 0)) & 15u) | ((hi[i] >> (2 * quarter)) & 3u) << 4;
          const _Float16 w16 = static_cast<_Float16>((float(code) - 32.0f) * step);
          const _Float16 u16 = static_cast<_Float16>((float(code & ~3u) - 30.5f) * step);
          const double diff = double(w16) - double(u16), wf = double(w16), uf = double(u16);
          error += diff * diff;
          length += wf * wf + uf * uf;
        }
      }
    }
    norms[r] = float(1.0001 * (std::sqrt(error) + std::sqrt(length) / 2048));
  }
}

} // namespace q4e
