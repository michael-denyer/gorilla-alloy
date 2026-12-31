// Lossless native tile-of-64 plane repacks for routed IQ experts (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S). The shared experts'
// planes (Q5_K, Q6_K, IQ4_XS) are those of dense_m2d_pack.hpp.
//
// Each [K, N, E] tensor (E=1 for 2D shared experts, N % 64 == 0, K % 256 == 0,
// G = K / 32 groups, U = K / 256 super-blocks, T = 64 rows per plane tile):
//   Routed IQ formats (entry-order, exact native GGUF byte size per 256 weights):
//     - IQ2_XS  (17): P0=8 (qs[8]),                P1=1 (sc),     Meta=2 (d)            ->  74 B/256
//     - IQ2_S   (22): P0=8 (interleaved qs,signs), P1=2 (qh, sc), Meta=2 (d)            ->  82 B/256
//     - IQ3_XXS (18): P0=8 (qs[8]),                P1=4 (aux[4]), Meta=2 (d)            ->  98 B/256
//     - IQ3_S   (21): P0=12 (qs[8], signs[4]),     P1=1 (qh),     Meta=6 (d, scales[4]) -> 110 B/256
//
// Plane layout (contiguous per 64-row tile, sequential in K group):
//   p0:   [E][N / 64][G][64][P0]
//   p1:   [E][N / 64][G][64][P1]   (empty when P1 == 0)
//   meta: [E][N / 64][U][64][Meta]
#pragma once

#include "dense_m2d_pack.hpp"
#include "gguf.hpp"
#ifdef __OBJC__
#include "gpu.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace q4e {

#ifdef __OBJC__
struct MoeNativePlanes {
  BufView p0;
  BufView p1;
  BufView meta;
  uint32_t type = 0; // 17,18,21,22 (routed) or 13,14,23 (shared)
  uint32_t K = 0, N = 0;
  explicit operator bool() const { return p0.buffer != nil; }
};
#endif

struct MoePlaneSpec {
  uint32_t p0Bytes;
  uint32_t p1Bytes;
  uint32_t metaBytes;
};

inline bool isMoeNativeType(GgmlType t) {
  return t == GgmlType::IQ2_XS || t == GgmlType::IQ2_S || t == GgmlType::IQ3_XXS || t == GgmlType::IQ3_S;
}

inline bool isMoeSharedType(GgmlType t) {
  return t == GgmlType::Q5_K || t == GgmlType::Q6_K || t == GgmlType::IQ4_XS;
}

inline MoePlaneSpec moePlaneSpec(GgmlType t) {
  switch (t) {
    case GgmlType::IQ2_XS:  return {8, 1, 2};
    case GgmlType::IQ2_S:   return {8, 2, 2};
    case GgmlType::IQ3_XXS: return {8, 4, 2};
    case GgmlType::IQ3_S:   return {12, 1, 6};
    default: {
      const DenseM2dLayout dense = denseM2dLayout(uint32_t(t));
      return {dense.p0Bytes, dense.p1Bytes, dense.metaBytes};
    }
  }
}

inline PlaneShape moeM2dShape(const Tensor &t) {
  const uint64_t rows = t.dims[1] * (t.dims.size() == 3 ? t.dims[2] : 1);
  const MoePlaneSpec sp = moePlaneSpec(t.type);
  const auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
  PlaneShape s;
  s.p1Off = align256(rows * (t.dims[0] / 32) * sp.p0Bytes);
  s.metaOff = align256(s.p1Off + rows * (t.dims[0] / 32) * sp.p1Bytes);
  s.bytes = s.metaOff + rows * (t.dims[0] / 256) * sp.metaBytes;
  return s;
}

inline void repackMoeNativeRange(const Tensor &t, uint8_t *p0Base, uint8_t *p1Base, uint8_t *metaBase,
                                 uint32_t eBegin, uint32_t eEnd) {
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
  const uint32_t G = K / 32, U = K / 256, tilesPerExp = N / 64;
  const uint64_t rowBytes = t.rowBytes(), expertBytes = rowBytes * N;
  const MoePlaneSpec sp = moePlaneSpec(t.type);
  const uint32_t ty = uint32_t(t.type);
  if (isMoeSharedType(t.type)) {
    denseM2dPackTileRange(ty, t.data, p0Base, p1Base, metaBase, K, rowBytes, eBegin * tilesPerExp, eEnd * tilesPerExp);
    return;
  }

  for (uint32_t e = eBegin; e < eEnd; ++e) {
    const uint8_t *expSrc = t.data + uint64_t(e) * expertBytes;
    for (uint32_t pt = 0; pt < tilesPerExp; ++pt) {
      const uint64_t tileIdx = uint64_t(e) * tilesPerExp + pt;
      uint8_t *p0Tile = p0Base + tileIdx * G * 64ull * sp.p0Bytes;
      uint8_t *p1Tile = sp.p1Bytes ? (p1Base + tileIdx * G * 64ull * sp.p1Bytes) : nullptr;
      uint8_t *metaTile = metaBase + tileIdx * U * 64ull * sp.metaBytes;
      for (uint32_t lr = 0; lr < 64; ++lr) {
        const uint8_t *row = expSrc + uint64_t(pt * 64 + lr) * rowBytes;
        for (uint32_t u = 0; u < U; ++u) {
          uint8_t *md = metaTile + (uint64_t(u) * 64 + lr) * sp.metaBytes;
          if (ty == 17u) { // IQ2_XS: 74 B = d[2], qs[64], scales[8]
            const uint8_t *b = row + 74ull * u;
            std::memcpy(md, b, 2);
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              std::memcpy(p0Tile + gr * 8, b + 2 + 8 * j, 8);
              p1Tile[gr] = b[66 + j];
            }
          } else if (ty == 22u) { // IQ2_S: 82 B = d[2], qs[32], signs[32], qh[8], scales[8]
            const uint8_t *b = row + 82ull * u;
            std::memcpy(md, b, 2);
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              uint8_t *d0 = p0Tile + gr * 8;
              const uint8_t *qs = b + 2 + 4 * j;
              const uint8_t *sg = b + 34 + 4 * j;
              for (uint32_t l = 0; l < 4; ++l) {
                d0[2 * l + 0] = qs[l];
                d0[2 * l + 1] = sg[l];
              }
              uint8_t *d1 = p1Tile + gr * 2;
              d1[0] = b[66 + j];
              d1[1] = b[74 + j];
            }
          } else if (ty == 18u) { // IQ3_XXS: 98 B = d[2], qs[64], aux[32]
            const uint8_t *b = row + 98ull * u;
            std::memcpy(md, b, 2);
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              std::memcpy(p0Tile + gr * 8, b + 2 + 8 * j, 8);
              std::memcpy(p1Tile + gr * 4, b + 66 + 4 * j, 4);
            }
          } else if (ty == 21u) { // IQ3_S: 110 B = d[2], qs[64], qh[8], signs[32], scales[4]
            const uint8_t *b = row + 110ull * u;
            std::memcpy(md, b, 2);
            std::memcpy(md + 2, b + 106, 4);
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              uint8_t *d0 = p0Tile + gr * 12;
              std::memcpy(d0, b + 2 + 8 * j, 8);
              std::memcpy(d0 + 8, b + 74 + 4 * j, 4);
              p1Tile[gr] = b[66 + j];
            }
          }
        }
      }
    }
  }
}

} // namespace q4e
