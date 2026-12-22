// Lossless native tile-of-64 plane repacks for routed IQ experts
// (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) and shared experts (Q5_K, Q6_K, IQ4_XS).
//
// Each [K, N, E] tensor (E=1 for 2D shared experts, N % 64 == 0, K % 256 == 0,
// G = K / 32 groups, U = K / 256 super-blocks, T = 64 rows per plane tile):
//   Routed IQ formats (entry-order, exact native GGUF byte size per 256 weights):
//     - IQ2_XS  (17): P0=8 (qs[8]),                P1=1 (sc),     Meta=2 (d)            ->  74 B/256
//     - IQ2_S   (22): P0=8 (interleaved qs,signs), P1=2 (qh, sc), Meta=2 (d)            ->  82 B/256
//     - IQ3_XXS (18): P0=8 (qs[8]),                P1=4 (aux[4]), Meta=2 (d)            ->  98 B/256
//     - IQ3_S   (21): P0=12 (qs[8], signs[4]),     P1=1 (qh),     Meta=6 (d, scales[4]) -> 110 B/256
//   Shared dense formats (chunk-order, lane c holds elements 4c..4c+3 and 16+4c..16+4c+3):
//     - Q5_K    (13): P0=16 (lo4 pairs),       P1=4 (5th bit), Meta=16 (d,dmin,sc)  -> 176 B/256
//     - Q6_K    (14): P0=16 (lo4 pairs),       P1=8 (hi2),     Meta=20 (sc[16],d,0) -> 212 B/256
//     - IQ4_XS  (23): P0=16 (4b idx bytes),    P1=0,           Meta=8 (d,sh,sl)     -> 136 B/256
//
// Plane layout (contiguous per 64-row tile, sequential in K group):
//   p0:   [E][N / 64][G][64][P0]
//   p1:   [E][N / 64][G][64][P1]   (empty when P1 == 0)
//   meta: [E][N / 64][U][64][Meta]
#pragma once

#include "gguf.hpp"
#ifdef __OBJC__
#include "gpu.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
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
    case GgmlType::Q5_K:    return {16, 4, 16};
    case GgmlType::Q6_K:    return {16, 8, 20};
    case GgmlType::IQ4_XS:  return {16, 0, 8};
    default:                return {0, 0, 0};
  }
}

#ifdef __OBJC__
inline MoeNativePlanes allocMoeNativePlanes(Gpu &gpu, const Tensor &t) {
  MoeNativePlanes out{};
  const bool routed = isMoeNativeType(t.type) && t.dims.size() == 3;
  const bool shared = isMoeSharedType(t.type) && t.dims.size() == 2;
  if ((!routed && !shared) || (t.dims[0] % 256) != 0 || (t.dims[1] % 64) != 0)
    return out;
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
  const uint32_t E = routed ? uint32_t(t.dims[2]) : 1u;
  const uint32_t G = K / 32, U = K / 256;
  const MoePlaneSpec sp = moePlaneSpec(t.type);
  const uint64_t p0Bytes = uint64_t(E) * N * G * sp.p0Bytes;
  const uint64_t p1Bytes = uint64_t(E) * N * G * sp.p1Bytes;
  const uint64_t metaBytes = uint64_t(E) * N * U * sp.metaBytes;
  auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
  const uint64_t p1Off = align256(p0Bytes);
  const uint64_t metaOff = align256(p1Off + p1Bytes);
  BufView buf = gpu.alloc(metaOff + metaBytes, (t.name + ".m2d").c_str());
  out.p0 = {buf.buffer, buf.offset, buf.host};
  out.p1 = sp.p1Bytes ? BufView{buf.buffer, buf.offset + p1Off, buf.host + p1Off} : out.p0;
  out.meta = {buf.buffer, buf.offset + metaOff, buf.host + metaOff};
  out.type = uint32_t(t.type);
  out.K = K;
  out.N = N;
  return out;
}
#endif

// Element index within a 32-group for chunk c (0..3), position k (0..7):
// k=0..3 -> 4c..4c+3; k=4..7 -> 16+4c..16+4c+3.
inline constexpr uint32_t moeChunkElem(uint32_t c, uint32_t k) {
  return (k < 4u) ? (4u * c + k) : (16u + 4u * c + (k - 4u));
}

inline void repackMoeNativeRange(const Tensor &t, uint8_t *p0Base, uint8_t *p1Base, uint8_t *metaBase,
                                 uint32_t eBegin, uint32_t eEnd) {
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
  const uint32_t G = K / 32, U = K / 256, tilesPerExp = N / 64;
  const uint64_t rowBytes = t.rowBytes(), expertBytes = rowBytes * N;
  const MoePlaneSpec sp = moePlaneSpec(t.type);
  const uint32_t ty = uint32_t(t.type);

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
          } else if (ty == 13u) { // Q5_K: 176 B = d[2], dmin[2], sc[12], qh[32], qs[128]
            const uint8_t *b = row + 176ull * u;
            std::memcpy(md, b, 16);
            const uint8_t *qh = b + 16;
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              const uint8_t *qs = b + 48 + (j >> 1) * 32;
              const uint32_t nibShift = 4u * (j & 1u);
              auto *w0 = reinterpret_cast<uint32_t *>(p0Tile + gr * 16);
              uint8_t *w1 = p1Tile + gr * 4;
              for (uint32_t c = 0; c < 4; ++c) {
                uint32_t word = 0;
                uint8_t hb = 0;
                for (uint32_t p = 0; p < 4; ++p) {
                  const uint32_t e0 = moeChunkElem(c, 2 * p), e1 = moeChunkElem(c, 2 * p + 1);
                  const uint32_t q0 = (qs[e0] >> nibShift) & 0xFu;
                  const uint32_t q1 = (qs[e1] >> nibShift) & 0xFu;
                  word |= (q0 << (4 * p)) | (q1 << (16 + 4 * p));
                  hb |= uint8_t((((qh[e0] >> j) & 1u) << (2 * p)) | (((qh[e1] >> j) & 1u) << (2 * p + 1)));
                }
                w0[c] = word;
                w1[c] = hb;
              }
            }
          } else if (ty == 14u) { // Q6_K: 210 B = ql[128], qh[64], sc[16], d[2]
            const uint8_t *b = row + 210ull * u;
            std::memcpy(md, b + 192, 16);
            md[16] = b[208];
            md[17] = b[209];
            md[18] = 0;
            md[19] = 0;
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              const uint32_t hb = j >> 2, qtr = j & 3u;
              const uint8_t *ql = b + 64 * hb + 32 * (qtr & 1u);
              const uint8_t *qh = b + 128 + 32 * hb;
              const uint32_t lShift = 4u * (qtr >> 1), hShift = 2u * qtr;
              auto *w0 = reinterpret_cast<uint32_t *>(p0Tile + gr * 16);
              auto *w1 = reinterpret_cast<uint16_t *>(p1Tile + gr * 8);
              for (uint32_t c = 0; c < 4; ++c) {
                uint32_t word = 0;
                uint16_t hw = 0;
                for (uint32_t p = 0; p < 4; ++p) {
                  const uint32_t e0 = moeChunkElem(c, 2 * p), e1 = moeChunkElem(c, 2 * p + 1);
                  const uint32_t l0 = (ql[e0] >> lShift) & 0xFu;
                  const uint32_t l1 = (ql[e1] >> lShift) & 0xFu;
                  const uint32_t h0 = (qh[e0] >> hShift) & 3u;
                  const uint32_t h1 = (qh[e1] >> hShift) & 3u;
                  word |= (l0 << (4 * p)) | (l1 << (16 + 4 * p));
                  hw |= uint16_t((h0 << (4 * p)) | (h1 << (4 * p + 2)));
                }
                w0[c] = word;
                w1[c] = hw;
              }
            }
          } else { // IQ4_XS (23): 136 B = d[2], sh[2], sl[4], qs[128]
            const uint8_t *b = row + 136ull * u;
            std::memcpy(md, b, 8);
            for (uint32_t j = 0; j < 8; ++j) {
              const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
              const uint8_t *qs = b + 8 + 16 * j;
              uint8_t *w0 = p0Tile + gr * 16;
              auto getIdx = [qs](uint32_t e) -> uint8_t {
                return (e < 16u) ? uint8_t(qs[e] & 0xFu) : uint8_t(qs[e - 16u] >> 4);
              };
              for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < 4; ++p) {
                  const uint32_t e0 = moeChunkElem(c, 2 * p), e1 = moeChunkElem(c, 2 * p + 1);
                  w0[4 * c + p] = uint8_t(getIdx(e0) | (getIdx(e1) << 4));
                }
              }
            }
          }
        }
      }
    }
  }
}

#ifdef __OBJC__
inline void repackMoeNativeRange(const Tensor &t, MoeNativePlanes &out, uint32_t eBegin, uint32_t eEnd) {
  repackMoeNativeRange(t, out.p0.host, out.p1.host, out.meta.host, eBegin, eEnd);
}

struct MoeNativeRepackJob {
  const Tensor *t;
  MoeNativePlanes *out;
  uint32_t eBegin, eEnd;
};

inline void repackMoeNativeJobsParallel(const std::vector<MoeNativeRepackJob> &jobs) {
  if (jobs.empty()) return;
  const uint32_t nThreads = std::max(1u, std::min<uint32_t>(uint32_t(jobs.size()), std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  pool.reserve(nThreads);
  for (uint32_t ti = 0; ti < nThreads; ++ti) {
    pool.emplace_back([&, ti]() {
      for (size_t i = ti; i < jobs.size(); i += nThreads)
        repackMoeNativeRange(*jobs[i].t, *jobs[i].out, jobs[i].eBegin, jobs[i].eEnd);
    });
  }
  for (auto &th : pool) th.join();
}
#endif

} // namespace q4e
