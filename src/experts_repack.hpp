// Lossless repacks for routed IQ expert tensors (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S):
//   - IQ3_S (21): direct-code Q4 (134 B/256), nibble = (sign << 3) | mag_idx
//       IQ3_S:   mag = {1, 3, 5, 7, 9, 11, 13, 15}
//   - IQ3_XXS (18): verbatim IQ3_XXS_98 (98 B/256, -26.9% vs Q4, no sc buffer)
//       96 B/blk: qs[64] + aux[32] (7 sign bits + parity + 4-bit scale), half d[E][N][blkPerRow].
//   - IQ2_S / IQ2_XS (canonical 22): IQ2_B216S (98 B/256, -29% vs Q4, no sc buffer)
//       map {-43, -25, -8, +8, +25, +43} -> 0..5, pack 8 weights/lane SoA into 96 B/blk:
//       p0[l] = v0 + 6*v1 + 36*v2, p1[l] = v3 + 6*v4 + 36*v5,
//       p2[l] = (v6 + 6*v7) | (s2 << 6)  (s2 = 2 bits of sc[ib] for lane l&3)
//       separate half d[E][N][blkPerRow].
#pragma once

#include "gguf.hpp"
#include "gpu.hpp"
#include "quant_tables.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace q4e {

struct ExpertQ4 {
  BufView q4; // IQ3_S: [E][N][K/2] Q4 bytes; IQ3_XXS/IQ2: [E][N][blkPerRow*96] bytes
  BufView sc; // IQ3_S: [E][N][K/256] uint32; IQ3_XXS/IQ2: empty (scale packed in body)
  BufView d;  // [E][N][K/256] half
  uint32_t type = 0; // canonical: 21=IQ3_S (Q4), 18=IQ3_XXS_98, 22=IQ2_B216S (covers IQ2_S & IQ2_XS)
  uint32_t K = 0, N = 0;
  explicit operator bool() const { return q4.buffer != nil; }
};

inline bool isRepackableExpertType(GgmlType t) {
  return t == GgmlType::IQ2_XS || t == GgmlType::IQ2_S || t == GgmlType::IQ3_XXS || t == GgmlType::IQ3_S;
}

inline uint8_t q4IdxIQ3S(uint8_t v) { return uint8_t((v - 1u) >> 1); }
inline uint8_t q4IdxIQ3XXS(uint8_t v) { return v == 62 ? 7u : uint8_t((v - 4u) >> 3); }
inline uint8_t b216DigitIQ2(uint8_t mag, uint8_t sign) {
  const uint8_t m = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
  return sign ? uint8_t(2u - m) : uint8_t(3u + m);
}

inline ExpertQ4 allocExpertQ4(Gpu &gpu, const Tensor &t) {
  ExpertQ4 out{};
  if (!isRepackableExpertType(t.type) || t.dims.size() != 3 || (t.dims[0] % 256) != 0) return out;
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]), E = uint32_t(t.dims[2]);
  const uint32_t blkPerRow = K / 256;
  const bool is98 = (t.type == GgmlType::IQ2_S || t.type == GgmlType::IQ2_XS || t.type == GgmlType::IQ3_XXS);
  const bool isIQ2 = (t.type == GgmlType::IQ2_S || t.type == GgmlType::IQ2_XS);
  const uint64_t q4Bytes = uint64_t(E) * N * blkPerRow * (is98 ? 96ull : 128ull);
  const uint64_t scBytes = is98 ? 0ull : (uint64_t(E) * N * blkPerRow * 4ull);
  const uint64_t dBytes = uint64_t(E) * N * blkPerRow * 2ull;
  auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
  const uint64_t scOff = align256(q4Bytes);
  const uint64_t dOff = align256(scOff + scBytes);
  BufView buf = gpu.alloc(dOff + dBytes, (t.name + (is98 ? (isIQ2 ? ".b216s" : ".xxs98") : ".q4")).c_str());
  out.q4 = {buf.buffer, buf.offset, buf.host};
  out.sc = is98 ? BufView{} : BufView{buf.buffer, buf.offset + scOff, buf.host + scOff};
  out.d = {buf.buffer, buf.offset + dOff, buf.host + dOff};
  out.type = isIQ2 ? 22u : uint32_t(t.type);
  out.K = K;
  out.N = N;
  return out;
}

inline void repackExpertQ4Range(const Tensor &t, ExpertQ4 &out, uint32_t eBegin, uint32_t eEnd) {
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
  const uint64_t rowBytes = t.rowBytes(), expertBytes = rowBytes * N;
  const uint32_t blkPerRow = K / 256;
  const uint32_t ty = uint32_t(t.type);
  uint8_t *q4p = out.q4.host;
  uint8_t *scp = out.sc.host;
  uint16_t *dp = reinterpret_cast<uint16_t *>(out.d.host);

  const uint64_t qBlk = (ty == 21u) ? 128ull : 96ull;
  for (uint32_t e = eBegin; e < eEnd; ++e) {
    for (uint32_t r = 0; r < N; ++r) {
      const uint8_t *row = t.data + uint64_t(e) * expertBytes + uint64_t(r) * rowBytes;
      const uint64_t rowIdx = uint64_t(e) * N + r;
      uint8_t *qRow = q4p + rowIdx * blkPerRow * qBlk;
      for (uint32_t kb = 0; kb < blkPerRow; ++kb) {
        const uint64_t blkIdx = rowIdx * blkPerRow + kb;
        uint8_t *qd = qRow + kb * qBlk;
        if (ty == 21u) { // IQ3_S
          const uint8_t *b = row + 110 * kb;
          dp[blkIdx] = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
          std::memcpy(scp + blkIdx * 4, b + 106, 4);
          for (uint32_t ib = 0; ib < 8; ++ib) {
            const uint8_t *qs = b + 2 + 8 * ib, *signs = b + 74 + 4 * ib;
            const uint32_t h = b[66 + ib];
            uint8_t vals[32];
            for (uint32_t l = 0; l < 4; ++l) {
              const uint32_t g1 = kIQ3SGrid[qs[2 * l] | ((h << (8 - 2 * l)) & 256u)];
              const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256u)];
              const uint32_t s = signs[l];
              for (uint32_t j = 0; j < 4; ++j) {
                vals[8 * l + j] = q4IdxIQ3S(uint8_t(g1 >> (8 * j))) | uint8_t(((s >> j) & 1u) << 3);
                vals[8 * l + j + 4] = q4IdxIQ3S(uint8_t(g2 >> (8 * j))) | uint8_t(((s >> (j + 4)) & 1u) << 3);
              }
            }
            for (uint32_t j = 0; j < 16; ++j) qd[ib * 16 + j] = uint8_t(vals[2 * j] | (vals[2 * j + 1] << 4));
          }
        } else if (ty == 18u) { // IQ3_XXS -> verbatim IQ3_XXS_98 (98 B/256)
          const uint8_t *b = row + 98 * kb;
          dp[blkIdx] = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
          std::memcpy(qd, b + 2, 96);
        } else if (ty == 22u) { // IQ2_S -> IQ2_B216S (98 B/256)
          const uint8_t *b = row + 82 * kb;
          dp[blkIdx] = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
          const uint8_t *scb = b + 74;
          for (uint32_t ib = 0; ib < 8; ++ib) {
            const uint32_t qh = b[66 + ib];
            for (uint32_t l = 0; l < 4; ++l) {
              const uint32_t lane = ib * 4 + l;
              const uint64_t g = kIQ2SGrid[b[2 + lane] | ((qh << (8 - 2 * l)) & 0x300u)];
              const uint32_t s = b[34 + lane];
              uint8_t v[8];
              for (uint32_t j = 0; j < 8; ++j)
                v[j] = b216DigitIQ2(uint8_t(g >> (8 * j)), uint8_t((s >> j) & 1u));
              const uint8_t s2 = (scb[ib] >> (l * 2)) & 3u;
              qd[lane] = uint8_t(v[0] + 6 * v[1] + 36 * v[2]);
              qd[32 + lane] = uint8_t(v[3] + 6 * v[4] + 36 * v[5]);
              qd[64 + lane] = uint8_t((v[6] + 6 * v[7]) | (s2 << 6));
            }
          }
        } else { // IQ2_XS (ty == 17) -> IQ2_B216S (98 B/256)
          const uint8_t *b = row + 74 * kb;
          dp[blkIdx] = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
          const uint8_t *scb = b + 66;
          for (uint32_t ib = 0; ib < 8; ++ib) {
            for (uint32_t l = 0; l < 4; ++l) {
              const uint32_t lane = ib * 4 + l;
              const uint8_t *qp = b + 2 + 2 * lane;
              const uint32_t q = uint32_t(qp[0]) | (uint32_t(qp[1]) << 8);
              const uint64_t g = kIQ2XSGrid[q & 511u];
              uint32_t s = q >> 9;
              s |= uint32_t(__builtin_popcount(s) & 1) << 7;
              uint8_t v[8];
              for (uint32_t j = 0; j < 8; ++j)
                v[j] = b216DigitIQ2(uint8_t(g >> (8 * j)), uint8_t((s >> j) & 1u));
              const uint8_t s2 = (scb[ib] >> (l * 2)) & 3u;
              qd[lane] = uint8_t(v[0] + 6 * v[1] + 36 * v[2]);
              qd[32 + lane] = uint8_t(v[3] + 6 * v[4] + 36 * v[5]);
              qd[64 + lane] = uint8_t((v[6] + 6 * v[7]) | (s2 << 6));
            }
          }
        }
      }
    }
  }
}

struct RepackJob {
  const Tensor *t;
  ExpertQ4 *out;
  uint32_t eBegin, eEnd;
};

inline void repackExpertJobsParallel(const std::vector<RepackJob> &jobs) {
  if (jobs.empty()) return;
  const uint32_t nThreads = std::max(1u, std::min<uint32_t>(uint32_t(jobs.size()), std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  pool.reserve(nThreads);
  for (uint32_t ti = 0; ti < nThreads; ++ti) {
    pool.emplace_back([&, ti]() {
      for (size_t i = ti; i < jobs.size(); i += nThreads)
        repackExpertQ4Range(*jobs[i].t, *jobs[i].out, jobs[i].eBegin, jobs[i].eEnd);
    });
  }
  for (auto &th : pool) th.join();
}

} // namespace q4e
