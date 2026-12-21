// Lossless tile-major repacking for dense Q8_0, IQ4_XS, and Q5_K matrices.
// Layouts match kernels/dense_tile.metal exactly:
//   Q8_0   (8 x 128): 1088 bytes (0.0% overhead)
//   IQ4_XS (8 x 256): 1104 bytes (+1.47% overhead)
//   Q5_K   (8 x 256): 1408 bytes (0.0% overhead)
//   Q6_K   (8 x 256): 1680 bytes (0.0% overhead)
#pragma once

#include "engine.hpp"
#include "types.h"

#include <cstdint>
#include <cstring>

namespace q4e {

inline void denseTileLane(uint32_t lane, uint32_t &fm, uint32_t &c) {
  const uint32_t qid = lane >> 2;
  fm = (qid & 4) | ((lane >> 1) & 3);
  c = (qid & 2) | (lane & 1);
}

inline uint64_t denseRepackBytes(uint32_t type, uint32_t K, uint32_t N) {
  if (N % 8 != 0) return 0;
  if (type == GGML_Q8_0 && K % 128 == 0) return uint64_t(N / 8) * (K / 128) * 1088;
  if (type == GGML_IQ4_XS && K % 256 == 0) return uint64_t(N / 8) * (K / 256) * 1104;
  if (type == GGML_Q5_K && K % 256 == 0) return uint64_t(N / 8) * (K / 256) * 1408;
  if (type == GGML_Q6_K && K % 256 == 0) return uint64_t(N / 8) * (K / 256) * 1680;
  return 0;
}

inline void denseRepackQ8_0(const uint8_t *src, uint8_t *dst, uint32_t K, uint32_t N, uint64_t rowBytes) {
  const uint32_t numRg = N / 8, numS128 = K / 128;
  for (uint32_t rg = 0; rg < numRg; ++rg) {
    for (uint32_t s128 = 0; s128 < numS128; ++s128) {
      uint8_t *tile = dst + (uint64_t(rg) * numS128 + s128) * 1088;
      for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t fm, c;
        denseTileLane(lane, fm, c);
        const uint8_t *b = src + uint64_t(rg * 8 + fm) * rowBytes + uint64_t(s128 * 4 + c) * 34;
        std::memcpy(tile + lane * 2, b, 2);
        for (uint32_t w = 0; w < 8; ++w)
          std::memcpy(tile + 64 + (w * 32 + lane) * 4, b + 2 + w * 4, 4);
      }
    }
  }
}

inline void denseRepackIQ4_XS(const uint8_t *src, uint8_t *dst, uint32_t K, uint32_t N, uint64_t rowBytes) {
  const uint32_t numRg = N / 8, numS256 = K / 256;
  for (uint32_t rg = 0; rg < numRg; ++rg) {
    for (uint32_t sb = 0; sb < numS256; ++sb) {
      uint8_t *tile = dst + (uint64_t(rg) * numS256 + sb) * 1104;
      for (uint32_t fm = 0; fm < 8; ++fm) {
        const uint8_t *b = src + uint64_t(rg * 8 + fm) * rowBytes + uint64_t(sb) * 136;
        std::memcpy(tile + fm * 2, b, 2);
      }
      for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
          uint32_t fm, c;
          denseTileLane(lane, fm, c);
          const uint32_t ib = h * 4 + c;
          const uint8_t *b = src + uint64_t(rg * 8 + fm) * rowBytes + uint64_t(sb) * 136;
          const uint32_t sh = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
          const uint8_t ls = uint8_t(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
          tile[16 + h * 32 + lane] = ls;
          for (uint32_t w = 0; w < 4; ++w)
            std::memcpy(tile + 80 + h * 512 + (w * 32 + lane) * 4, b + 8 + 16 * ib + w * 4, 4);
        }
      }
    }
  }
}

inline void denseRepackQ5_K(const uint8_t *src, uint8_t *dst, uint32_t K, uint32_t N, uint64_t rowBytes) {
  const uint32_t numRg = N / 8, numS256 = K / 256;
  for (uint32_t rg = 0; rg < numRg; ++rg) {
    for (uint32_t sb = 0; sb < numS256; ++sb) {
      uint8_t *tile = dst + (uint64_t(rg) * numS256 + sb) * 1408;
      for (uint32_t fm = 0; fm < 8; ++fm) {
        const uint8_t *b = src + uint64_t(rg * 8 + fm) * rowBytes + uint64_t(sb) * 176;
        std::memcpy(tile + fm * 2, b, 2);
        std::memcpy(tile + 16 + fm * 2, b + 2, 2);
        std::memcpy(tile + 32 + fm * 12, b + 4, 12);
        for (uint32_t w = 0; w < 8; ++w)
          std::memcpy(tile + 128 + (w * 8 + fm) * 4, b + 16 + w * 4, 4);
        for (uint32_t h = 0; h < 2; ++h) {
          for (uint32_t g = 0; g < 2; ++g) {
            const uint32_t srcG = h * 2 + g;
            for (uint32_t w = 0; w < 8; ++w)
              std::memcpy(tile + 384 + h * 512 + (w * 16 + fm * 2 + g) * 4, b + 48 + 32 * srcG + w * 4, 4);
          }
        }
      }
    }
  }
}

inline void denseRepackQ6_K(const uint8_t *src, uint8_t *dst, uint32_t K, uint32_t N, uint64_t rowBytes) {
  const uint32_t numRg = N / 8, numS256 = K / 256;
  for (uint32_t rg = 0; rg < numRg; ++rg) {
    for (uint32_t sb = 0; sb < numS256; ++sb) {
      uint8_t *tile = dst + (uint64_t(rg) * numS256 + sb) * 1680;
      for (uint32_t fm = 0; fm < 8; ++fm) {
        const uint8_t *b = src + uint64_t(rg * 8 + fm) * rowBytes + uint64_t(sb) * 210;
        std::memcpy(tile + fm * 2, b + 208, 2);
        std::memcpy(tile + 16 + fm * 16, b + 192, 16);
        for (uint32_t n = 0; n < 2; ++n) {
          for (uint32_t w = 0; w < 8; ++w)
            std::memcpy(tile + 144 + n * 256 + (w * 8 + fm) * 4, b + 128 + n * 32 + w * 4, 4);
          for (uint32_t q1 = 0; q1 < 2; ++q1)
            for (uint32_t w = 0; w < 8; ++w)
              std::memcpy(tile + 656 + n * 512 + (w * 16 + fm * 2 + q1) * 4, b + 64 * n + q1 * 32 + w * 4, 4);
        }
      }
    }
  }
}

inline BufView denseRepackWeight(Gpu &gpu, const Weight &w) {
  if (!w.t) return {};
  const uint32_t type = uint32_t(w.t->type);
  const uint64_t bytes = denseRepackBytes(type, w.K, w.N);
  if (!bytes) return {};
  BufView out = gpu.alloc(bytes, "dense-tile");
  const uint8_t *src = reinterpret_cast<const uint8_t *>(w.t->data);
  if (type == GGML_Q8_0) denseRepackQ8_0(src, out.host, w.K, w.N, w.rowBytes);
  else if (type == GGML_IQ4_XS) denseRepackIQ4_XS(src, out.host, w.K, w.N, w.rowBytes);
  else if (type == GGML_Q5_K) denseRepackQ5_K(src, out.host, w.K, w.N, w.rowBytes);
  else if (type == GGML_Q6_K) denseRepackQ6_K(src, out.host, w.K, w.N, w.rowBytes);
  return out;
}

} // namespace q4e
