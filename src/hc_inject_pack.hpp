// Lossless interleave of the four Q8_0 injection rows of a hyper-connection weight:
// char4[2048][4] (32768 B), then half4[256] scales (2048 B). 34816 B, 73% less than F32.
#pragma once

#include "kernel_args.h"

#include <cstdint>
#include <cstring>

namespace q4e {

inline constexpr uint64_t kHcInjectQ8Bytes = kHcInjectQ8OffScales + 4 * 256 * 2;

inline void packHcInjectQ8(const uint8_t *rows, uint64_t rowBytes, uint8_t *dst) {
  for (uint32_t j = 0; j < 4; ++j)
    for (uint32_t b = 0; b < 256; ++b) {
      const uint8_t *blk = rows + j * rowBytes + uint64_t(b) * 34;
      std::memcpy(dst + kHcInjectQ8OffScales + (b * 4 + j) * 2, blk, 2);
      for (uint32_t g = 0; g < 8; ++g) std::memcpy(dst + ((b * 8 + g) * 4 + j) * 4, blk + 2 + g * 4, 4);
    }
}

} // namespace q4e
