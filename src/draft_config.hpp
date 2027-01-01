// Draft model configuration parsed from a sibling config.json: plain C++, without Metal.
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace q4e {

struct DraftConfig {
  static constexpr std::array<uint32_t, 5> kDefaultCaptureLayers = {20, 24, 28, 32, 36};
  uint32_t headDim = 128; // 128 or 256
  uint32_t maskTokenId = 248077;
  bool nonCausalBlock = false;
  std::array<uint32_t, 5> captureLayers = kDefaultCaptureLayers;
};

std::string formatCaptureLayers(const std::array<uint32_t, 5> &layers);

// Reads sibling config.json next to `safetensorsPath` when present; otherwise returns incoai defaults
// (only when config.json does not exist with ENOENT).
// Validates head_dim, mask_token_id, causality flags, block_size, sliding_window, rope_theta, and capture-layer bounds.
DraftConfig loadDraftConfig(const std::string &safetensorsPath, uint32_t maxLayers = 40, uint32_t vocabSize = 248320);

} // namespace q4e
