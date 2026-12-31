// Draft model configuration parsed from a sibling config.json: plain C++, without Metal.
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace q4e {

struct DraftConfig {
  uint32_t headDim = 128; // 128 or 256
  uint32_t maskTokenId = 248077;
  bool nonCausalBlock = false;
  std::array<uint32_t, 5> captureLayers = {20, 24, 28, 32, 36};
};

// Reads sibling config.json next to `safetensorsPath` when present; otherwise returns incoai defaults.
// Validates head_dim, mask_token_id, sliding_window_non_causal, and capture-layer bounds.
DraftConfig loadDraftConfig(const std::string &safetensorsPath, uint32_t maxLayers = 40, uint32_t vocabSize = 248320);

} // namespace q4e
