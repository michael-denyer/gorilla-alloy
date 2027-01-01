// The DFlash2 draft on the CPU, in float, from docs/spec/quant_draft_verify.md §2.
// Proposals only change speed, so tools/draft_check.mm allows the GPU's values a few percent.
#pragma once

#include "draft_config.hpp"
#include "gguf.hpp"
#include "safetensors.hpp"

#include <array>
#include <vector>

namespace q4e::ref {

class Draft {
public:
  static constexpr uint32_t kBlock = 8, kLayers = 5, kWindow = 2048;
  Draft(const Safetensors &weights, const GgufModel &target);

  // Context for `rows` positions from pos on, from the target's 5 captures at each ([rows][5][2048]).
  // Positions are added in order.
  void addContext(uint32_t pos, const float *captures, uint32_t rows = 1);
  uint32_t contextLength() const { return uint32_t(k_[0].size() / kvDim_); }
  const DraftConfig &config() const { return cfg_; }
  const std::array<uint32_t, 5> &captureLayers() const { return cfg_.captureLayers; }
  // The draft's most likely chain of up to 7 tokens after `anchor`, the next
  // token at position contextLength(). Stops before a stop token.
  std::vector<uint32_t> propose(uint32_t anchor);

  // The last propose()'s per-position draft logits' top 16 (best first) and
  // the selector's edge score for predecessor a and candidate b at position p.
  std::vector<std::vector<uint32_t>> top16;
  std::vector<std::vector<float>> top16Logits;
  double edge(uint32_t p, uint32_t a, uint32_t b) const;
  // The last propose()'s logit of any token at position p.
  float logit(uint32_t p, uint32_t token) const { return logits_.at(p * (logits_.size() / (kBlock - 1)) + token); }

  // Splash's narrow draft vocabulary: tokens below 95,744 and from 248,000. The others' logits are -infinity.
  bool narrow = false;
  // The weights as DraftModel packs them: 4 bits, in groups of 64, and of 32 in the head.
  bool fourBit = false;

private:
  std::vector<float> mv(const std::string &name, uint64_t N, uint64_t K, const float *X, uint32_t nx) const;
  std::vector<float> vec(const std::string &name, const std::vector<uint64_t> &shape) const;
  void kv(uint32_t layer, const float *hc, uint32_t pos, uint32_t rows, float *k, float *v) const;
  const Safetensors &w_;
  const GgufModel &target_;
  DraftConfig cfg_;
  uint32_t dim_ = 128, qDim_ = 2048, kvDim_ = 256;
  std::vector<float> k_[kLayers], v_[kLayers]; // [pos][2][headDim]
  std::vector<float> sel_;                      // [7][256]
  std::vector<float> logits_;                   // [7][vocab]
};

} // namespace q4e::ref
