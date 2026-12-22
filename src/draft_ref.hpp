// The DFlash2 draft on the CPU, in float, from docs/spec/quant_draft_verify.md §2.
// Its proposals only change speed, so it checks acceptance rather than bits.
#pragma once

#include "gguf.hpp"
#include "safetensors.hpp"

#include <vector>

namespace q4e::ref {

class Draft {
public:
  static constexpr uint32_t kBlock = 8, kLayers = 5, kWindow = 2048, kMask = 248077;
  Draft(const Safetensors &weights, const GgufModel &target);

  // Context for position pos from the target's 5 captures there ([5][2048]).
  // Positions are added in order.
  void addContext(uint32_t pos, const float *captures);
  uint32_t contextLength() const { return uint32_t(k_[0].size() / 256); }
  // The draft's most likely chain of up to 7 tokens after `anchor`, the next
  // token at position contextLength(). Stops before a stop token.
  std::vector<uint32_t> propose(uint32_t anchor);
  // Drops context past `positions`.
  void truncate(uint32_t positions);

  // The last propose()'s per-position draft logits' top 16 (best first) and
  // the selector's edge score for predecessor a and candidate b at position p.
  std::vector<std::vector<uint32_t>> top16;
  std::vector<std::vector<float>> top16Logits;
  // Splash's narrow draft vocabulary: tokens below 95,744 and from 248,000.
  bool narrow = false;
  double edge(uint32_t p, uint32_t a, uint32_t b) const;

private:
  std::vector<float> mv(const std::string &name, uint64_t N, uint64_t K, const float *X, uint32_t nx) const;
  std::vector<float> vec(const std::string &name, const std::vector<uint64_t> &shape) const;
  void kv(uint32_t layer, const float *hc, uint32_t pos, float *k, float *v) const;
  const Safetensors &w_;
  const GgufModel &target_;
  std::vector<float> k_[kLayers], v_[kLayers]; // [pos][2][128]
  std::vector<float> sel_;                      // [7][256]
};

} // namespace q4e::ref
