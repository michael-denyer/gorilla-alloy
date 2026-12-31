#pragma once

#include "draft.hpp"
#include "generation_stats.hpp"
#include "prefill.hpp"
#include "sampling.hpp"
#include "verify_tree.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace q4e {

// Greedy speculative decoding: the draft proposes after each anchor, the
// target verifies a tree of its candidates in one step, and the longest path
// the target's own greedy tokens follow is committed with the target's token
// after it. The output is the target's greedy decoding token for token.
class Speculator {
public:
  Speculator(Engine &target, DraftModel &draft);

  // Decodes up to maxTokens after the prompt, calling emit for each token
  // (a stop token ends the output and is not emitted). When sampling.temperature > 0,
  // samples each token as plain decoding does: a seed gives the same text without speculation.
  // beforeChunk runs before each chunk of the prompt. It and emit return whether to go on; after a
  // false, the engine and the draft need reset() or restoreSnapshot().
  GenerationStats generate(const std::vector<uint32_t> &prompt, uint32_t maxTokens, const TreePolicy &policy,
                           const std::function<bool(uint32_t)> &emit, const SamplingParams &sampling = {},
                           uint32_t prefixTokens = 0, const std::function<void()> &onPrefillDone = {},
                           const std::function<bool()> &beforeChunk = {});

  // Pre-compiles prefill/decode/draft Metal pipelines and faults weight pages, then resets state.
  void warmup(const TreePolicy &policy);

private:
  Engine &target_;
  DraftModel &draft_;
  LookupAcceptance lookupAcceptance_;
  std::unique_ptr<Prefill> prefill_;
  std::unique_ptr<Sampler> sampler_;
};

} // namespace q4e
