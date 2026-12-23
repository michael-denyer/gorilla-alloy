#pragma once

#include "draft.hpp"
#include "lookup.hpp"
#include "prefill.hpp"
#include "sampling.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace q4e {

// How a cycle's verify rows are chosen from the draft's lattice.
struct TreePolicy {
  // Draft rows verified beside the anchor; at most kMaxRows - 1. 0 verifies
  // the selector's chain of DraftModel::kProposals tokens instead of a tree.
  // 7 measured fastest: an 8-row step stays under the matrix kernels' padding
  // to 16 columns (docs/results.md).
  uint32_t rows = 7;
  uint32_t children = 4; // candidates a row expands into
  // A draft step's chance from the lattice probability q at proposal position
  // p: sigmoid(slope * logit(q) + intercepts[p]), splash's prior
  // (VerifyBudget::kPrior).
  float slope = 0.7f;
  float intercepts[DraftModel::kProposals] = {0.f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f};
  // Maximum lookup chain length considered alongside the draft tree in the
  // best-first priority queue (0 disables prompt lookup). Defaults to the full
  // verify budget so Bayesian LookupAcceptance decides how many rows lookup earns.
  uint32_t lookupRows = Engine::kMaxRows - 1;
  // Adaptive VerifyBudget-style row selection (off by default until proven a
  // clear clock-normalized win). Prices each verify row T in units of draft time:
  //   cost(T) = draftOverheadRatio + baseCostRatio + rowCostRatio * T + expertCostScale * E(T)
  // where E(T) models expected distinct routed experts per layer.
  bool adaptive = false;
  uint32_t minRows = 2;             // minimum draft rows when adaptive (T >= minRows + 1)
  float baseCostRatio = 9.315f;     // fixed verify cost / draft time (from v/d curve)
  float rowCostRatio = 0.535f;      // linear per-row verify cost / draft time
  float draftOverheadRatio = 1.17f; // draft + tree + host overhead / draft time
  float expertCostScale = 0.0f;     // optional distinct-expert byte cost / draft time per expert/layer
  // When true, logs chosen verify row counts per cycle into GenerationStats.
  bool onlineCost = true;           // blend online measured verifyGpu/draft ratio into baseCostRatio
};

// The verify rows of one cycle: row 0 the anchor, every other row's parent before it.
struct VerifyTree {
  std::vector<uint32_t> tokens;
  std::vector<int32_t> parents;
  std::vector<uint8_t> fromLookup; // 1 if row was added by the lookup chain
  std::vector<double> estimates;   // expected marginal acceptance prob per row (row 0 = 1.0)
  uint32_t lookupRows = 0;         // count of rows added by the lookup chain
};

// Predicts expected distinct routed experts per layer for T verify rows (fit to
// real step_profile measurements: E(1)=8.0, E(8)=31.3, E(11)=37.6, E(16)=43.0).
double expectedExpertsPerLayer(uint32_t verifyRows);

// Selects the prefix size T* in [minRows+1 .. tree.tokens.size()] maximizing
// expected tokens/cycle divided by priced step cost.
uint32_t selectAdaptiveRows(const VerifyTree &tree, const TreePolicy &policy, double baseCostRatio,
                            double rowCostRatio);

// Best-first tree of the lattice's candidates (or the selector's chain).
VerifyTree buildTree(const DraftModel::Lattice &lattice, uint32_t anchor, const TreePolicy &policy);

// A cycle's verify rows after `anchor` with an optional lookup match and
// Bayesian acceptance model integrated directly into the best-first tree.
VerifyTree buildVerify(const DraftModel::Lattice &lattice, uint32_t anchor, const LookupMatch &match,
                       const LookupAcceptance &acceptance, const TreePolicy &policy);

// Convenience overload computing the lookup match from `history` with default prior.
VerifyTree buildVerify(const DraftModel::Lattice &lattice, const std::vector<uint32_t> &history,
                       const TreePolicy &policy);

// Records how a cycle's lookup chain fared against the accepted path for online
// LookupAcceptance calibration.
void observeLookup(const DraftModel::Lattice &lattice, const VerifyTree &tree, const LookupMatch &match,
                   const std::vector<uint32_t> &acceptedTokens, LookupAcceptance &acceptance);

struct GenerationStats {
  uint32_t promptTokens = 0, cachedTokens = 0, generated = 0;
  // The draft rows verified and accepted. A cycle counts whole, also when emit ends the reply inside it.
  uint32_t cycles = 0, drafted = 0, accepted = 0;
  uint32_t firstEmission = 0;                     // tokens emitted with the first one
  double ttft = 0;                                // start to the first token, seconds
  double decode = 0;                              // first token to done, seconds
  // The decode cycles' wall time in the draft's context and proposal, the
  // tree's building and the target's verify step with its commit, seconds.
  double draftTime = 0, buildTime = 0, verifyTime = 0;
  double verifyGpuTime = 0; // the verify steps' GPU time, first command buffer's start to the last's end, seconds
  uint32_t lookupCycles = 0, lookupAccepted = 0; // cycles the lookup chain added rows, tokens accepted on them
  bool stopped = false;                           // ended at a stop token
  bool cancelled = false;                         // ended because emit or beforeChunk returned false
};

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
