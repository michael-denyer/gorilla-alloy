#pragma once

#include "adaptive_cost.hpp"
#include "draft.hpp"
#include "generation_stats.hpp"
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
  //   cost(T) = draftOverheadRatio + baseCostRatio + rowCostRatio * T
  //           + expertCostScale * E(T) + (T > 8 ? r16CostRatio : 0)
  // where E(T) models expected distinct routed experts per layer.
  // Fit to 12 T values in 1..16, scaled to a 16.66 ms T=8 step and a 1.48 ms draft;
  // RMS 0.137 drafts (linear refit: 0.244). baseCostRatio is set from quieter in-place
  // decoding (median verifyGpu/draft ~11.99 at T=8 minus expertCostScale * E(8)).
  bool adaptive = false;
  uint32_t minRows = 2;             // minimum draft rows when adaptive (T >= minRows + 1)
  float baseCostRatio = 7.08f;      // fixed verify cost / draft time
  float rowCostRatio = 0.0f;        // optional linear per-row verify cost / draft time (adds to expertCostScale)
  float draftOverheadRatio = 1.17f; // draft + tree + host overhead / draft time
  float expertCostScale = 0.1585f;  // marginal cost per distinct expert / draft time, including per-row compute
  // Extra step cost / draft time when T > 8 enters _r16 kernels (note: GDN also uses
  // _r16 when the previous step accepted > 8 rows, src/forward.mm:405).
  float r16CostRatio = 0.529f;
  // When true, each reply starts at baseCostRatio and moves it 15% per cycle toward
  // measured verifyGpu/draft minus the row, expert, and r16 terms.
  bool onlineCost = true;
};

inline AdaptiveCostParams adaptiveCostParams(const TreePolicy &policy) {
  return {policy.adaptive,           policy.minRows,         policy.baseCostRatio, policy.rowCostRatio,
          policy.draftOverheadRatio, policy.expertCostScale, policy.r16CostRatio};
}

// The verify rows of one cycle: row 0 the anchor, every other row's parent before it.
struct VerifyTree {
  std::vector<uint32_t> tokens;
  std::vector<int32_t> parents;
  std::vector<uint8_t> fromLookup; // 1 if row was added by the lookup chain
  std::vector<double> estimates;   // expected marginal acceptance prob per row (row 0 = 1.0)
  uint32_t lookupRows = 0;         // count of rows added by the lookup chain
};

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
