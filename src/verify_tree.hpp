// Which rows a verify step runs: plain C++, without Metal.
#pragma once

#include "adaptive_cost.hpp"
#include "lookup.hpp"

#include <cstdint>
#include <vector>

namespace q4e {

inline constexpr uint32_t kMaxVerifyRows = 16; // Engine::kMaxRows

// What the draft proposes after an anchor: each position's best tokens, their logits, and the selector's edges.
struct Lattice {
  static constexpr uint32_t kProposals = 7, kCandidates = 16;
  uint32_t ids[kProposals][kCandidates];
  float logits[kProposals][kCandidates];
  // [position][predecessor][candidate]; position 0's predecessor 0 is the anchor.
  float edges[kProposals][kCandidates][kCandidates];
};

// How a cycle's verify rows are chosen from the draft's lattice.
struct TreePolicy {
  // Draft rows verified beside the anchor; at most kMaxVerifyRows - 1. 0 verifies
  // the selector's chain of Lattice::kProposals tokens instead of a tree.
  // 7 measured fastest: an 8-row step stays under the matrix kernels' padding
  // to 16 columns (docs/results.md).
  uint32_t rows = 7;
  uint32_t children = 4; // candidates a row expands into
  // A draft step's chance from the lattice probability q at proposal position
  // p: sigmoid(slope * logit(q) + intercepts[p]), splash's prior
  // (VerifyBudget::kPrior).
  float slope = 0.7f;
  float intercepts[Lattice::kProposals] = {0.f, -0.35f, -0.8f, -0.75f, -0.75f, -0.85f, -0.45f};
  // Maximum lookup chain length considered alongside the draft tree in the
  // best-first priority queue (0 disables prompt lookup). Defaults to the full
  // verify budget so Bayesian LookupAcceptance decides how many rows lookup earns.
  uint32_t lookupRows = kMaxVerifyRows - 1;
  // Adaptive VerifyBudget-style row selection (off by default until proven a
  // clear clock-normalized win). Prices each verify row T in units of draft time:
  //   cost(T) = draftOverheadRatio + baseCostRatio + rowCostRatio * T
  //           + expertCostScale * E(T) + (T > 8 ? r16CostRatio : 0)
  // Fit to 12 T values in 1..16, scaled to a 16.66 ms T=8 step and a 1.48 ms draft:
  // fitted base 6.317, RMS 0.137 drafts (linear refit: 0.244). Shipped base 7.08 is
  // set from the in-place median 11.99 at T=8 (71 cases, builds may differ).
  // Note: GDN also uses _r16 when the previous step accepted > 8 rows (src/forward.mm:405).
  AdaptiveCostParams cost;
  // When true, each reply starts at cost.baseCostRatio and moves it 15% per cycle toward
  // measured verifyGpu/draft minus the row, expert, and r16 terms.
  bool onlineCost = true;
};

// The verify rows of one cycle: row 0 the anchor, every other row's parent before it.
struct VerifyTree {
  std::vector<uint32_t> tokens;
  std::vector<int32_t> parents;
  std::vector<uint8_t> fromLookup; // 1 if row was added by the lookup chain
  std::vector<double> estimates;   // expected marginal acceptance prob per row (row 0 = 1.0)
  uint32_t lookupRows = 0;         // count of rows added by the lookup chain
};

// Cuts the rows that cost more than they are expected to earn, where the policy is adaptive.
void trimTree(VerifyTree &tree, const TreePolicy &policy, double baseCostRatio);

// A cycle's verify rows after `anchor`: the best-first tree of the lattice's candidates and of the lookup match, whose
// chance `acceptance` estimates, or the selector's chain.
VerifyTree buildVerify(const Lattice &lattice, uint32_t anchor, const LookupMatch &match,
                       const LookupAcceptance &acceptance, const TreePolicy &policy);

// Records how a cycle's lookup chain fared against the accepted path for online
// LookupAcceptance calibration.
void observeLookup(const Lattice &lattice, const VerifyTree &tree, const LookupMatch &match,
                   const std::vector<uint32_t> &acceptedTokens, LookupAcceptance &acceptance);

} // namespace q4e
