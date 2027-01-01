// Which rows a verify step runs: plain C++, without Metal.
#pragma once

#include "lookup.hpp"

#include <cstdint>
#include <vector>

namespace q4e {

inline constexpr uint32_t kMaxVerifyRows = 16; // Engine::kMaxRows
inline constexpr uint32_t kVerifyQsaThreshold = 2051; // kQsaThreshold in kernel_args.h

// All rows of a step run either dense (< 2051) or sparse (>= 2051) attention; cap tree depth so a verify tree never
// straddles the dense-to-sparse transition.
inline uint32_t maxVerifyDepth(uint32_t position) {
  return position < kVerifyQsaThreshold ? kVerifyQsaThreshold - 1 - position : kMaxVerifyRows - 1;
}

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
  uint32_t rows = kMaxVerifyRows - 1;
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
  // The tree ends before a row whose estimate is lower: it would cost more time than it is likely to save. A row
  // takes 0.6 to 0.7 ms and a cycle yields about 0.27 tokens a millisecond.
  double leastEstimate = 0.15;
  // Sampled replies accept fewer rows than the estimates say, and a step of more than 8 rows runs the slower kernels for
  // 16. Their rows past the eighth stay only if the estimates exceed leastEstimate by this much in all.
  double leastWideGain = 0.5;
};

// The verify rows of one cycle: row 0 the anchor, every other row's parent before it.
struct VerifyTree {
  std::vector<uint32_t> tokens;
  std::vector<int32_t> parents;
  std::vector<uint8_t> fromLookup; // 1 if row was added by the lookup chain
  std::vector<double> estimates;   // expected marginal acceptance prob per row (row 0 = 1.0)
  uint32_t lookupRows = 0;         // count of rows added by the lookup chain
};

// A cycle's verify rows after `anchor`: the best-first tree of the lattice's candidates and of the lookup match, whose
// chance `acceptance` estimates, or the selector's chain. No row is more than `deepest` tokens after the anchor.
// `sampled` applies leastWideGain.
VerifyTree buildVerify(const Lattice &lattice, uint32_t anchor, const LookupMatch &match,
                       const LookupAcceptance &acceptance, const TreePolicy &policy,
                       uint32_t deepest = kMaxVerifyRows - 1, bool sampled = false);

// Records how a cycle's lookup chain fared against the accepted path for online
// LookupAcceptance calibration.
void observeLookup(const Lattice &lattice, const VerifyTree &tree, const LookupMatch &match,
                   const std::vector<uint32_t> &acceptedTokens, LookupAcceptance &acceptance);

} // namespace q4e
