// Prompt-lookup suffix index and Bayesian acceptance model.
// The empirical prior table LookupAcceptance::kPrior is adapted from splash
// (https://github.com/incoai/splash, Apache-2.0, runtime/model/LookupProposals.hpp).
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace q4e {

constexpr uint32_t kLookupShortest = 3, kLookupLongest = 64;

struct LookupMatch {
  uint32_t length = 0;          // tokens of the suffix that recurs, 0 for none
  std::vector<uint32_t> tokens; // the tokens that followed its occurrence
};

// Incremental reverse-suffix trie over a sequence of tokens: finds, after the
// latest appended token, the longest suffix of [kLookupShortest, kLookupLongest]
// tokens that occurred earlier (breaking ties to the latest earlier end) in
// O(1) amortized time per token.
class LookupIndex {
public:
  struct Match {
    uint32_t length = 0;
    uint32_t end = 0;
  };

  LookupIndex();

  void reset();
  void append(const uint32_t *tokens, size_t count);
  void append(const std::vector<uint32_t> &tokens) { append(tokens.data(), tokens.size()); }
  void append(uint32_t token) { append(&token, 1); }

  size_t size() const { return tokens_.size(); }
  Match match() const { return match_; }
  LookupMatch proposals(uint32_t depth) const;

private:
  static constexpr uint32_t kLeafBit = uint32_t(1) << 31;
  struct Branch {
    uint32_t token = 0, child = 0;
  };
  struct Node {
    uint32_t depth = 0, end = 0;
    Branch first{}, second{};
  };
  struct Edge {
    uint32_t parent = 0, child = 0;
  };

  uint32_t latestEnd(uint32_t child) const {
    return (child & kLeafBit) ? (child ^ kLeafBit) : nodes_[child].end;
  }
  size_t findSlot(uint32_t parent, uint32_t pos) const;
  void growTable();
  void insertPos(uint32_t pos);

  std::vector<uint32_t> tokens_;
  std::vector<Node> nodes_;
  std::vector<Edge> table_;
  size_t occupied_ = 0;
  Match match_{};
};

// How a lookup token compares to the draft's top-16 candidates at its depth.
enum class LookupAgreement : uint8_t {
  Top = 0,       // matches the draft's rank-0 candidate
  Candidate = 1, // matches another of the draft's top-16 candidates
  Absent = 2,    // not in the draft's top-16 candidates
  Unknown = 3,   // past the draft's proposal horizon
};

// Online Bayesian acceptance rate estimator for lookup tokens, conditioned on
// suffix match length bucket, chain depth bucket, and agreement with the draft.
class LookupAcceptance {
public:
  static constexpr uint32_t kLengthBuckets = 6; // 3, 4-7, 8-15, 16-31, 32-63, 64
  static constexpr uint32_t kDepthBuckets = 6;  // 0, 1, 2-3, 4-7, 8-15, 16+
  static constexpr uint32_t kAgreements = 4;
  static constexpr double kPriorWeight = 4.0;
  static constexpr double kHalfLife = 4096.0;

  static uint32_t lengthBucket(uint32_t length);
  static uint32_t depthBucket(uint32_t depth);

  float rate(uint32_t matchLength, uint32_t depth, LookupAgreement agreement) const;
  void observe(uint32_t matchLength, const std::vector<LookupAgreement> &verified, uint32_t accepted);
  void reset();

private:
  struct Count {
    double accepted = 0.0;
    double labels = 0.0;
  };
  using PriorTable = std::array<std::array<std::array<float, kAgreements>, kDepthBuckets>, kLengthBuckets>;
  static const PriorTable kPrior;

  std::array<std::array<std::array<Count, kAgreements>, kDepthBuckets>, kLengthBuckets> counts_{};
};

// Stateless convenience wrapper: finds the lookup chain after `history`.
LookupMatch lookupChain(const std::vector<uint32_t> &history, uint32_t depth);

} // namespace q4e
