#pragma once

#include "engine.hpp"

#include <cstdint>
#include <vector>

namespace q4e {

struct SamplingParams {
  float temperature = 0.0f; // 0 => greedy (bit-identical to argmax_rows_v4)
  uint32_t topK = 0;        // 0 => disabled
  float topP = 1.0f;        // in (0, 1]; 1.0 => disabled
  float minP = 0.0f;        // in [0, 1]; 0.0 => disabled
  uint64_t seed = 0;        // deterministic seed

  bool isGreedy() const { return temperature == 0.0f; }
  void validate() const;
};

// Deterministic 64-bit PRNG (SplitMix64) with exact 53-bit uniform doubles in [0, 1).
class SamplingRng {
public:
  explicit SamplingRng(uint64_t seed = 0) : state_(seed) {}
  uint64_t nextU64() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  double nextDouble() { return double(nextU64() >> 11) * (1.0 / 9007199254740992.0); }
  float nextFloat() { return float(nextU64() >> 40) * (1.0f / 16777216.0f); }

  static uint64_t deriveSeed(uint64_t base, uint64_t a, uint64_t b) {
    SamplingRng r(base ^ (a * 0x9e3779b97f4a7c15ull) ^ (b * 0xbf58476d1ce4e5b9ull));
    return r.nextU64();
  }

private:
  uint64_t state_;
};

// Sparse representation of an exact filtered target distribution p(v | logits, params).
struct FilteredDistribution {
  std::vector<uint32_t> ids;   // sorted descending by (logit desc, id asc)
  std::vector<double> weights; // unnormalized exp((z - zMax) / T)
  double zMax = 0.0;
  double totalWeight = 0.0;    // sum of weights over surviving tokens
  uint32_t argmax = 0;
};

struct TreeSampleResult {
  std::vector<uint32_t> path; // accepted verify tree row indices starting with 0
  uint32_t bonusToken = 0;    // next token sampled after path.back()
};

// Exact CPU reference filter/probability builder from raw FP32 logits.
// Canonical order: top-k -> min-p -> top-p (always keeping top-1).
FilteredDistribution buildFilteredDistributionCpu(const float *logits, uint32_t vocab, const SamplingParams &params);

// Draw one token from a precomputed FilteredDistribution.
uint32_t sampleFromDistribution(const FilteredDistribution &dist, SamplingRng &rng);

// Exact CPU sampling from raw logits (for tests and fallback).
uint32_t sampleFromLogitsCpu(const float *logits, uint32_t vocab, const SamplingParams &params, SamplingRng &rng);

// Exact deterministic-tree speculative step on a single precomputed distribution:
// Given distinct child tokens C = {children[0..m-1]} at the current node,
// accepts c_j with exact target probability p(c_j), or rejects all children and
// returns a bonus token from the exact conditional p(. | V \ C).
// Returns index in [0, m-1] if accepted (writing children[j] to *outToken),
// or -1 if rejected (writing bonus token to *outToken).
int sampleTreeNodeFromDistribution(const FilteredDistribution &dist, const uint32_t *children, uint32_t childCount,
                                   SamplingRng &rng, uint32_t *outToken);

// GPU-accelerated sampler (with exact CPU fallback on candidate buffer overflow).
// Used only when params.temperature > 0.
class Sampler {
public:
  static constexpr uint32_t kMaxExtract = 4096;

  explicit Sampler(Gpu &gpu);

  // Sample one token from logits[row][0..vocab-1].
  uint32_t sampleRow(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params, SamplingRng &rng);

  // Sample one node of a verify tree using GPU extract + exact double-precision acceptance.
  // Returns accepted child index in [0, childCount-1], or -1 for rejection (bonus in *outToken).
  int sampleTreeNode(BufView logits, uint32_t row, uint32_t vocab, const uint32_t *children, uint32_t childCount,
                     const SamplingParams &params, SamplingRng &rng, uint32_t *outToken);

  // Full tree rejection sampling walk starting at row 0.
  // Exact for any deterministic (or target-independent) verify tree with distinct children per parent.
  TreeSampleResult sampleTree(BufView logits, uint32_t vocab, const uint32_t *tokens, const int32_t *parents,
                              uint32_t rows, const SamplingParams &params, SamplingRng &rng);

private:
  struct RowStats {
    float zMax;
    float sumIn;
    float sumOut;
    uint32_t count;
    uint32_t overflow;
    uint32_t sampled;
    uint32_t aboveMin;
    uint32_t argmax;
  };
  struct Cand {
    uint32_t id;
    float logit;
  };

  void dispatchExtract(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                       float extractOffset, uint32_t maxExtract, const uint32_t *exclude, uint32_t excludeCount,
                       float u, bool needSample);
  bool tryBuildExactFromGpu(const RowStats &stats, const SamplingParams &params, FilteredDistribution &out) const;

  Gpu &gpu_;
  BufView statsBuf_;
  BufView candsBuf_;
};

} // namespace q4e
