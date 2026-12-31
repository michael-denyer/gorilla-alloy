#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace q4e {

struct SamplingParams {
  float temperature = 0.0f; // 0: greedy, the best token of each step
  uint32_t topK = 0;        // 0 => disabled
  float topP = 1.0f;        // in (0, 1]; 1.0 => disabled
  float minP = 0.0f;        // in [0, 1]; 0.0 => disabled
  uint64_t seed = 0;        // deterministic seed

  bool isGreedy() const { return temperature == 0.0f || topK == 1; }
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

struct CandPair {
  uint32_t id;
  float logit;
};

// Strict weak ordering: finite / inf logits descending, NaNs last, ascending id on ties.
inline bool candBetter(const CandPair &a, const CandPair &b) {
  const bool aNaN = std::isnan(a.logit);
  const bool bNaN = std::isnan(b.logit);
  if (aNaN != bNaN) return !aNaN;
  if (!aNaN && a.logit != b.logit) return a.logit > b.logit;
  return a.id < b.id;
}

// Finalizes a candidate list (already filtered to exact surviving superset of
// top-k / min-p / top-p) into an exact double-precision FilteredDistribution.
FilteredDistribution finalizeFromCandidates(std::vector<CandPair> &cands, uint32_t argmax, float zMax,
                                            const SamplingParams &params, uint32_t vocab);

// Exact CPU reference filter/probability builder from raw FP32 logits.
// Canonical order: top-k -> min-p -> top-p (always keeping top-1).
FilteredDistribution buildFilteredDistributionCpu(const float *logits, uint32_t vocab, const SamplingParams &params);

// Draw one token from a precomputed FilteredDistribution.
uint32_t sampleFromDistribution(const FilteredDistribution &dist, SamplingRng &rng);

// Exact CPU sampling from raw logits (for tests and fallback).
uint32_t sampleFromLogitsCpu(const float *logits, uint32_t vocab, const SamplingParams &params, SamplingRng &rng);

} // namespace q4e
