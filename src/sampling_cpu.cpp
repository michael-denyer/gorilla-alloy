#include "sampling_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace q4e {

namespace {

std::pair<uint32_t, float> findArgmax(const float *logits, uint32_t vocab) {
  uint32_t idx = 0;
  float best = logits[0];
  for (uint32_t v = 1; v < vocab; ++v) {
    const float z = logits[v];
    if (std::isnan(z)) continue;
    if (std::isnan(best) || z > best) {
      best = z;
      idx = v;
    }
  }
  return {idx, best};
}

double weightForLogit(float z, double dZMax, double invT) {
  if (std::isnan(z) || std::isnan(dZMax)) return 0.0;
  if (double(z) == dZMax) return 1.0;
  if (!std::isfinite(dZMax)) return 0.0;
  return std::exp((double(z) - dZMax) * invT);
}

} // namespace

void SamplingParams::validate() const {
  if (!std::isfinite(temperature) || temperature < 0.0f)
    throw std::runtime_error("sampling: temperature must be finite and >= 0");
  if (!std::isfinite(topP) || topP <= 0.0f || topP > 1.0f)
    throw std::runtime_error("sampling: top-p must be in (0, 1]");
  if (!std::isfinite(minP) || minP < 0.0f || minP > 1.0f)
    throw std::runtime_error("sampling: min-p must be in [0, 1]");
}

FilteredDistribution finalizeFromCandidates(std::vector<CandPair> &cands, uint32_t argmax, float zMax,
                                            const SamplingParams &params, uint32_t vocab) {
  FilteredDistribution out;
  out.zMax = double(zMax);
  out.argmax = argmax;
  if (cands.empty()) {
    out.ids.push_back(argmax);
    out.weights.push_back(1.0);
    out.totalWeight = 1.0;
    return out;
  }

  // Canonical sort: descending logit, ascending id on ties.
  if (params.topK > 0 && params.topK < cands.size()) {
    std::nth_element(cands.begin(), cands.begin() + params.topK, cands.end(), candBetter);
    cands.resize(params.topK);
  }
  std::sort(cands.begin(), cands.end(), candBetter);

  const double invT = 1.0 / double(params.temperature);
  const double dZMax = double(cands[0].logit);
  out.zMax = dZMax;
  out.argmax = cands[0].id;

  const bool hasMinP = (params.minP > 0.0f);
  const double minP = double(params.minP);

  size_t keep = cands.size();
  if (hasMinP) {
    keep = 1;
    for (size_t i = 1; i < cands.size(); ++i) {
      const double w = weightForLogit(cands[i].logit, dZMax, invT);
      if (w >= minP && w > 0.0) keep = i + 1;
      else break; // sorted descending by logit
    }
  }
  if (params.topK > 0 && params.topK < vocab && keep > params.topK) keep = params.topK;

  out.ids.reserve(keep);
  out.weights.reserve(keep);
  double sum = 0.0;
  for (size_t i = 0; i < keep; ++i) {
    double w = weightForLogit(cands[i].logit, dZMax, invT);
    if (i == 0 && !(w > 0.0)) w = 1.0;
    // Keep a candidate of weight 0. Dropping it can leave one candidate, which is chosen without a
    // random number, and then every later token of that seed changes.
    out.ids.push_back(cands[i].id);
    out.weights.push_back(w);
    sum += w;
  }

  if (params.topP < 1.0f && out.ids.size() > 1) {
    const double cutoff = double(params.topP) * sum;
    double cum = 0.0;
    size_t nuc = out.ids.size();
    for (size_t i = 0; i < out.ids.size(); ++i) {
      cum += out.weights[i];
      if (cum >= cutoff) {
        nuc = i + 1;
        break;
      }
    }
    if (nuc < out.ids.size()) {
      out.ids.resize(nuc);
      out.weights.resize(nuc);
      sum = cum;
    }
  }

  out.totalWeight = sum > 0.0 ? sum : 1.0;
  return out;
}

FilteredDistribution buildFilteredDistributionCpu(const float *logits, uint32_t vocab, const SamplingParams &params) {
  params.validate();
  if (vocab == 0) throw std::runtime_error("sampling: empty vocab");
  const auto [argmax, zMax] = findArgmax(logits, vocab);
  if (params.isGreedy() || params.topK == 1) {
    FilteredDistribution out;
    out.ids.push_back(argmax);
    out.weights.push_back(1.0);
    out.zMax = double(zMax);
    out.totalWeight = 1.0;
    out.argmax = argmax;
    return out;
  }

  std::vector<CandPair> cands;
  if (params.topK > 0 && params.topK < vocab) {
    cands.reserve(vocab);
    for (uint32_t v = 0; v < vocab; ++v) cands.push_back({v, logits[v]});
    std::nth_element(cands.begin(), cands.begin() + params.topK, cands.end(), candBetter);
    cands.resize(params.topK);
  } else if (params.minP > 0.0f) {
    // Only need tokens whose exact double weight exp((z - zMax)/T) >= minP.
    const double invT = 1.0 / double(params.temperature);
    const double dZMax = double(zMax);
    const double minP = double(params.minP);
    for (uint32_t v = 0; v < vocab; ++v) {
      const float z = logits[v];
      if (v == argmax || weightForLogit(z, dZMax, invT) >= minP) cands.push_back({v, z});
    }
  } else {
    cands.reserve(vocab);
    for (uint32_t v = 0; v < vocab; ++v) cands.push_back({v, logits[v]});
  }

  return finalizeFromCandidates(cands, argmax, zMax, params, vocab);
}

uint32_t sampleFromDistribution(const FilteredDistribution &dist, SamplingRng &rng) {
  if (dist.ids.empty()) throw std::runtime_error("sampling: empty distribution");
  if (dist.ids.size() == 1) return dist.ids[0];
  const double target = rng.nextDouble() * dist.totalWeight;
  double cum = 0.0;
  for (size_t i = 0; i < dist.ids.size(); ++i) {
    cum += dist.weights[i];
    if (cum > target) return dist.ids[i];
  }
  return dist.ids.back();
}

uint32_t sampleFromLogitsCpu(const float *logits, uint32_t vocab, const SamplingParams &params, SamplingRng &rng) {
  return sampleFromDistribution(buildFilteredDistributionCpu(logits, vocab, params), rng);
}

} // namespace q4e
