#include "sampling.hpp"

#include "encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace q4e {

namespace {

struct SampleArgsHost {
  uint32_t vocab;
  float temperature;
  float invTemp;
  float minLogitOffset;
  float extractOffset;
  uint32_t maxExtract;
  uint32_t excludeCount;
  uint32_t row;
  uint32_t exclude[16];
  float u;
  uint32_t needSample;
  uint32_t pad0;
  uint32_t pad1;
};

static_assert(sizeof(SampleArgsHost) == 112, "SampleArgs layout mismatch");

struct CandPair {
  uint32_t id;
  float logit;
};

inline bool candBetter(const CandPair &a, const CandPair &b) {
  if (a.logit != b.logit) return a.logit > b.logit;
  return a.id < b.id;
}

inline bool isPureTempOrMinP(const SamplingParams &p, uint32_t vocab) {
  return (p.topK == 0 || p.topK >= vocab) && p.topP >= 1.0f;
}

inline float minLogitOffsetFor(const SamplingParams &p) {
  return (p.minP > 0.0f) ? (p.temperature * std::log(p.minP)) : -INFINITY;
}

// Finalizes a candidate list (already filtered to exact surviving superset of
// top-k / min-p / top-p) into an exact double-precision FilteredDistribution.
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
      const double w = std::exp((double(cands[i].logit) - dZMax) * invT);
      if (w >= minP) keep = i + 1;
      else break; // sorted descending by logit
    }
  }
  if (params.topK > 0 && params.topK < vocab && keep > params.topK) keep = params.topK;

  out.ids.reserve(keep);
  out.weights.reserve(keep);
  double sum = 0.0;
  for (size_t i = 0; i < keep; ++i) {
    const double w = std::exp((double(cands[i].logit) - dZMax) * invT);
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

} // namespace

void SamplingParams::validate() const {
  if (!std::isfinite(temperature) || temperature < 0.0f)
    throw std::runtime_error("sampling: temperature must be finite and >= 0");
  if (!std::isfinite(topP) || topP <= 0.0f || topP > 1.0f)
    throw std::runtime_error("sampling: top-p must be in (0, 1]");
  if (!std::isfinite(minP) || minP < 0.0f || minP > 1.0f)
    throw std::runtime_error("sampling: min-p must be in [0, 1]");
}

FilteredDistribution buildFilteredDistributionCpu(const float *logits, uint32_t vocab, const SamplingParams &params) {
  params.validate();
  if (vocab == 0) throw std::runtime_error("sampling: empty vocab");
  if (params.isGreedy() || params.topK == 1) {
    float best = -INFINITY;
    uint32_t idx = 0;
    for (uint32_t v = 0; v < vocab; ++v) {
      if (logits[v] > best) best = logits[v], idx = v;
    }
    FilteredDistribution out;
    out.ids.push_back(idx);
    out.weights.push_back(1.0);
    out.zMax = double(best);
    out.totalWeight = 1.0;
    out.argmax = idx;
    return out;
  }

  float zMax = -INFINITY;
  uint32_t argmax = 0;
  for (uint32_t v = 0; v < vocab; ++v) {
    if (logits[v] > zMax) zMax = logits[v], argmax = v;
  }

  std::vector<CandPair> cands;
  if (params.topK > 0 && params.topK < vocab) {
    cands.reserve(vocab);
    for (uint32_t v = 0; v < vocab; ++v) cands.push_back({v, logits[v]});
    std::nth_element(cands.begin(), cands.begin() + params.topK, cands.end(), candBetter);
    cands.resize(params.topK);
  } else if (params.minP > 0.0f) {
    // Only need tokens with exp((z - zMax)/T) >= minP (exact in double using slight safety margin).
    const double invT = 1.0 / double(params.temperature);
    const double minLog = double(params.temperature) * std::log(double(params.minP));
    const double safeCut = double(zMax) + minLog - 1e-4;
    for (uint32_t v = 0; v < vocab; ++v) {
      const float z = logits[v];
      if (double(z) >= safeCut || v == argmax) {
        if (std::exp((double(z) - double(zMax)) * invT) >= double(params.minP) || v == argmax) {
          cands.push_back({v, z});
        }
      }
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

int sampleTreeNodeFromDistribution(const FilteredDistribution &dist, const uint32_t *children, uint32_t childCount,
                                   SamplingRng &rng, uint32_t *outToken) {
  if (childCount == 0) {
    *outToken = sampleFromDistribution(dist, rng);
    return -1;
  }

  // Exact categorical acceptance over distinct child tokens C:
  // Accept child c_j with exact target probability p(c_j);
  // reject all children and draw bonus from p(. | V \ C).
  double childW[16] = {};
  double sumIn = 0.0;
  uint32_t n = std::min<uint32_t>(childCount, 16u);
  for (uint32_t j = 0; j < n; ++j) {
    const uint32_t tok = children[j];
    // Defensive dedup (buildVerify already deduplicates).
    bool dup = false;
    for (uint32_t k = 0; k < j; ++k) {
      if (children[k] == tok) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    for (size_t i = 0; i < dist.ids.size(); ++i) {
      if (dist.ids[i] == tok) {
        childW[j] = dist.weights[i];
        sumIn += dist.weights[i];
        break;
      }
    }
  }

  const double sumOut = std::max(0.0, dist.totalWeight - sumIn);
  const double total = sumIn + sumOut;
  const double draw = rng.nextDouble() * total;
  if (draw < sumIn || !(sumOut > 0.0)) {
    // Accept one child with probability p(c_j) / sumIn.
    double target = draw;
    if (target >= sumIn) target = rng.nextDouble() * sumIn;
    double cum = 0.0;
    int lastPos = -1;
    for (uint32_t j = 0; j < n; ++j) {
      if (childW[j] <= 0.0) continue;
      lastPos = int(j);
      cum += childW[j];
      if (cum > target) {
        *outToken = children[j];
        return int(j);
      }
    }
    if (lastPos >= 0) {
      *outToken = children[lastPos];
      return lastPos;
    }
  }

  // Reject all children: sample bonus from V \ C with exact weights.
  double target = draw - sumIn;
  if (target < 0.0 || target >= sumOut) target = rng.nextDouble() * sumOut;
  double cum = 0.0;
  uint32_t lastValid = dist.ids[0];
  for (size_t i = 0; i < dist.ids.size(); ++i) {
    const uint32_t id = dist.ids[i];
    bool excl = false;
    for (uint32_t j = 0; j < n; ++j) {
      if (children[j] == id) {
        excl = true;
        break;
      }
    }
    if (excl) continue;
    lastValid = id;
    cum += dist.weights[i];
    if (cum > target) {
      *outToken = id;
      return -1;
    }
  }
  *outToken = lastValid;
  return -1;
}

Sampler::Sampler(Gpu &gpu) : gpu_(gpu) {
  statsBuf_ = gpu_.alloc(sizeof(RowStats), "sampling-stats");
  candsBuf_ = gpu_.alloc(uint64_t(kMaxExtract) * sizeof(Cand), "sampling-cands");
}

void Sampler::dispatchExtract(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                              float extractOffset, uint32_t maxExtract, const uint32_t *exclude, uint32_t excludeCount,
                              float u, bool needSample) {
  SampleArgsHost a{};
  a.vocab = vocab;
  a.temperature = params.temperature;
  a.invTemp = 1.0f / params.temperature;
  a.minLogitOffset = minLogitOffsetFor(params);
  a.extractOffset = extractOffset;
  a.maxExtract = maxExtract;
  a.excludeCount = std::min<uint32_t>(excludeCount, 16u);
  a.row = row;
  for (uint32_t i = 0; i < a.excludeCount; ++i) a.exclude[i] = exclude[i];
  a.u = u;
  a.needSample = needSample ? 1u : 0u;

  Encoder enc(gpu_);
  enc.dispatch("sampling_extract_sample_row", {logits, statsBuf_, candsBuf_}, MTLSizeMake(1, 1, 1),
               MTLSizeMake(1024, 1, 1), &a, sizeof a);
  enc.finish();
}

bool Sampler::tryBuildExactFromGpu(const RowStats &stats, const SamplingParams &params,
                                   FilteredDistribution &out) const {
  if (stats.overflow != 0) return false;

  const auto *raw = reinterpret_cast<const Cand *>(candsBuf_.host);
  std::vector<CandPair> cands;
  cands.reserve(stats.count);
  for (uint32_t i = 0; i < stats.count; ++i) cands.push_back({raw[i].id, raw[i].logit});

  // For top-k + top-p (no min-p) when fewer than topK tokens exceeded extCut,
  // use the exact sandwich bound W_ext <= W_K <= W_all: if the nucleus cutoff
  // index is invariant over [W_ext, W_all], the result is 100% exact.
  if (params.topK > 0 && stats.count < params.topK) {
    if (params.topP >= 1.0f || params.minP > 0.0f || cands.empty()) return false;
    std::sort(cands.begin(), cands.end(), candBetter);
    const double invT = 1.0 / double(params.temperature);
    const double dZMax = double(cands[0].logit);
    double wExt = 0.0;
    std::vector<double> ws(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
      ws[i] = std::exp((double(cands[i].logit) - dZMax) * invT);
      wExt += ws[i];
    }
    const double wAll = double(stats.sumOut) + double(stats.sumIn);
    if (!(wAll > 0.0) || wExt > wAll * 1.0001) return false;
    const double cutoffHi = double(params.topP) * wAll * (1.0 + 1e-5);
    const double cutoffLo = double(params.topP) * wExt * (1.0 - 1e-5);
    double cum = 0.0, prevCum = 0.0;
    size_t nuc = cands.size() + 1;
    for (size_t i = 0; i < cands.size(); ++i) {
      prevCum = cum;
      cum += ws[i];
      if (cum >= cutoffHi) {
        nuc = i + 1;
        break;
      }
    }
    if (nuc > cands.size()) return false;
    if (nuc > 1 && prevCum >= cutoffLo) return false;
    // Exact! Also check topK cap (already guaranteed since cands.size() < topK).
    out.ids.resize(nuc);
    out.weights.resize(nuc);
    for (size_t i = 0; i < nuc; ++i) {
      out.ids[i] = cands[i].id;
      out.weights[i] = ws[i];
    }
    out.zMax = dZMax;
    out.argmax = cands[0].id;
    out.totalWeight = cum > 0.0 ? cum : 1.0;
    return true;
  }

  // For top-p without top-k, verify that extracted mass covers top-p * exact_total_sum.
  if (params.topK == 0 && params.topP < 1.0f && params.minP == 0.0f) {
    const double invT = 1.0 / double(params.temperature);
    const double dZMax = double(stats.zMax);
    double extractedSum = 0.0;
    for (const auto &c : cands) extractedSum += std::exp((double(c.logit) - dZMax) * invT);
    const double total = double(stats.sumOut) + double(stats.sumIn);
    if (!(total > 0.0) || extractedSum < double(params.topP) * total * 1.0005) return false;

    // Sort descending, cut at topP * total (using exact global total!).
    std::sort(cands.begin(), cands.end(), candBetter);
    out.ids.clear();
    out.weights.clear();
    out.zMax = dZMax;
    out.argmax = stats.argmax;
    const double cutoff = double(params.topP) * total;
    double cum = 0.0;
    for (const auto &c : cands) {
      const double w = std::exp((double(c.logit) - dZMax) * invT);
      out.ids.push_back(c.id);
      out.weights.push_back(w);
      cum += w;
      if (cum >= cutoff) break;
    }
    out.totalWeight = cum > 0.0 ? cum : 1.0;
    return true;
  }

  // Note: when minP > 0 and extractOffset == minLogitOffset, or when topK > 0 and count >= topK,
  // finalizeFromCandidates produces the exact filtered distribution.
  out = finalizeFromCandidates(cands, stats.argmax, stats.zMax, params, Engine::kVocab);
  return true;
}

uint32_t Sampler::sampleRow(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                            SamplingRng &rng) {
  params.validate();
  if (params.isGreedy() || params.topK == 1) {
    const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
    float best = -INFINITY;
    uint32_t idx = 0;
    for (uint32_t v = 0; v < vocab; ++v) {
      if (l[v] > best) best = l[v], idx = v;
    }
    return idx;
  }

  if (isPureTempOrMinP(params, vocab) && vocab % 4 == 0) {
    const float u = std::min(float(rng.nextDouble()), 0.99999994f);
    dispatchExtract(logits, row, vocab, params, -INFINITY, 0, nullptr, 0, u, true);
    const auto *st = reinterpret_cast<const RowStats *>(statsBuf_.host);
    if (st->sumOut > 0.0f) return st->sampled;
    return st->argmax;
  }

  if (vocab % 4 == 0) {
    const float minOff = minLogitOffsetFor(params);
    const float extOff = (params.minP > 0.0f && params.topK == 0) ? (minOff - 1e-4f) : (-12.0f * params.temperature);
    dispatchExtract(logits, row, vocab, params, extOff, kMaxExtract, nullptr, 0, 0.0f, false);
    const auto *st = reinterpret_cast<const RowStats *>(statsBuf_.host);
    FilteredDistribution dist;
    if (tryBuildExactFromGpu(*st, params, dist)) return sampleFromDistribution(dist, rng);
    // If top-k simply needed a wider logit window (no overflow), retry once on GPU.
    if (params.topK > 0 && st->overflow == 0 && st->count < params.topK) {
      dispatchExtract(logits, row, vocab, params, -18.0f * params.temperature, kMaxExtract, nullptr, 0, 0.0f, false);
      if (tryBuildExactFromGpu(*st, params, dist)) return sampleFromDistribution(dist, rng);
    }
  }

  const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
  return sampleFromLogitsCpu(l, vocab, params, rng);
}

int Sampler::sampleTreeNode(BufView logits, uint32_t row, uint32_t vocab, const uint32_t *children, uint32_t childCount,
                            const SamplingParams &params, SamplingRng &rng, uint32_t *outToken) {
  params.validate();
  if (childCount == 0) {
    *outToken = sampleRow(logits, row, vocab, params, rng);
    return -1;
  }
  if (params.isGreedy() || params.topK == 1) {
    const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
    float best = -INFINITY;
    uint32_t idx = 0;
    for (uint32_t v = 0; v < vocab; ++v) {
      if (l[v] > best) best = l[v], idx = v;
    }
    *outToken = idx;
    for (uint32_t j = 0; j < childCount; ++j)
      if (children[j] == idx) return int(j);
    return -1;
  }

  // Deduplicate children defensively.
  uint32_t uniq[16];
  uint32_t uniqCount = 0;
  for (uint32_t j = 0; j < childCount && uniqCount < 16u; ++j) {
    bool dup = false;
    for (uint32_t k = 0; k < uniqCount; ++k)
      if (uniq[k] == children[j]) dup = true;
    if (!dup) uniq[uniqCount++] = children[j];
  }

  if (isPureTempOrMinP(params, vocab) && vocab % 4 == 0) {
    // Draw independent uniforms up front so one GPU dispatch yields exact sumIn,
    // exact sumOut, and an independent exact bonus draw from p(. | V \ C).
    const double uAccept = rng.nextDouble();
    const float uBonus = std::min(float(rng.nextDouble()), 0.99999994f);
    dispatchExtract(logits, row, vocab, params, -INFINITY, 0, uniq, uniqCount, uBonus, true);
    const auto *st = reinterpret_cast<const RowStats *>(statsBuf_.host);
    const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
    const double dZMax = double(st->zMax);
    const double invT = 1.0 / double(params.temperature);
    const double minP = double(params.minP);

    double childW[16] = {};
    double sumIn = 0.0;
    for (uint32_t j = 0; j < uniqCount; ++j) {
      const uint32_t tok = uniq[j];
      const double w = std::exp((double(l[tok]) - dZMax) * invT);
      if (params.minP == 0.0f || w >= minP || tok == st->argmax) {
        childW[j] = w;
        sumIn += w;
      }
    }
    const double sumOut = double(st->sumOut);
    const double total = sumIn + sumOut;
    if (total > 0.0) {
      const double draw = uAccept * total;
      if (draw < sumIn || !(sumOut > 0.0)) {
        double target = draw;
        if (target >= sumIn) target = rng.nextDouble() * sumIn;
        double cum = 0.0;
        int lastPos = -1;
        for (uint32_t j = 0; j < uniqCount; ++j) {
          if (childW[j] <= 0.0) continue;
          lastPos = int(j);
          cum += childW[j];
          if (cum > target) {
            *outToken = uniq[j];
            for (uint32_t orig = 0; orig < childCount; ++orig)
              if (children[orig] == *outToken) return int(orig);
            return -1;
          }
        }
        if (lastPos >= 0) {
          *outToken = uniq[lastPos];
          for (uint32_t orig = 0; orig < childCount; ++orig)
            if (children[orig] == *outToken) return int(orig);
          return -1;
        }
      }
      // Bonus token was already sampled on GPU using the independent uBonus.
      *outToken = (st->sumOut > 0.0f) ? st->sampled : st->argmax;
      return -1;
    }
  }

  if (vocab % 4 == 0) {
    const float minOff = minLogitOffsetFor(params);
    const float extOff = (params.minP > 0.0f && params.topK == 0) ? (minOff - 1e-4f) : (-12.0f * params.temperature);
    dispatchExtract(logits, row, vocab, params, extOff, kMaxExtract, nullptr, 0, 0.0f, false);
    const auto *st = reinterpret_cast<const RowStats *>(statsBuf_.host);
    FilteredDistribution dist;
    if (tryBuildExactFromGpu(*st, params, dist)) {
      return sampleTreeNodeFromDistribution(dist, children, childCount, rng, outToken);
    }
    if (params.topK > 0 && st->overflow == 0 && st->count < params.topK) {
      dispatchExtract(logits, row, vocab, params, -18.0f * params.temperature, kMaxExtract, nullptr, 0, 0.0f, false);
      if (tryBuildExactFromGpu(*st, params, dist)) {
        return sampleTreeNodeFromDistribution(dist, children, childCount, rng, outToken);
      }
    }
  }

  const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
  const FilteredDistribution dist = buildFilteredDistributionCpu(l, vocab, params);
  return sampleTreeNodeFromDistribution(dist, children, childCount, rng, outToken);
}

TreeSampleResult Sampler::sampleTree(BufView logits, uint32_t vocab, const uint32_t *tokens, const int32_t *parents,
                                     uint32_t rows, const SamplingParams &params, SamplingRng &rng) {
  TreeSampleResult res;
  res.path.push_back(0);
  while (true) {
    const uint32_t cur = res.path.back();
    uint32_t childRows[16];
    uint32_t childToks[16];
    uint32_t childCount = 0;
    for (uint32_t r = cur + 1; r < rows && childCount < 16u; ++r) {
      if (parents[r] == int32_t(cur)) {
        childRows[childCount] = r;
        childToks[childCount] = tokens[r];
        ++childCount;
      }
    }
    uint32_t picked = 0;
    const int accIdx = sampleTreeNode(logits, cur, vocab, childToks, childCount, params, rng, &picked);
    if (accIdx >= 0) {
      res.path.push_back(childRows[accIdx]);
      continue;
    }
    res.bonusToken = picked;
    break;
  }
  return res;
}

} // namespace q4e
