#include "sampling.hpp"

#include "encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace q4e {

namespace {

inline bool isPureTempOrMinP(const SamplingParams &p, uint32_t vocab) {
  return (p.topK == 0 || p.topK >= vocab) && p.topP >= 1.0f;
}

inline float minLogitOffsetFor(const SamplingParams &p) {
  return (p.minP > 0.0f) ? (p.temperature * std::log(p.minP)) : -INFINITY;
}

inline float extractOffsetFor(const SamplingParams &p) {
  const float minOff = minLogitOffsetFor(p);
  const float margin = 1e-4f * std::max(1.0f, std::fabs(minOff));
  return (p.minP > 0.0f && p.topK == 0) ? (minOff - margin) : (-12.0f * p.temperature);
}

template <class DrawRow>
TreeSampleResult walkTree(const uint32_t *tokens, const int32_t *parents, uint32_t rows, DrawRow &&drawRow) {
  TreeSampleResult res;
  if (rows == 0) return res;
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
    const uint32_t picked = drawRow(cur);
    const uint32_t *begin = childToks, *end = childToks + childCount;
    const uint32_t *it = std::find(begin, end, picked);
    if (it != end) {
      res.path.push_back(childRows[it - begin]);
      continue;
    }
    res.bonusToken = picked;
    break;
  }
  return res;
}

} // namespace

Sampler::Sampler(Gpu &gpu) : gpu_(gpu) {
  statsBuf_ = gpu_.alloc(uint64_t(Engine::kMaxRows) * sizeof(RowStats), "sampling-stats");
  candsBuf_ = gpu_.alloc(uint64_t(Engine::kMaxRows) * kMaxExtract * sizeof(Cand), "sampling-cands");
  splitBuf_ = gpu_.alloc(uint64_t(Engine::kMaxRows) * 256u, "sampling-splits");
  dummyOutTok_ = gpu_.alloc(uint64_t(Engine::kMaxRows) * sizeof(uint32_t), "sampling-out-tok");
}

bool Sampler::canBatchSample(const SamplingParams &params, uint32_t vocab) {
  return !params.isGreedy() && std::isfinite(1.0f / params.temperature) && vocab % 4 == 0 &&
         isPureTempOrMinP(params, vocab);
}

bool Sampler::canBatchExtract(const SamplingParams &params, uint32_t vocab) {
  return !params.isGreedy() && std::isfinite(1.0f / params.temperature) && vocab % 4 == 0 &&
         !isPureTempOrMinP(params, vocab);
}

void Sampler::encodePass(Encoder &enc, BufView logits, BufView outTokens, bool writeArgmax, uint32_t row0,
                         uint32_t rows, uint32_t vocab, const SamplingParams &params, float extractOffset,
                         uint32_t maxExtract, const float *rowU, bool needSample) {
  if (rows == 0 || rows > Engine::kMaxRows) throw std::runtime_error("sampling: rows must be in 1..16");
  SampleArgs a{};
  a.vocab = vocab;
  a.temperature = params.temperature;
  a.invTemp = 1.0f / params.temperature;
  a.minLogitOffset = minLogitOffsetFor(params);
  a.extractOffset = extractOffset;
  a.maxExtract = maxExtract;
  a.row0 = row0;
  a.needSample = needSample ? 1u : 0u;
  a.writeArgmax = writeArgmax ? 1u : 0u;
  if (rowU) {
    for (uint32_t r = 0; r < rows; ++r) a.u[r] = rowU[r];
  }

  enc.dispatch("sampling_pass1_max", {logits, splitBuf_}, MTLSizeMake(kSampleSplits, rows, 1), MTLSizeMake(256, 1, 1),
               &a, sizeof a);
  enc.dispatch("sampling_pass2_sum_extract", {logits, splitBuf_, candsBuf_}, MTLSizeMake(kSampleSplits, rows, 1),
               MTLSizeMake(256, 1, 1), &a, sizeof a);
  enc.dispatch("sampling_pass3_finish", {logits, splitBuf_, statsBuf_, outTokens}, MTLSizeMake(1, rows, 1),
               MTLSizeMake(256, 1, 1), &a, sizeof a);
}

void Sampler::encodeBatchSample(Encoder &enc, BufView logits, BufView outTokens, uint32_t row0, uint32_t rows,
                                uint32_t vocab, const SamplingParams &params, const float *rowU) {
  encodePass(enc, logits, outTokens, true, row0, rows, vocab, params, -INFINITY, 0, rowU, true);
}

void Sampler::encodeBatchExtract(Encoder &enc, BufView logits, uint32_t row0, uint32_t rows, uint32_t vocab,
                                 const SamplingParams &params) {
  encodePass(enc, logits, dummyOutTok_, false, row0, rows, vocab, params, extractOffsetFor(params), kMaxExtract,
             nullptr, false);
}

void Sampler::dispatchExtract(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                              float extractOffset, uint32_t maxExtract, float u, bool needSample) {
  Encoder enc(gpu_);
  encodePass(enc, logits, dummyOutTok_, false, row, 1, vocab, params, extractOffset, maxExtract, &u, needSample);
  enc.finish();
}

bool Sampler::tryBuildExactFromGpu(const RowStats &stats, const Cand *raw, uint32_t vocab, float extractOffset,
                                   const SamplingParams &params, FilteredDistribution &out) const {
  if (stats.overflow != 0) return false;

  std::vector<CandPair> cands;
  cands.reserve(stats.count);
  for (uint32_t i = 0; i < stats.count; ++i) cands.push_back({raw[i].id, raw[i].logit});
  if (stats.argmax >= vocab) { // No logit is a number, so the row names no token. The CPU fallback would pick token 0.
    out = finalizeFromCandidates(cands, stats.argmax, stats.zMax, params, vocab);
    return true;
  }

  // For top-k + top-p (no min-p) when fewer than topK tokens exceeded extCut,
  // use the exact sandwich bound W_ext <= W_K <= W_all: if the nucleus cutoff
  // index is invariant over [W_ext, W_all], the result is 100% exact.
  if (params.topK > 0 && stats.count < params.topK) {
    // When min_p is active and extractOffset already lies below minLogitOffset with FP32 safety
    // margin for zMax, every surviving token was extracted even if count < topK.
    const float ulpMargin = 4.0f * std::ldexp(std::max(1.0f, std::fabs(stats.zMax)), -23);
    if (params.minP > 0.0f && minLogitOffsetFor(params) >= extractOffset + std::max(1e-3f, ulpMargin)) {
      out = finalizeFromCandidates(cands, stats.argmax, stats.zMax, params, vocab);
      return true;
    }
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
    const double wAll = double(stats.sumOut);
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
    const double total = double(stats.sumOut);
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

  // Note: when minP > 0 and extractOffset covers minLogitOffset with margin, or when topK > 0 and count >= topK,
  // finalizeFromCandidates produces the exact filtered distribution.
  if (params.minP > 0.0f && params.topK == 0) {
    const float ulpMargin = 4.0f * std::ldexp(std::max(1.0f, std::fabs(stats.zMax)), -23);
    if (minLogitOffsetFor(params) < extractOffset + ulpMargin) return false;
  }
  out = finalizeFromCandidates(cands, stats.argmax, stats.zMax, params, vocab);
  return true;
}

uint32_t Sampler::samplePreextractedRow(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                                        SamplingRng &rng) {
  const auto *statsAll = reinterpret_cast<const RowStats *>(statsBuf_.host);
  const auto *candsAll = reinterpret_cast<const Cand *>(candsBuf_.host);
  const RowStats st = statsAll[row];
  FilteredDistribution dist;
  const float extOff = extractOffsetFor(params);
  if (tryBuildExactFromGpu(st, candsAll + size_t(row) * kMaxExtract, vocab, extOff, params, dist))
    return sampleFromDistribution(dist, rng);

  // Rare fallback: widen the logit window on GPU for this single row, or fall back to CPU.
  if (params.topK > 0 && st.overflow == 0 && st.count < params.topK) {
    // Note: dispatchExtract overwrites slot 0 of statsBuf_/candsBuf_, which is safe because
    // row 0 was already visited before any later row in the tree walk.
    const float wideOff = -18.0f * params.temperature;
    dispatchExtract(logits, row, vocab, params, wideOff, kMaxExtract, 0.0f, false);
    if (tryBuildExactFromGpu(statsAll[0], candsAll, vocab, wideOff, params, dist))
      return sampleFromDistribution(dist, rng);
  }
  const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
  return sampleFromLogitsCpu(l, vocab, params, rng);
}

TreeSampleResult Sampler::sampleTreePreextracted(BufView logits, uint32_t vocab, const uint32_t *tokens,
                                                 const int32_t *parents, uint32_t rows, const SamplingParams &params,
                                                 SamplingRng &rng) {
  return walkTree(tokens, parents, rows,
                  [&](uint32_t cur) { return samplePreextractedRow(logits, cur, vocab, params, rng); });
}

uint32_t Sampler::sampleRow(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                            SamplingRng &rng) {
  params.validate();
  if (params.isGreedy()) {
    const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
    float best = -INFINITY;
    uint32_t idx = 0;
    for (uint32_t v = 0; v < vocab; ++v) {
      if (l[v] > best) best = l[v], idx = v;
    }
    return idx;
  }

  if (isPureTempOrMinP(params, vocab) && std::isfinite(1.0f / params.temperature) && vocab % 4 == 0) {
    const float u = std::min(float(rng.nextDouble()), 0.99999994f);
    dispatchExtract(logits, row, vocab, params, -INFINITY, 0, u, true);
    const auto *st = reinterpret_cast<const RowStats *>(statsBuf_.host);
    if (st->sumOut > 0.0f) return st->sampled;
    return st->argmax;
  }

  if (vocab % 4 == 0 && std::isfinite(1.0f / params.temperature)) {
    const float extOff = extractOffsetFor(params);
    dispatchExtract(logits, row, vocab, params, extOff, kMaxExtract, 0.0f, false);
    const auto *st = reinterpret_cast<const RowStats *>(statsBuf_.host);
    const auto *raw = reinterpret_cast<const Cand *>(candsBuf_.host);
    FilteredDistribution dist;
    if (tryBuildExactFromGpu(*st, raw, vocab, extOff, params, dist)) return sampleFromDistribution(dist, rng);
    // If top-k simply needed a wider logit window (no overflow), retry once on GPU.
    if (params.topK > 0 && st->overflow == 0 && st->count < params.topK) {
      const float wideOff = -18.0f * params.temperature;
      dispatchExtract(logits, row, vocab, params, wideOff, kMaxExtract, 0.0f, false);
      if (tryBuildExactFromGpu(*st, raw, vocab, wideOff, params, dist)) return sampleFromDistribution(dist, rng);
    }
  }

  const float *l = reinterpret_cast<const float *>(logits.host) + size_t(row) * vocab;
  return sampleFromLogitsCpu(l, vocab, params, rng);
}

int Sampler::sampleTreeNode(BufView logits, uint32_t row, uint32_t vocab, const uint32_t *children, uint32_t childCount,
                            const SamplingParams &params, SamplingRng &rng, uint32_t *outToken) {
  *outToken = sampleRow(logits, row, vocab, params, rng);
  const uint32_t *end = children + childCount, *it = std::find(children, end, *outToken);
  return it == end ? -1 : int(it - children);
}

TreeSampleResult Sampler::sampleTree(BufView logits, uint32_t vocab, const uint32_t *tokens, const int32_t *parents,
                                     uint32_t rows, const SamplingParams &params, SamplingRng &rng) {
  return walkTree(tokens, parents, rows, [&](uint32_t cur) { return sampleRow(logits, cur, vocab, params, rng); });
}

} // namespace q4e
