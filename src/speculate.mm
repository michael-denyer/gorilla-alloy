#include "speculate.hpp"

#include "encoder.hpp"
#include "lookup.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>

namespace q4e {

namespace {

constexpr uint32_t P = DraftModel::kProposals, C = DraftModel::kCandidates, kWidth = DraftModel::kCaptureWidth;

bool isStop(uint32_t token) { return token == 248044 || token == 248046; }

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// Position p's candidate scores after the candidate `pred` of position p - 1
// (position 0's predecessor 0 is the anchor), and their softmax.
void probabilities(const DraftModel::Lattice &l, uint32_t p, uint32_t pred, double *scores, double *q) {
  double top = -INFINITY;
  for (uint32_t c = 0; c < C; ++c) top = std::max(top, scores[c] = double(l.logits[p][c]) + l.edges[p][pred][c]);
  double mass = 0;
  for (uint32_t c = 0; c < C; ++c) mass += q[c] = std::exp(scores[c] - top);
  for (uint32_t c = 0; c < C; ++c) q[c] /= mass;
}

LookupAgreement tokenAgreement(uint32_t token, uint32_t depth, const DraftModel::Lattice &l) {
  if (depth >= P) return LookupAgreement::Unknown;
  if (l.ids[depth][0] == token) return LookupAgreement::Top;
  for (uint32_t c = 1; c < C; ++c)
    if (l.ids[depth][c] == token) return LookupAgreement::Candidate;
  return LookupAgreement::Absent;
}

} // namespace

double expectedExpertsPerLayer(uint32_t verifyRows) {
  // Smooth coupon-collector fit: 256 * (1 - (1 - 8/256)^p), calibrated to
  // E(1)=8.0, E(8)=31.3, E(11)=37.6, E(16)=43.0 with effective correlation exponent.
  if (verifyRows <= 1) return 8.0;
  constexpr double kAlpha = 0.652;
  const double eff = std::pow(double(verifyRows), kAlpha);
  return 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, eff));
}

uint32_t selectAdaptiveRows(const VerifyTree &tree, const TreePolicy &policy, double baseCostRatio,
                            double rowCostRatio) {
  const uint32_t maxT = uint32_t(tree.tokens.size());
  if (!policy.adaptive || maxT <= 2 || tree.estimates.size() != maxT) return maxT;
  const uint32_t minT = std::min(maxT, std::max<uint32_t>(2u, policy.minRows + 1u));
  double cumYield = 0.0;
  for (uint32_t r = 0; r < minT - 1; ++r) cumYield += tree.estimates[r];
  uint32_t bestT = minT;
  double bestScore = -1.0;
  for (uint32_t T = minT; T <= maxT; ++T) {
    cumYield += tree.estimates[T - 1];
    const double expCost = policy.expertCostScale > 0.0f
                               ? double(policy.expertCostScale) * expectedExpertsPerLayer(T)
                               : 0.0;
    const double cost = double(policy.draftOverheadRatio) + baseCostRatio + rowCostRatio * double(T) + expCost;
    const double score = cost > 0.0 ? (cumYield / cost) : 0.0;
    if (score > bestScore) {
      bestScore = score;
      bestT = T;
    }
  }
  return bestT;
}

VerifyTree buildVerify(const DraftModel::Lattice &l, uint32_t anchor, const LookupMatch &match,
                       const LookupAcceptance &acceptance, const TreePolicy &policy) {
  VerifyTree t{{anchor}, {-1}, {0}, {1.0}, 0};
  double scores[C], q[C];
  if (policy.rows == 0) {
    uint32_t pred = 0;
    for (uint32_t p = 0; p < P; ++p) {
      probabilities(l, p, pred, scores, q);
      uint32_t best = 0;
      for (uint32_t c = 1; c < C; ++c)
        if (scores[c] > scores[best]) best = c;
      t.tokens.push_back(l.ids[p][best]);
      t.parents.push_back(int32_t(p));
      t.fromLookup.push_back(0);
      pred = best;
    }
    return t;
  }
  if (policy.rows >= Engine::kMaxRows) throw std::runtime_error("a verify tree takes at most 15 draft rows");

  const uint32_t chainLen =
      (policy.lookupRows > 0 && match.length >= kLookupShortest)
          ? uint32_t(std::min<size_t>({match.tokens.size(), size_t(policy.lookupRows), size_t(policy.rows)}))
          : 0u;
  double chainRates[Engine::kMaxRows] = {};
  for (uint32_t d = 0; d < chainLen; ++d) {
    const LookupAgreement ag = tokenAgreement(match.tokens[d], d, l);
    double r = double(acceptance.rate(match.length, d, ag));
    // When a lookup token is not even in the draft's top-16 candidates, discount
    // it so an edit boundary does not evict a confident draft continuation.
    if (ag == LookupAgreement::Absent) r *= 0.35;
    chainRates[d] = r;
  }

  struct Row {
    uint32_t depth, candIndex;
    double estimate;
    bool onChain;
    bool draftExpanded;
  };
  struct Entry {
    double estimate;
    uint32_t parent, depth, candIndex, token;
    bool fromChain;
  };

  std::vector<Row> rows{{0, 0, 1.0, chainLen > 0, true}};
  std::vector<Entry> entries;

  const auto chance = [&](double x, uint32_t p) {
    x = std::clamp(x, 1e-6, 1 - 1e-6);
    return 1.0 / (1.0 + std::exp(-(policy.slope * std::log(x / (1.0 - x)) + policy.intercepts[p])));
  };

  const auto expandDraft = [&](uint32_t row, uint32_t predCand, double rowEstimate) {
    const Row &r = rows[row];
    if (r.depth >= P) return;
    probabilities(l, r.depth, r.depth ? predCand : 0, scores, q);
    uint32_t order[C];
    std::iota(order, order + C, 0u);
    std::stable_sort(order, order + C, [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
    double left = 1.0, previous = 1.0;
    for (uint32_t k = 0; k < std::min(policy.children, C); ++k) {
      const uint32_t c = order[k];
      const uint32_t tok = l.ids[r.depth][c];
      const double own = std::min({chance(q[c], r.depth), left, previous});
      left -= own;
      previous = own;
      entries.push_back({rowEstimate * own, row, r.depth, c, tok, false});
    }
  };

  expandDraft(0, 0, 1.0);
  if (chainLen > 0) entries.push_back({chainRates[0], 0, 0, 0, match.tokens[0], true});

  while (rows.size() < policy.rows + 1 && !entries.empty()) {
    auto best = entries.begin();
    for (auto it = entries.begin(); it != entries.end(); ++it)
      if (it->estimate > best->estimate) best = it;
    const Entry e = *best;
    entries.erase(best);

    // Deduplicate: a lookup token and a draft candidate can propose the same (parent, token).
    uint32_t existing = 0;
    for (uint32_t r = e.parent + 1; r < rows.size(); ++r)
      if (t.parents[r] == int32_t(e.parent) && t.tokens[r] == e.token) {
        existing = r;
        break;
      }

    if (existing != 0) {
      if (e.fromChain) {
        if (e.depth + 1 < chainLen)
          entries.push_back({e.estimate * chainRates[e.depth + 1], existing, e.depth + 1, 0, match.tokens[e.depth + 1], true});
      } else if (!rows[existing].draftExpanded) {
        rows[existing].candIndex = e.candIndex;
        rows[existing].draftExpanded = true;
        if (e.depth + 1 < P) expandDraft(existing, e.candIndex, e.estimate);
      }
      continue;
    }

    const uint32_t newRow = uint32_t(rows.size());
    const bool onChain = rows[e.parent].onChain && e.depth < chainLen && e.token == match.tokens[e.depth];
    rows.push_back({e.depth + 1, e.candIndex, e.estimate, onChain, !e.fromChain});
    t.tokens.push_back(e.token);
    t.parents.push_back(int32_t(e.parent));
    t.fromLookup.push_back(e.fromChain ? 1 : 0);
    t.estimates.push_back(e.estimate);
    if (e.fromChain) ++t.lookupRows;

    if (e.fromChain) {
      if (e.depth + 1 < chainLen)
        entries.push_back({e.estimate * chainRates[e.depth + 1], newRow, e.depth + 1, 0, match.tokens[e.depth + 1], true});
    } else if (e.depth + 1 < P) {
      expandDraft(newRow, e.candIndex, e.estimate);
    }
  }
  return t;
}

VerifyTree buildTree(const DraftModel::Lattice &l, uint32_t anchor, const TreePolicy &policy) {
  TreePolicy p = policy;
  p.lookupRows = 0;
  return buildVerify(l, anchor, LookupMatch{}, LookupAcceptance{}, p);
}

VerifyTree buildVerify(const DraftModel::Lattice &l, const std::vector<uint32_t> &history, const TreePolicy &policy) {
  LookupMatch match;
  if (policy.lookupRows > 0 && policy.rows > 0) match = lookupChain(history, std::min(policy.lookupRows, policy.rows));
  LookupAcceptance prior;
  return buildVerify(l, history.back(), match, prior, policy);
}

void observeLookup(const DraftModel::Lattice &lattice, const VerifyTree &tree, const LookupMatch &match,
                   const std::vector<uint32_t> &acceptedTokens, LookupAcceptance &acceptance) {
  if (match.length < kLookupShortest || match.tokens.empty()) return;
  std::vector<LookupAgreement> verified;
  uint32_t accepted = 0;
  uint32_t row = 0;
  for (uint32_t d = 0; d < match.tokens.size() && d < acceptedTokens.size(); ++d) {
    uint32_t child = 0;
    for (uint32_t r = row + 1; r < tree.tokens.size(); ++r)
      if (tree.parents[r] == int32_t(row) && tree.tokens[r] == match.tokens[d]) {
        child = r;
        break;
      }
    if (child == 0) break;
    verified.push_back(tokenAgreement(match.tokens[d], d, lattice));
    if (acceptedTokens[d] != match.tokens[d]) break;
    ++accepted;
    row = child;
  }
  if (!verified.empty()) acceptance.observe(match.length, verified, accepted);
}

Speculator::Speculator(Engine &target, DraftModel &draft) : target_(target), draft_(draft) {
  context_ = target.gpu().alloc(uint64_t(Engine::kMaxRows) * kWidth * 4, "draft-context");
}

GenerationStats Speculator::generate(const std::vector<uint32_t> &prompt, uint32_t maxTokens, const TreePolicy &policy,
                                     const std::function<void(uint32_t)> &emit, const SamplingParams &sampling,
                                     uint32_t prefixTokens, const std::function<void()> &onPrefillDone,
                                     const std::function<void()> &beforeChunk) {
  if (prompt.empty()) throw std::runtime_error("an empty prompt");
  if (prefixTokens >= prompt.size()) throw std::runtime_error("prefixTokens must be < prompt.size()");
  sampling.validate();
  const bool sampleMode = !sampling.isGreedy();
  std::unique_ptr<Sampler> sampler;
  if (sampleMode) sampler = std::make_unique<Sampler>(target_.gpu());
  SamplingRng rng(sampling.seed);

  GenerationStats st;
  st.promptTokens = uint32_t(prompt.size());
  st.cachedTokens = prefixTokens;
  const uint32_t newCount = uint32_t(prompt.size()) - prefixTokens;
  const bool usePrefill = newCount >= 33 && Prefill::enabled(target_);
  if (usePrefill && !prefill_) prefill_ = std::make_unique<Prefill>(target_);
  const auto t0 = Clock::now();
  if (prefixTokens == 0) {
    target_.reset();
    draft_.reset();
  } else if (target_.position() != prefixTokens || target_.fold() != 0 || draft_.contextLength() != prefixTokens) {
    throw std::runtime_error("Speculator::generate: prefix state mismatch");
  }
  uint32_t next = 0;
  LookupIndex lookup;
  lookup.append(prompt);
  if (usePrefill) {
    const uint32_t promptLen = uint32_t(prompt.size());
    const uint32_t draftKeepFrom = promptLen > DraftModel::kWindow ? (promptLen - DraftModel::kWindow) : 0u;
    uint32_t draftPos = prefixTokens;
    next = prefill_->ingest(prompt.data(), promptLen, 0,
                            [&](Encoder &enc, BufView captures, uint32_t rows) {
                              const uint32_t skip = draftPos < draftKeepFrom ? std::min(rows, draftKeepFrom - draftPos) : 0u;
                              if (skip > 0u) draft_.advanceContext(skip);
                              for (uint32_t off = skip; off < rows; off += DraftModel::kMaxContextRows) {
                                const uint32_t n = std::min<uint32_t>(DraftModel::kMaxContextRows, rows - off);
                                draft_.addContext(enc, at(captures, uint64_t(off) * DraftModel::kCaptureWidth), n);
                              }
                              draftPos += rows;
                            },
                            prefixTokens, beforeChunk);
    if (sampleMode) next = sampler->sampleRow(target_.s.logits, 0, Engine::kVocab, sampling, rng);
  } else {
    for (size_t i = prefixTokens; i < prompt.size(); i += Engine::kMaxRows) {
      if (beforeChunk) beforeChunk();
      const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, prompt.size() - i));
      target_.begin(prompt.data() + i, rows);
      Encoder enc(target_);
      target_.embed(enc, rows);
      for (uint32_t L = 0; L < Engine::kLayers; ++L) {
        target_.layer(enc, L, rows);
        if (L == 1) enc.flush();
      }
      target_.head(enc, rows);
      draft_.addContext(enc, target_.s.captures, rows);
      enc.finish();
      if (sampleMode && i + rows == prompt.size()) {
        next = sampler->sampleRow(target_.s.logits, rows - 1, Engine::kVocab, sampling, rng);
      } else {
        next = reinterpret_cast<const uint32_t *>(target_.s.argmax.host)[rows - 1];
      }
      target_.accept(rows);
    }
  }
  const auto t1 = Clock::now();
  st.ttft = seconds(t0, t1);
  if (onPrefillDone) {
    if (target_.fold() > 0) target_.flushPending();
    onPrefillDone();
  }
  bool done = maxTokens == 0;
  const auto put = [&](uint32_t token) {
    if (done) return;
    if (isStop(token)) {
      done = st.stopped = true;
      return;
    }
    emit(token);
    done = ++st.generated >= maxTokens;
  };
  put(next);
  lookup.append(next);
  st.firstEmission = st.generated;

  static const bool noDraftAhead = std::getenv("Q4E_NO_DRAFT_AHEAD") && std::getenv("Q4E_NO_DRAFT_AHEAD")[0] == '1';
  const bool useAhead = !sampleMode && draft_.canRunAhead() && !noDraftAhead && !target_.gpu().profiling;
  double adaptiveBase = double(policy.baseCostRatio);
  const double adaptiveSlope = double(policy.rowCostRatio);
  auto trimTree = [&](VerifyTree &tree, double lastDraftMs) {
    if (!policy.adaptive) return;
    (void)lastDraftMs;
    const uint32_t keepT = selectAdaptiveRows(tree, policy, adaptiveBase, adaptiveSlope);
    if (keepT < tree.tokens.size()) {
      tree.tokens.resize(keepT);
      tree.parents.resize(keepT);
      tree.fromLookup.resize(keepT);
      tree.estimates.resize(keepT);
      uint32_t lk = 0;
      for (uint8_t fl : tree.fromLookup) lk += (fl != 0);
      tree.lookupRows = lk;
    }
  };
  auto observeStepCost = [&](uint32_t T, double verifyGpuSec, double draftSec) {
    if (!policy.adaptive || !policy.onlineCost || !(draftSec > 1e-5) || !(verifyGpuSec > 1e-4)) return;
    const double ratio = verifyGpuSec / draftSec;
    if (ratio < 3.0 || ratio > 40.0) return;
    const double expCost = policy.expertCostScale > 0.0f
                               ? double(policy.expertCostScale) * expectedExpertsPerLayer(T)
                               : 0.0;
    const double sampleBase = ratio - adaptiveSlope * double(T) - expCost;
    if (sampleBase > 2.0 && sampleBase < 30.0) adaptiveBase = 0.85 * adaptiveBase + 0.15 * sampleBase;
  };

  if (useAhead) {
    Encoder::AsyncTicket tailTicket;
    Clock::time_point tailWaitStart;
    if (!done && target_.position() + Engine::kMaxRows <= target_.maxContext()) {
      tailWaitStart = Clock::now();
      Encoder enc(target_.gpu());
      draft_.propose(enc, next);
      tailTicket = enc.commitAsync();
    }
    while (!done && target_.position() + Engine::kMaxRows <= target_.maxContext()) {
      tailTicket.wait();
      const auto c1 = Clock::now();
      const double lastDraftSec = seconds(tailWaitStart, c1);
      st.draftTime += lastDraftSec;
      const DraftModel::Lattice lat = draft_.lattice();
      const LookupMatch match = (policy.lookupRows > 0 && policy.rows > 0)
                                    ? lookup.proposals(std::min(policy.lookupRows, policy.rows))
                                    : LookupMatch{};
      VerifyTree tree = buildVerify(lat, next, match, lookupAcceptance_, policy);
      trimTree(tree, lastDraftSec * 1e3);
      const auto c2 = Clock::now();
      const uint32_t rows = uint32_t(tree.tokens.size());

      target_.begin(tree.tokens.data(), rows, tree.parents.data());
      Encoder vEnc(target_);
      target_.embed(vEnc, rows);
      for (uint32_t L = 0; L < Engine::kLayers; ++L) {
        target_.layer(vEnc, L, rows);
        if (L == 1) vEnc.flush();
      }
      target_.head(vEnc, rows);
      Encoder::AsyncTicket verifyTicket = vEnc.commitAsync();

      // Submit the next cycle's full draft immediately behind verify while the
      // GPU is still running target layers 0..39.
      const uint32_t rem = maxTokens > st.generated ? (maxTokens - st.generated) : 0u;
      const uint32_t maxAccept = std::min<uint32_t>(rows, 1u + rem);
      Encoder::AsyncTicket nextTail;
      if (target_.position() + Engine::kMaxRows <= target_.maxContext()) {
        Encoder tEnc(target_.gpu());
        draft_.proposeAhead(tEnc, target_.s.argmax, target_.s.captures, target_.embedding.view, tree.tokens.data(),
                            tree.parents.data(), rows, maxAccept);
        nextTail = tEnc.commitAsync();
      }

      const double verifyGpu = verifyTicket.wait();
      observeStepCost(rows, verifyGpu, lastDraftSec);
      const auto *am = reinterpret_cast<const uint32_t *>(target_.s.argmax.host);
      std::vector<uint32_t> path{0};
      for (bool grew = true; grew && path.size() < maxAccept;) {
        grew = false;
        const uint32_t pick = am[path.back()];
        if (isStop(pick)) break;
        for (uint32_t r = path.back() + 1; r < rows && !grew; ++r)
          if (tree.parents[r] == int32_t(path.back()) && tree.tokens[r] == pick) {
            path.push_back(r);
            grew = true;
          }
      }
      target_.accept(path);
      draft_.advanceContext(uint32_t(path.size()));
      const auto c3 = Clock::now();
      st.verifyGpuTime += verifyGpu;
      st.buildTime += seconds(c1, c2);
      st.verifyTime += seconds(c2, c3);
      ++st.cycles;
      st.lookupCycles += tree.lookupRows > 0;
      for (const uint32_t r : path) st.lookupAccepted += (r < tree.fromLookup.size() && tree.fromLookup[r] != 0);
      st.drafted += rows - 1;
      st.accepted += uint32_t(path.size()) - 1;
      std::vector<uint32_t> emitted;
      emitted.reserve(path.size());
      for (size_t d = 1; d < path.size(); ++d) {
        const uint32_t tok = tree.tokens[path[d]];
        emitted.push_back(tok);
        put(tok);
      }
      next = am[path.back()];
      emitted.push_back(next);
      put(next);
      observeLookup(lat, tree, match, emitted, lookupAcceptance_);
      lookup.append(emitted);
      tailWaitStart = Clock::now();
      tailTicket = std::move(nextTail);
    }
    st.decode = seconds(t1, Clock::now());
    // Ensure any speculative tail command buffer has finished before returning.
    if (tailTicket.valid()) tailTicket.wait();
    return st;
  }

  std::vector<uint32_t> pending; // rows of the last verify the draft has not taken as context
  while (!done && target_.position() + Engine::kMaxRows <= target_.maxContext()) {
    const auto c0 = Clock::now();
    Encoder enc(target_.gpu());
    if (!pending.empty()) {
      GatherArgs g{};
      g.width = kWidth;
      std::copy(pending.begin(), pending.end(), g.rows);
      enc.dispatchThreads("draft_gather", {target_.s.captures, context_}, MTLSizeMake(kWidth, pending.size(), 1),
                          MTLSizeMake(256, 1, 1), &g, sizeof g);
      draft_.addContext(enc, context_, uint32_t(pending.size()));
    }
    draft_.propose(enc, next);
    enc.finish();
    const auto c1 = Clock::now();
    const double lastDraftSec = seconds(c0, c1);
    const DraftModel::Lattice lat = draft_.lattice();
    const LookupMatch match = (policy.lookupRows > 0 && policy.rows > 0)
                                  ? lookup.proposals(std::min(policy.lookupRows, policy.rows))
                                  : LookupMatch{};
    VerifyTree tree = buildVerify(lat, next, match, lookupAcceptance_, policy);
    trimTree(tree, lastDraftSec * 1e3);
    const auto c2 = Clock::now();
    const uint32_t rows = uint32_t(tree.tokens.size());
    const std::vector<uint32_t> greedy = target_.forward(tree.tokens.data(), rows, tree.parents.data());
    const uint32_t rem = maxTokens > st.generated ? (maxTokens - st.generated) : 0u;
    const uint32_t maxAccept = std::min<uint32_t>(rows, 1u + rem);
    std::vector<uint32_t> path{0};
    uint32_t bonusToken = 0;
    if (!sampleMode) {
      for (bool grew = true; grew && path.size() < maxAccept;) {
        grew = false;
        const uint32_t pick = greedy[path.back()];
        if (isStop(pick)) break;
        for (uint32_t r = path.back() + 1; r < rows && !grew; ++r)
          if (tree.parents[r] == int32_t(path.back()) && tree.tokens[r] == pick) {
            path.push_back(r);
            grew = true;
          }
      }
      bonusToken = greedy[path.back()];
    } else {
      const TreeSampleResult sr = sampler->sampleTree(target_.s.logits, Engine::kVocab, tree.tokens.data(),
                                                      tree.parents.data(), rows, sampling, rng);
      path = sr.path;
      bonusToken = sr.bonusToken;
      for (size_t d = 1; d < path.size(); ++d) {
        if (isStop(tree.tokens[path[d]])) {
          bonusToken = tree.tokens[path[d]];
          path.resize(d);
          break;
        }
      }
      if (path.size() > maxAccept) path.resize(maxAccept);
    }
    target_.accept(path);
    observeStepCost(rows, target_.lastGpuSeconds(), lastDraftSec);
    st.verifyGpuTime += target_.lastGpuSeconds();
    st.draftTime += lastDraftSec;
    st.buildTime += seconds(c1, c2);
    st.verifyTime += seconds(c2, Clock::now());
    ++st.cycles;
    st.lookupCycles += tree.lookupRows > 0;
    for (const uint32_t r : path) st.lookupAccepted += (r < tree.fromLookup.size() && tree.fromLookup[r] != 0);
    st.drafted += rows - 1;
    st.accepted += uint32_t(path.size()) - 1;
    std::vector<uint32_t> emitted;
    emitted.reserve(path.size());
    for (size_t d = 1; d < path.size(); ++d) {
      const uint32_t tok = tree.tokens[path[d]];
      emitted.push_back(tok);
      put(tok);
    }
    next = bonusToken;
    emitted.push_back(next);
    put(next);
    observeLookup(lat, tree, match, emitted, lookupAcceptance_);
    lookup.append(emitted);
    pending = path;
  }
  if (!pending.empty()) {
    Encoder enc(target_.gpu());
    GatherArgs g{};
    g.width = kWidth;
    std::copy(pending.begin(), pending.end(), g.rows);
    enc.dispatchThreads("draft_gather", {target_.s.captures, context_}, MTLSizeMake(kWidth, pending.size(), 1),
                        MTLSizeMake(256, 1, 1), &g, sizeof g);
    draft_.addContext(enc, context_, uint32_t(pending.size()));
    enc.finish();
    pending.clear();
  }
  st.decode = seconds(t1, Clock::now());
  return st;
}

void Speculator::warmup(const TreePolicy &policy) {
  if (target_.maxContext() < 16) return;
  const LookupAcceptance savedAcc = lookupAcceptance_;
  const uint32_t promptLen = target_.maxContext() >= 96 ? 64u : std::min<uint32_t>(16u, target_.maxContext() / 2u);
  const std::vector<uint32_t> dummy(promptLen, 9419u);
  generate(dummy, 8u, policy, [](uint32_t) {});
  target_.reset();
  draft_.reset();
  lookupAcceptance_ = savedAcc;
}

} // namespace q4e
