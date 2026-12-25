#include "speculate.hpp"

#include "encoder.hpp"
#include "lookup.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace q4e {

namespace {

constexpr uint32_t P = DraftModel::kProposals, C = DraftModel::kCandidates;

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

// The longest path along which each row holds the target's own next token and no stop token, and the token after it.
TreeSampleResult greedyPath(const VerifyTree &tree, uint32_t most, const uint32_t *next) {
  std::vector<uint32_t> path(tree.tokens.size());
  path.resize(acceptedPath(uint32_t(path.size()), most, tree.tokens.data(), tree.parents.data(), next, path.data()));
  const uint32_t following = next[path.back()];
  return {std::move(path), following};
}

// The sampled path up to a stop token, which then follows it, and at most `most` rows of it.
TreeSampleResult samplePath(const VerifyTree &tree, uint32_t most, TreeSampleResult sampled) {
  auto &[path, following] = sampled;
  for (size_t d = 1; d < path.size(); ++d)
    if (isStopToken(tree.tokens[path[d]])) {
      following = tree.tokens[path[d]];
      path.resize(d);
    }
  if (path.size() > most) path.resize(most);
  return sampled;
}

LookupAgreement tokenAgreement(uint32_t token, uint32_t depth, const DraftModel::Lattice &l) {
  if (depth >= P) return LookupAgreement::Unknown;
  if (l.ids[depth][0] == token) return LookupAgreement::Top;
  for (uint32_t c = 1; c < C; ++c)
    if (l.ids[depth][c] == token) return LookupAgreement::Candidate;
  return LookupAgreement::Absent;
}

} // namespace

uint32_t selectAdaptiveRows(const VerifyTree &tree, const TreePolicy &policy, double baseCostRatio) {
  if (!policy.cost.adaptive || tree.estimates.size() != tree.tokens.size()) return uint32_t(tree.tokens.size());
  return selectAdaptiveRows(tree.estimates, policy.cost, baseCostRatio);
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

Speculator::Speculator(Engine &target, DraftModel &draft) : target_(target), draft_(draft) {}

GenerationStats Speculator::generate(const std::vector<uint32_t> &prompt, uint32_t maxTokens, const TreePolicy &policy,
                                     const std::function<bool(uint32_t)> &emit, const SamplingParams &sampling,
                                     uint32_t prefixTokens, const std::function<void()> &onPrefillDone,
                                     const std::function<bool()> &beforeChunk) {
  if (prompt.empty()) throw std::runtime_error("an empty prompt");
  if (prefixTokens >= prompt.size()) throw std::runtime_error("prefixTokens must be < prompt.size()");
  sampling.validate();
  const bool sampleMode = !sampling.isGreedy() && sampling.topK != 1;
  if (sampleMode && !sampler_) sampler_ = std::make_unique<Sampler>(target_.gpu());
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
    const auto first = prefill_->ingest(
        prompt.data(), promptLen, 0,
        [&](Encoder &enc, BufView captures, uint32_t rows) {
          draft_.addContext(enc, captures, rows, promptLen - draft_.contextLength() - rows);
        },
        prefixTokens, beforeChunk);
    st.cancelled = !first;
    if (st.cancelled) return st;
    next = *first;
    if (sampleMode) next = sampler_->sampleRow(target_.s.logits, 0, Engine::kVocab, sampling, rng);
  } else {
    for (size_t i = prefixTokens; i < prompt.size(); i += Engine::kMaxRows) {
      st.cancelled = beforeChunk && !beforeChunk();
      if (st.cancelled) return st;
      const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, prompt.size() - i));
      Encoder enc(target_);
      target_.encode(enc, prompt.data() + i, rows);
      draft_.addContext(enc, target_.s.captures, rows);
      enc.finish();
      if (sampleMode && i + rows == prompt.size()) {
        next = sampler_->sampleRow(target_.s.logits, rows - 1, Engine::kVocab, sampling, rng);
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
    if (isStopToken(token)) {
      done = st.stopped = true;
      return;
    }
    st.cancelled = !emit(token);
    done = ++st.generated >= maxTokens || st.cancelled;
  };
  put(next);
  lookup.append(next);
  st.firstEmission = st.generated;

  double adaptiveBase = double(policy.cost.baseCostRatio);
  auto trimTree = [&](VerifyTree &tree) {
    if (!policy.cost.adaptive) return;
    const uint32_t keepT = selectAdaptiveRows(tree, policy, adaptiveBase);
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
    if (!policy.cost.adaptive || !policy.onlineCost) return;
    bool accepted = false;
    adaptiveBase = updateAdaptiveBase(adaptiveBase, policy.cost, T, verifyGpuSec, draftSec, &accepted);
    if (!accepted) ++st.onlineCostRejected;
  };

  // Each cycle verifies a tree of the draft's proposal in one step of the target and commits the
  // path the target agrees with. Greedy decoding and pure temperature/min-p sampling both write
  // target_.s.argmax inside the verify CB so the draft overlaps behind verify via proposeAhead;
  // top-k/top-p pre-extracts all rows in the verify CB before walking the tree on CPU so exact
  // single-token RNG skips are preserved.
  const bool batchSample = sampleMode && Sampler::canBatchSample(sampling, Engine::kVocab);
  const bool batchExtract = sampleMode && Sampler::canBatchExtract(sampling, Engine::kVocab);
  while (!done && target_.position() + Engine::kMaxRows <= target_.maxContext()) {
    const auto c0 = Clock::now();
    const DraftModel::Lattice lat = draft_.propose(next);
    const auto c1 = Clock::now();
    const double draftSec = seconds(c0, c1);
    const LookupMatch match = (policy.lookupRows > 0 && policy.rows > 0)
                                  ? lookup.proposals(std::min(policy.lookupRows, policy.rows))
                                  : LookupMatch{};
    VerifyTree tree = buildVerify(lat, next, match, lookupAcceptance_, policy);
    trimTree(tree);
    const auto c2 = Clock::now();
    const uint32_t rows = uint32_t(tree.tokens.size());
    const uint32_t maxAccept = 1 + std::min(rows - 1, maxTokens - st.generated);

    Encoder verify(target_);
    target_.encode(verify, tree.tokens.data(), rows, tree.parents.data());
    if (batchSample) {
      uint32_t maxDepth = 0;
      const StepTree &stepTree = target_.step();
      for (uint32_t r = 0; r < rows; ++r) maxDepth = std::max(maxDepth, stepTree.depth[r]);
      float depthU[Engine::kMaxRows] = {};
      SamplingRng peekRng = rng;
      for (uint32_t d = 0; d <= maxDepth; ++d) depthU[d] = std::min(float(peekRng.nextDouble()), 0.99999994f);
      float rowU[Engine::kMaxRows] = {};
      for (uint32_t r = 0; r < rows; ++r) rowU[r] = depthU[stepTree.depth[r]];
      sampler_->encodeBatchSample(verify, target_.s.logits, target_.s.argmax, 0, rows, Engine::kVocab, sampling, rowU);
    } else if (batchExtract) {
      sampler_->encodeBatchExtract(verify, target_.s.logits, 0, rows, Engine::kVocab, sampling);
    }
    const Encoder::AsyncTicket verifying = verify.commitAsync();
    const DraftModel::VerifyStep step{target_.s.argmax, target_.s.captures, tree.tokens.data(), tree.parents.data(),
                                      rows};
    if (!sampleMode || batchSample) draft_.proposeAhead(step, maxAccept);
    const double verifyGpu = verifying.wait();
    observeStepCost(rows, verifyGpu, draftSec);

    TreeSampleResult sampled;
    if (!sampleMode || batchSample) {
      sampled = greedyPath(tree, maxAccept, reinterpret_cast<const uint32_t *>(target_.s.argmax.host));
      if (batchSample) {
        for (size_t i = 0; i < sampled.path.size(); ++i) rng.nextDouble();
      }
    } else if (batchExtract) {
      sampled = samplePath(tree, maxAccept,
                           sampler_->sampleTreePreextracted(target_.s.logits, Engine::kVocab, tree.tokens.data(),
                                                            tree.parents.data(), rows, sampling, rng));
    } else {
      sampled = samplePath(tree, maxAccept,
                           sampler_->sampleTree(target_.s.logits, Engine::kVocab, tree.tokens.data(),
                                                tree.parents.data(), rows, sampling, rng));
    }
    const auto &[path, following] = sampled;
    target_.accept(path);
    draft_.accept(step, path);
    st.draftTime += draftSec;
    st.buildTime += seconds(c1, c2);
    st.verifyTime += seconds(c2, Clock::now());
    st.verifyGpuTime += verifyGpu;
    ++st.cycles;
    st.lookupCycles += tree.lookupRows > 0;
    for (const uint32_t r : path) st.lookupAccepted += (r < tree.fromLookup.size() && tree.fromLookup[r] != 0);
    st.drafted += rows - 1;
    st.accepted += uint32_t(path.size()) - 1;
    std::vector<uint32_t> emitted;
    emitted.reserve(path.size());
    for (size_t d = 1; d < path.size(); ++d) emitted.push_back(tree.tokens[path[d]]);
    emitted.push_back(next = following);
    for (const uint32_t token : emitted) put(token);
    observeLookup(lat, tree, match, emitted, lookupAcceptance_);
    lookup.append(emitted);
  }
  st.decode = seconds(t1, Clock::now());
  draft_.finish(); // the last rows' context, or a proposal that no cycle uses
  return st;
}

void Speculator::warmup(const TreePolicy &policy) {
  if (target_.maxContext() < 16) return;
  const LookupAcceptance savedAcc = lookupAcceptance_;
  const uint32_t promptLen = target_.maxContext() >= 96 ? 64u : std::min<uint32_t>(16u, target_.maxContext() / 2u);
  const std::vector<uint32_t> dummy(promptLen, 9419u);
  generate(dummy, 8u, policy, [](uint32_t) { return true; });
  target_.reset();
  draft_.reset();
  lookupAcceptance_ = savedAcc;
}

} // namespace q4e
