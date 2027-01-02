#include "speculate.hpp"

#include "encoder.hpp"
#include "lookup.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace q4e {

namespace {

static_assert(kMaxVerifyRows == Engine::kMaxRows);

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// The head and the sampler name no token when no logit of a row is a number, as with damaged weights.
void requireToken(uint32_t token) {
  if (token >= Engine::kVocab) throw std::runtime_error("no logit of the model is a number");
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

} // namespace

Speculator::Speculator(Engine &target, DraftModel &draft) : target_(target), draft_(draft) {
  target_.setCaptureLayers(draft_.captureLayers());
}

GenerationStats Speculator::generate(const std::vector<uint32_t> &prompt, uint32_t maxTokens, const TreePolicy &policy,
                                     const std::function<bool(uint32_t)> &emit, const SamplingParams &sampling,
                                     uint32_t prefixTokens, const std::function<void()> &onPrefillDone,
                                     const std::function<bool()> &beforeChunk) {
  if (prompt.empty()) throw std::runtime_error("an empty prompt");
  if (prefixTokens >= prompt.size()) throw std::runtime_error("prefixTokens must be < prompt.size()");
  sampling.validate();
  const bool sampleMode = !sampling.isGreedy();
  const Logits logits = sampleMode ? Logits::All : Logits::None;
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
  const bool useLookup = policy.lookupRows > 0 && policy.rows > 0;
  if (useLookup) lookup.append(prompt);
  if (usePrefill) {
    const uint32_t promptLen = uint32_t(prompt.size());
    const auto first = prefill_->ingest(
        prompt.data(), promptLen, 0,
        [&](Encoder &enc, BufView captures, uint32_t rows) {
          draft_.addContext(enc, captures, rows, promptLen - draft_.contextLength() - rows);
        },
        prefixTokens, beforeChunk, logits);
    st.cancelled = !first;
    if (st.cancelled) return st;
    next = *first;
    if (sampleMode) next = sampler_->sampleRow(target_.s.logits, 0, Engine::kVocab, sampling, rng);
  } else {
    for (size_t i = prefixTokens; i < prompt.size(); i += Engine::kMaxRows) {
      st.cancelled = beforeChunk && !beforeChunk();
      if (st.cancelled) return st;
      const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, prompt.size() - i));
      const bool isLast = i + rows == prompt.size();
      Encoder enc(target_);
      target_.encode(enc, prompt.data() + i, rows, nullptr, isLast ? logits : Logits::None);
      draft_.addContext(enc, target_.s.captures, rows);
      enc.finish();
      if (sampleMode && isLast) {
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
  requireToken(next);
  put(next);
  if (useLookup) lookup.append(next);
  st.firstEmission = st.generated;

  // Each cycle verifies a tree of the draft's proposal in one step of the target and commits the
  // path the target agrees with. Greedy decoding and pure temperature/min-p sampling both write
  // target_.s.argmax inside the verify CB so the draft overlaps behind verify via proposeAhead;
  // top-k/top-p pre-extracts all rows in the verify CB before walking the tree on CPU so exact
  // single-token RNG skips are preserved.
  const bool batchSample = sampleMode && Sampler::canBatchSample(sampling, Engine::kVocab);
  const bool batchExtract = sampleMode && Sampler::canBatchExtract(sampling, Engine::kVocab);
  while (!done && target_.position() + Engine::kMaxRows <= target_.maxContext()) @autoreleasepool {
    const auto c0 = Clock::now();
    const DraftModel::Lattice lat = draft_.propose(next);
    const auto c1 = Clock::now();
    const LookupMatch match = useLookup ? lookup.proposals(std::min(policy.lookupRows, policy.rows)) : LookupMatch{};
    // All rows of a step use the same kind of attention. A tree with rows on both sides of the position where plain
    // decoding changes from dense to sparse attention would round its first rows in another way than plain decoding.
    static_assert(kVerifyQsaThreshold == kQsaThreshold);
    const uint32_t deepest = maxVerifyDepth(target_.position());
    const VerifyTree tree = buildVerify(lat, next, match, lookupAcceptance_, policy, deepest, sampleMode);
    const auto c2 = Clock::now();
    const uint32_t rows = uint32_t(tree.tokens.size());
    const uint32_t maxAccept = 1 + std::min(rows - 1, maxTokens - st.generated);

    Encoder verify(target_);
    target_.encode(verify, tree.tokens.data(), rows, tree.parents.data(), logits);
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
    st.draftTime += seconds(c0, c1);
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
    requireToken(following);
    emitted.push_back(next = following);
    for (const uint32_t token : emitted) put(token);
    if (useLookup) {
      observeLookup(lat, tree, match, emitted, lookupAcceptance_);
      lookup.append(emitted);
    }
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
