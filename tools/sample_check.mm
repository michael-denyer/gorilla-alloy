// sample_check: verifies that speculation gives the text plain decoding gives, that the
// GPU sampler matches the CPU FP64 reference, and that --seed is deterministic.
// usage: sample_check GGUF METALLIB DRAFT [--n N] [sampling flags]
#include "../src/draft.hpp"
#include "../src/encoder.hpp"
#include "../src/engine.hpp"
#include "../src/kernel_args.h"
#include "../src/safetensors.hpp"
#include "../src/sampling.hpp"
#include "../src/speculate.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace q4e;

namespace {

// Regularized lower incomplete gamma P(a, x) via series expansion (x < a + 1),
// and regularized upper incomplete gamma Q(a, x) via Lentz continued fraction (x >= a + 1).
double gammaPSeries(double a, double x) {
  double sum = 1.0 / a;
  double term = sum;
  for (int n = 1; n < 2000; ++n) {
    term *= x / (a + n);
    sum += term;
    if (std::fabs(term) <= std::fabs(sum) * 1e-14) break;
  }
  return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

double gammaQCF(double a, double x) {
  constexpr double kFpMin = 1e-300;
  double b = x + 1.0 - a;
  double c = 1.0 / kFpMin;
  double d = 1.0 / (b == 0.0 ? kFpMin : b);
  double h = d;
  for (int i = 1; i < 2000; ++i) {
    const double an = -double(i) * (double(i) - a);
    b += 2.0;
    d = an * d + b;
    if (std::fabs(d) < kFpMin) d = kFpMin;
    c = b + an / c;
    if (std::fabs(c) < kFpMin) c = kFpMin;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) <= 1e-14) break;
  }
  return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
}

double chiSquarePValue(double chi2, int df) {
  if (df <= 0) return 1.0;
  if (chi2 <= 0.0) return 1.0;
  const double a = 0.5 * double(df);
  const double x = 0.5 * chi2;
  if (x < a + 1.0) return std::clamp(1.0 - gammaPSeries(a, x), 0.0, 1.0);
  return std::clamp(gammaQCF(a, x), 0.0, 1.0);
}

struct StatResult {
  double chi2 = 0.0;
  int df = 0;
  double pValue = 1.0;
  double tv = 0.0;
  int buckets = 0;
};

// Two-sample homogeneity chi-square and TV distance between two equal-N empirical histograms.
// Pools rare tokens (combined count < 10, so expected count >= 5 per sample).
StatResult compareHistograms(const std::map<uint32_t, uint32_t> &a, const std::map<uint32_t, uint32_t> &b, uint32_t N) {
  std::map<uint32_t, std::pair<double, double>> all;
  for (const auto &[k, v] : a) all[k].first += v;
  for (const auto &[k, v] : b) all[k].second += v;

  double tvSum = 0.0;
  std::vector<std::pair<double, double>> kept;
  std::pair<double, double> other{0.0, 0.0};
  for (const auto &[k, p] : all) {
    tvSum += std::fabs(p.first - p.second);
    if (p.first + p.second >= 10.0) {
      kept.push_back(p);
    } else {
      other.first += p.first;
      other.second += p.second;
    }
  }
  if (other.first + other.second > 0.0) {
    if (other.first + other.second >= 10.0 || kept.empty()) {
      kept.push_back(other);
    } else {
      auto minIt = std::min_element(kept.begin(), kept.end(), [](const auto &x, const auto &y) {
        return (x.first + x.second) < (y.first + y.second);
      });
      minIt->first += other.first;
      minIt->second += other.second;
    }
  }

  StatResult r;
  r.tv = 0.5 * tvSum / double(N);
  r.buckets = int(kept.size());
  r.df = std::max(0, r.buckets - 1);
  double chi2 = 0.0;
  for (const auto &p : kept) {
    const double sum = p.first + p.second;
    if (sum > 0.0) {
      const double diff = p.first - p.second;
      chi2 += (diff * diff) / sum;
    }
  }
  r.chi2 = chi2;
  r.pValue = chiSquarePValue(chi2, r.df);
  return r;
}

// Fast exact synthetic distribution test (tests pure temperature, min-p, top-k,
// top-p, duplicate children, zero-outside-mass edge case, and GPU sampler match).
bool runSyntheticTests(Gpu &gpu, double bonferroniAlpha) {
  std::printf("=== Synthetic sampler & GPU/CPU exactness checks ===\n");
  constexpr uint32_t V = 248320;
  BufView logits = gpu.alloc(uint64_t(V) * 4, "sample-check-logits");
  auto *l = reinterpret_cast<float *>(logits.host);
  SamplingRng gen(0x123456789abcdef0ull);
  // Realistic peaked LLM logit shape: deep background tail + 8 strong head tokens.
  for (uint32_t i = 0; i < V; ++i) l[i] = -14.0f + float(gen.nextDouble()) * 6.0f;
  const uint32_t headToks[8] = {10, 42, 1000, 12345, 50000, 123456, 200000, 248319};
  const float headVals[8] = {5.0f, 4.7f, 4.3f, 3.8f, 3.2f, 2.7f, 2.1f, 1.8f};
  for (int i = 0; i < 8; ++i) l[headToks[i]] = headVals[i];

  Sampler sampler(gpu);
  const std::vector<std::pair<const char *, SamplingParams>> configs = {
      {"T=0.7 pure", {0.7f, 0, 1.0f, 0.0f, 1}},
      {"T=0.7 min_p=0.05", {0.7f, 0, 1.0f, 0.05f, 2}},
      {"T=0.7 top_k=5", {0.7f, 5, 1.0f, 0.0f, 3}},
      {"T=0.7 top_p=0.85", {0.7f, 0, 0.85f, 0.0f, 4}},
      {"T=0.7 k=6 p=0.9 min=0.05", {0.7f, 6, 0.9f, 0.05f, 5}},
      {"T=1.0 top_p=0.95", {1.0f, 0, 0.95f, 0.0f, 6}},
  };

  bool ok = true;
  const uint32_t M = 2000;
  for (const auto &[name, sp] : configs) {
    const FilteredDistribution dist = buildFilteredDistributionCpu(l, V, sp);
    std::map<uint32_t, uint32_t> hPlain, hGpu;
    SamplingRng r1(100 + sp.seed), r2(200 + sp.seed);
    for (uint32_t i = 0; i < M; ++i) ++hPlain[sampleFromDistribution(dist, r1)];
    for (uint32_t i = 0; i < M; ++i) ++hGpu[sampler.sampleRow(logits, 0, V, sp, r2)];
    const StatResult sr = compareHistograms(hPlain, hGpu, M);
    const bool pass = sr.pValue > bonferroniAlpha;
    ok &= pass;
    std::printf("  GPU vs CPU %-24s  chi2=%7.2f df=%3d p=%.5f TV=%.4f  %s\n", name, sr.chi2, sr.df, sr.pValue, sr.tv,
                pass ? "PASS" : "FAIL");
    std::fflush(stdout);
  }

  // Test tree sampling against plain sampling: children that cover part of the
  // distribution, all of it, or repeat a token.
  const std::vector<std::tuple<const char *, SamplingParams, std::vector<uint32_t>>> treeCases = {
      {"tree(3) T=0.7 pure", {0.7f, 0, 1.0f, 0.0f, 11}, {10, 42, 1000}},
      {"tree(5) T=0.7 k=5 (full cover)", {0.7f, 5, 1.0f, 0.0f, 12}, {10, 42, 1000, 12345, 50000}},
      {"tree(dup) T=0.7 p=0.9", {0.7f, 0, 0.9f, 0.0f, 13}, {42, 42, 1000, 10}},
  };
  for (const auto &[name, sp, children] : treeCases) {
    std::map<uint32_t, uint32_t> hPlain, hSpec;
    const FilteredDistribution dist = buildFilteredDistributionCpu(l, V, sp);
    SamplingRng r1(300 + sp.seed), r2(400 + sp.seed);
    for (uint32_t i = 0; i < M; ++i) ++hPlain[sampleFromDistribution(dist, r1)];
    for (uint32_t i = 0; i < M; ++i) {
      uint32_t tok = 0;
      sampler.sampleTreeNode(logits, 0, V, children.data(), uint32_t(children.size()), sp, r2, &tok);
      ++hSpec[tok];
    }
    const StatResult sr = compareHistograms(hPlain, hSpec, M);
    const bool pass = sr.pValue > bonferroniAlpha;
    ok &= pass;
    std::printf("  Tree vs CPU %-23s  chi2=%7.2f df=%3d p=%.5f TV=%.4f  %s\n", name, sr.chi2, sr.df, sr.pValue, sr.tv,
                pass ? "PASS" : "FAIL");
    std::fflush(stdout);
  }

  // Deterministic batch (1..16 rows) vs single-row sampleRow exact parity for both
  // encodeBatchSample (pure temp / min-p) and encodeBatchExtract + sampleTreePreextracted
  // (including a top-k widen-and-retry case where fewer than topK tokens pass -12*T).
  BufView batchLogits = gpu.alloc(uint64_t(Engine::kMaxRows) * V * 4, "sample-check-batch-logits");
  BufView batchOut = gpu.alloc(uint64_t(Engine::kMaxRows) * 4, "sample-check-batch-out");
  auto *bl = reinterpret_cast<float *>(batchLogits.host);
  for (uint32_t r = 0; r < Engine::kMaxRows; ++r) {
    float *row = bl + size_t(r) * V;
    for (uint32_t i = 0; i < V; ++i) row[i] = -30.0f + float(gen.nextDouble()) * 4.0f;
    for (int i = 0; i < 8; ++i) {
      const uint32_t id = (headToks[i] + r * 31337u) % V;
      // Row 3 has only 2 tokens inside -12*T and 6 more inside -18*T to force top-k widen-and-retry.
      row[id] = (r == 3 && i >= 2) ? (5.0f - 10.0f - 0.1f * float(i)) : (headVals[i] - 0.05f * float(r));
    }
  }
  uint32_t batchMismatches = 0;
  const SamplingParams batchSampleCases[] = {{0.7f, 0, 1.0f, 0.0f, 701}, {0.7f, 0, 1.0f, 0.05f, 702}};
  for (const SamplingParams &sp : batchSampleCases) {
    for (uint32_t rows : {1u, 7u, Engine::kMaxRows}) {
      float rowU[Engine::kMaxRows] = {};
      SamplingRng rBatch(sp.seed + rows), rPlain(sp.seed + rows);
      for (uint32_t r = 0; r < rows; ++r) rowU[r] = std::min(float(rBatch.nextDouble()), 0.99999994f);
      std::memset(batchOut.host, 0xA5, Engine::kMaxRows * 4);
      {
        Encoder enc(gpu);
        sampler.encodeBatchSample(enc, batchLogits, batchOut, 0, rows, V, sp, rowU);
        enc.finish();
      }
      const auto *got = reinterpret_cast<const uint32_t *>(batchOut.host);
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t exp = sampler.sampleRow(batchLogits, r, V, sp, rPlain);
        batchMismatches += (got[r] != exp);
      }
    }
  }
  // Pre-extracted chain tree parity (4-node chain hitting row 3's widen-and-retry path).
  const uint32_t chainRows = 16;
  uint32_t chainToks[chainRows];
  int32_t chainParents[chainRows];
  chainToks[0] = 0;
  chainParents[0] = -1;
  for (uint32_t r = 1; r < chainRows; ++r) {
    chainToks[r] = (headToks[0] + (r - 1) * 31337u) % V; // matches top token of row r-1
    chainParents[r] = int32_t(r - 1);
  }
  const SamplingParams extractCases[] = {{0.7f, 40, 0.9f, 0.0f, 801}, {0.7f, 5, 1.0f, 0.0f, 802}};
  for (const SamplingParams &sp : extractCases) {
    for (uint32_t t = 0; t < 8; ++t) {
      {
        Encoder enc(gpu);
        sampler.encodeBatchExtract(enc, batchLogits, 0, chainRows, V, sp);
        enc.finish();
      }
      SamplingRng rPre(sp.seed + t), rTree(sp.seed + t);
      const TreeSampleResult a =
          sampler.sampleTreePreextracted(batchLogits, V, chainToks, chainParents, chainRows, sp, rPre);
      const TreeSampleResult b = sampler.sampleTree(batchLogits, V, chainToks, chainParents, chainRows, sp, rTree);
      batchMismatches += (a.path != b.path || a.bonusToken != b.bonusToken || rPre.nextU64() != rTree.nextU64());
    }
  }
  const bool batchOk = (batchMismatches == 0);
  ok &= batchOk;
  std::printf("  Batch (1..16 rows) vs sampleRow parity: %s (%u mismatches)\n", batchOk ? "PASS" : "FAIL",
              batchMismatches);
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  uint32_t N = 4; // seeds for each prompt and sampling setting
  TreePolicy policy;
  SamplingParams sp;
  sp.temperature = 0.7f;
  sp.topK = 40;
  sp.topP = 0.9f;
  sp.minP = 0.0f;
  sp.seed = 42;

  if (argc < 4) {
    std::fprintf(stderr, "usage: sample_check GGUF METALLIB DRAFT [--n N] [sampling flags]\n");
    return 2;
  }
  for (int i = 4; i + 1 < argc; i += 2) {
    const std::string f = argv[i];
    if (f == "--n") N = uint32_t(std::strtoul(argv[i + 1], nullptr, 10));
    else if (f == "--rows") policy.rows = uint32_t(std::strtoul(argv[i + 1], nullptr, 10));
    else if (f == "--temperature") sp.temperature = std::strtof(argv[i + 1], nullptr);
    else if (f == "--top-k") sp.topK = uint32_t(std::strtoul(argv[i + 1], nullptr, 10));
    else if (f == "--top-p") sp.topP = std::strtof(argv[i + 1], nullptr);
    else if (f == "--min-p") sp.minP = std::strtof(argv[i + 1], nullptr);
    else if (f == "--seed") sp.seed = std::strtoull(argv[i + 1], nullptr, 10);
    else {
      std::fprintf(stderr, "sample_check: unknown flag %s\n", f.c_str());
      return 2;
    }
  }
  sp.validate();

  try {
    Safetensors weights(argv[3]);
    Engine engine(argv[1], argv[2]);
    DraftModel draft(engine.gpu(), weights, engine.model(), engine.embedding);
    Tokenizer tok(engine.model());

    bool allOk = runSyntheticTests(engine.gpu(), 0.001 / 9.0); // Bonferroni over its 9 tests

    std::vector<std::pair<const char *, std::string>> prompts = {
        {"prose", "Explain why the sky is blue."}, // under 33 tokens, so ingested without Prefill
        {"code", "Write a C function int gcd(int a, int b) that returns the greatest common divisor."},
        {"math", "Solve for x: 3x + 7 = 22. Answer concisely."},
    };

    // Seed determinism check on live uncached Speculator::generate.
    std::printf("\n=== Live uncached seed determinism check ===\n");
    Speculator speculator(engine, draft);
    auto runLive = [&](const std::vector<uint32_t> &prompt, const SamplingParams &ssp) {
      std::vector<uint32_t> ids;
      speculator.generate(prompt, 32, policy, [&](uint32_t t) { ids.push_back(t); return true; }, ssp);
      return ids;
    };
    const auto detPrompt = chatTokens(tok, prompts[1].second);
    SamplingParams s1 = sp; s1.seed = 12345;
    SamplingParams s2 = sp; s2.seed = 99999;
    const auto outA = runLive(detPrompt, s1);
    const auto outB = runLive(detPrompt, s1);
    const auto outC = runLive(detPrompt, s2);
    const bool detSame = (outA == outB) && !outA.empty();
    const bool detDiff = (outA != outC);
    allOk &= detSame && detDiff;
    std::printf("  same seed identical: %s (%zu tokens)\n", detSame ? "PASS" : "FAIL", outA.size());
    std::printf("  diff seed distinct : %s\n", detDiff ? "PASS" : "FAIL");
    // GPU memory is never given back, so what a request allocates is lost for good.
    const uint64_t allocated = engine.gpu().allocatedBytes();
    runLive(detPrompt, s1);
    const uint64_t grown = engine.gpu().allocatedBytes() - allocated;
    allOk &= grown == 0;
    std::printf("  memory kept by the next request: %s (%llu bytes)\n", grown ? "FAIL" : "PASS", (unsigned long long)grown);

    // Damaged weights must end a reply with an error, not with invented tokens.
    {
      const BufView norm = engine.finalHyper.norm;
      const BufView damaged = engine.gpu().alloc(norm.bytes, "damaged-norm");
      std::memcpy(damaged.host, norm.host, norm.bytes);
      reinterpret_cast<float *>(damaged.host)[0] = NAN;
      engine.finalHyper.norm = damaged;
      SamplingParams hot, nucleus, all;
      hot.temperature = nucleus.temperature = all.temperature = 0.7f;
      nucleus.topP = all.topP = 0.9f;
      all.topK = 40, all.minP = 0.05f;
      const std::pair<const char *, SamplingParams> settings[] = {
          {"greedy", SamplingParams{}}, {"T", hot}, {"T, top-p", nucleus}, {"T, top-k, top-p, min-p", all}};
      for (const auto &[name, ssp] : settings) {
        size_t emitted = 0;
        std::string error = "none";
        try {
          speculator.generate(detPrompt, 32, policy, [&](uint32_t) { ++emitted; return true; }, ssp);
        } catch (const std::exception &e) {
          error = e.what();
        }
        const bool refused = emitted == 0 && error == "no logit of the model is a number";
        allOk &= refused;
        std::printf("  a norm that is not a number, %s: %s (%zu tokens, error: %s)\n", name, refused ? "PASS" : "FAIL",
                    emitted, error.c_str());
      }
      engine.finalHyper.norm = norm;

      // The same after the first token, when the draft has already started on the next one.
      for (const auto &[name, ssp] : settings) {
        const std::vector<uint32_t> before = runLive(detPrompt, ssp);
        size_t emitted = 0;
        std::string error = "none";
        try {
          speculator.generate(detPrompt, 32, policy, [&](uint32_t) {
            engine.finalHyper.norm = damaged;
            ++emitted;
            return true;
          }, ssp);
        } catch (const std::exception &e) {
          error = e.what();
        }
        engine.finalHyper.norm = norm;
        const bool refused = emitted == 1 && error == "no logit of the model is a number";
        const bool recovered = runLive(detPrompt, ssp) == before;
        allOk &= refused && recovered;
        std::printf("  the same within a reply, %s: %s (%zu tokens, error: %s), next reply: %s\n", name,
                    refused ? "PASS" : "FAIL", emitted, error.c_str(), recovered ? "PASS" : "FAIL");
      }

      const uint32_t outside = Engine::kVocab;
      std::string error = "none";
      engine.reset();
      try {
        engine.forward(&outside, 1);
      } catch (const std::exception &e) {
        error = e.what();
      }
      const bool refused = error == "a step takes only tokens of the vocabulary";
      allOk &= refused;
      std::printf("  a step with a token outside the vocabulary: %s (error: %s)\n", refused ? "PASS" : "FAIL", error.c_str());
    }

    // Plain decoding, one token a step, after the same prompt ingest path.
    Sampler plainSampler(engine.gpu());
    auto runPlain = [&](const std::vector<uint32_t> &prompt, const SamplingParams &ssp) {
      engine.reset();
      SamplingRng rng(ssp.seed);
      uint32_t row = 0; // the logits row after the last token
      if (prompt.size() >= 33 && Prefill::enabled(engine)) {
        Prefill pf(engine);
        pf.ingest(prompt.data(), uint32_t(prompt.size()));
      } else {
        for (size_t i = 0; i < prompt.size(); i += Engine::kMaxRows) {
          const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, prompt.size() - i));
          engine.forward(prompt.data() + i, rows);
          engine.accept(rows);
          row = rows - 1;
        }
      }
      std::vector<uint32_t> ids;
      while (true) {
        const uint32_t nxt = plainSampler.sampleRow(engine.s.logits, row, Engine::kVocab, ssp, rng);
        if (ids.size() == 32 || isStopToken(nxt)) return ids;
        ids.push_back(nxt);
        engine.forward(&nxt, 1);
        engine.accept(1);
        row = 0;
      }
    };

    // A reply that begins with dense attention and changes to sparse attention at kQsaThreshold.
    std::string sky = prompts[0].second;
    while (chatTokens(tok, sky).size() < kQsaThreshold - 16) sky += " " + prompts[0].second;
    prompts.emplace_back("long", sky);

    // Speculation must not change the text: greedy, and for each seed when sampling.
    std::printf("\n=== Speculation vs plain decoding, token for token (rows=%u) ===\n", policy.rows);
    SamplingParams pure;
    pure.temperature = 1.0f;
    SamplingParams minPOnly;
    minPOnly.temperature = 0.7f;
    minPOnly.minP = 0.05f;
    for (const auto &[name, text] : prompts) {
      const auto prompt = chatTokens(tok, text);
      for (SamplingParams ssp : {SamplingParams{}, sp, pure, minPOnly}) {
        const uint32_t runs = ssp.isGreedy() ? 1 : N;
        uint32_t same = 0;
        size_t tokens = 0;
        for (uint32_t i = 0; i < runs; ++i) {
          ssp.seed = sp.seed + i;
          const auto plain = runPlain(prompt, ssp);
          same += runLive(prompt, ssp) == plain;
          tokens += plain.size();
        }
        const bool pass = same == runs && tokens > 0;
        allOk &= pass;
        std::printf("  %-5s (%zu tokens) T=%.1f min_p=%.2f: %s (%u of %u runs, %zu tokens)\n", name, prompt.size(),
                    ssp.temperature, ssp.minP, pass ? "PASS" : "FAIL", same, runs, tokens);
      }
    }
    // Also exercise verify trees that always have 16 rows, on pure/min-p and top-k/top-p.
    {
      TreePolicy fullTree = policy;
      fullTree.rows = Engine::kMaxRows - 1;
      fullTree.leastEstimate = fullTree.leastWideGain = 0;
      const auto prompt = chatTokens(tok, prompts[1].second);
      uint32_t same16 = 0;
      for (SamplingParams ssp : {sp, minPOnly}) {
        ssp.seed = sp.seed + 77;
        const auto plain = runPlain(prompt, ssp);
        std::vector<uint32_t> ids;
        speculator.generate(prompt, 32, fullTree, [&](uint32_t t) { ids.push_back(t); return true; }, ssp);
        same16 += (ids == plain && !plain.empty());
      }
      const bool ok16 = (same16 == 2);
      allOk &= ok16;
      std::printf("  code  (16-row tree) top-k/top-p & min-p: %s (%u of 2 runs)\n", ok16 ? "PASS" : "FAIL", same16);
    }

    std::printf("\nOVERALL: %s\n", allOk ? "PASS" : "FAIL");
    return allOk ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "sample_check: %s\n", e.what());
    return 1;
  }
}
