// sample_check: verifies that speculation gives the text plain decoding gives, that the
// GPU sampler matches the CPU FP64 reference, and that --seed is deterministic.
#include "../src/draft.hpp"
#include "../src/engine.hpp"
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

const char *kDefaultGguf =
    "/.cache/huggingface/hub/models--oracomputing--Qwen4-35B-A3B-Ora-GGUF/snapshots/"
    "9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf";

const char *kDefaultDraft = "/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"
                            "c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors";

std::string defaultGguf() { return std::string(getenv("HOME")) + kDefaultGguf; }
std::string defaultDraft() { return std::string(getenv("HOME")) + kDefaultDraft; }

std::string metallibPath(const char *argv0) {
  std::string self = argv0;
  const size_t slash = self.rfind('/');
  return (slash == std::string::npos ? std::string(".") : self.substr(0, slash)) + "/gorilla-alloy.metallib";
}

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
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  uint32_t N = 4; // seeds for each prompt and sampling setting
  TreePolicy policy;
  policy.rows = 7;
  SamplingParams sp;
  sp.temperature = 0.7f;
  sp.topK = 40;
  sp.topP = 0.9f;
  sp.minP = 0.0f;
  sp.seed = 42;

  for (int i = 1; i + 1 < argc; i += 2) {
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
    Engine engine(defaultGguf(), metallibPath(argv[0]));
    Safetensors weights(defaultDraft());
    DraftModel draft(engine.gpu(), weights, engine.model(), true);
    Tokenizer tok(engine.model());

    bool allOk = runSyntheticTests(engine.gpu(), 0.001 / 9.0); // Bonferroni over its 9 tests

    const std::vector<std::pair<const char *, std::string>> prompts = {
        {"prose", "Explain why the sky is blue."}, // under 33 tokens, so ingested without Prefill
        {"code", "Write a C function int gcd(int a, int b) that returns the greatest common divisor."},
        {"math", "Solve for x: 3x + 7 = 22. Answer concisely."},
    };

    // Seed determinism check on live uncached Speculator::generate.
    std::printf("\n=== Live uncached seed determinism check ===\n");
    Speculator speculator(engine, draft);
    auto runLive = [&](const std::vector<uint32_t> &prompt, const SamplingParams &ssp) {
      std::vector<uint32_t> ids;
      speculator.generate(prompt, 32, policy, [&](uint32_t t) { ids.push_back(t); }, ssp);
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
        if (ids.size() == 32 || nxt == 248044 || nxt == 248046) return ids;
        ids.push_back(nxt);
        engine.forward(&nxt, 1);
        engine.accept(1);
        row = 0;
      }
    };

    // Speculation must not change the text: greedy, and for each seed when sampling.
    std::printf("\n=== Speculation vs plain decoding, token for token (rows=%u) ===\n", policy.rows);
    SamplingParams pure;
    pure.temperature = 1.0f;
    for (const auto &[name, text] : prompts) {
      const auto prompt = chatTokens(tok, text);
      for (SamplingParams ssp : {SamplingParams{}, sp, pure}) {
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
        std::printf("  %-5s (%zu tokens) T=%.1f: %s (%u of %u runs, %zu tokens)\n", name, prompt.size(), ssp.temperature,
                    pass ? "PASS" : "FAIL", same, runs, tokens);
      }
    }

    std::printf("\nOVERALL: %s\n", allOk ? "PASS" : "FAIL");
    return allOk ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "sample_check: %s\n", e.what());
    return 1;
  }
}
