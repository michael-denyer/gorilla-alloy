// sample_check: verifies speculative tree sampling preserves the target
// distribution, GPU sampler matches CPU FP64 reference, and --seed is deterministic.
#include "../src/draft.hpp"
#include "../src/encoder.hpp"
#include "../src/engine.hpp"
#include "../src/safetensors.hpp"
#include "../src/sampling.hpp"
#include "../src/speculate.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <array>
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

// Memoized real-GPU node cache for a fixed prefix: computes exact target logits
// (via Engine) and exact draft tree (via DraftModel) on the first visit to each
// token path (y_1, ..., y_k), so drawing N >= 2000 4-token continuations runs in
// seconds while using 100% real GPU model probabilities and real GPU draft trees.
struct NodeData {
  FilteredDistribution dist;
  VerifyTree tree;
};

struct PrefixSampler {
  Engine &engine;
  DraftModel &draft;
  const std::vector<uint32_t> &prompt;
  const TreePolicy &policy;
  const SamplingParams &sampling;
  std::map<std::vector<uint32_t>, NodeData> cache;
  uint32_t gpuEvals = 0;

  // Evaluates the real target distribution and draft tree at prompt + cont.
  const NodeData &getNode(const std::vector<uint32_t> &cont) {
    auto it = cache.find(cont);
    if (it != cache.end()) return it->second;

    engine.reset();
    draft.reset();
    std::vector<uint32_t> full = prompt;
    full.insert(full.end(), cont.begin(), cont.end());
    for (size_t i = 0; i < full.size(); i += Engine::kMaxRows) {
      const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, full.size() - i));
      engine.begin(full.data() + i, rows);
      Encoder enc(engine);
      engine.embed(enc, rows);
      for (uint32_t L = 0; L < Engine::kLayers; ++L) {
        engine.layer(enc, L, rows);
        if (L == 1) enc.flush();
      }
      engine.head(enc, rows);
      draft.addContext(enc, engine.s.captures, rows);
      enc.finish();
      engine.accept(rows);
    }
    const uint32_t lastRow = uint32_t((full.size() - 1) % Engine::kMaxRows);
    const float *logits = reinterpret_cast<const float *>(engine.s.logits.host) + size_t(lastRow) * Engine::kVocab;

    NodeData nd;
    nd.dist = buildFilteredDistributionCpu(logits, Engine::kVocab, sampling);

    // Build real draft tree from anchor = full.back().
    {
      Encoder enc(engine.gpu());
      draft.propose(enc, full.back());
      enc.finish();
    }
    const DraftModel::Lattice lat = draft.lattice();
    LookupIndex lookup;
    lookup.append(full);
    const LookupMatch match = (policy.lookupRows > 0 && policy.rows > 0)
                                  ? lookup.proposals(std::min(policy.lookupRows, policy.rows))
                                  : LookupMatch{};
    LookupAcceptance acc;
    nd.tree = buildVerify(lat, full.back(), match, acc, policy);
    ++gpuEvals;
    return cache.emplace(cont, std::move(nd)).first->second;
  }

  // Draws one 4-token plain continuation.
  std::array<uint32_t, 4> drawPlain(SamplingRng &rng) {
    std::array<uint32_t, 4> out{};
    std::vector<uint32_t> cont;
    cont.reserve(4);
    for (int pos = 0; pos < 4; ++pos) {
      const NodeData &nd = getNode(cont);
      const uint32_t tok = sampleFromDistribution(nd.dist, rng);
      out[pos] = tok;
      cont.push_back(tok);
    }
    return out;
  }

  // Draws one 4-token continuation using the EXACT Speculator tree-walk algorithm.
  std::array<uint32_t, 4> drawSpec(SamplingRng &rng) {
    std::array<uint32_t, 4> out{};
    std::vector<uint32_t> cont;
    cont.reserve(4);
    while (cont.size() < 4) {
      const VerifyTree tree = getNode(cont).tree;
      const uint32_t rows = uint32_t(tree.tokens.size());
      // Walk tree from row 0 using real target distributions for each visited tree node.
      uint32_t curRow = 0;
      std::vector<uint32_t> nodeCont = cont;
      while (cont.size() < 4) {
        const NodeData &nd = getNode(nodeCont);
        uint32_t childRows[16];
        uint32_t childToks[16];
        uint32_t childCount = 0;
        for (uint32_t r = curRow + 1; r < rows && childCount < 16u; ++r) {
          if (tree.parents[r] == int32_t(curRow)) {
            childRows[childCount] = r;
            childToks[childCount] = tree.tokens[r];
            ++childCount;
          }
        }
        uint32_t picked = 0;
        const int accIdx = sampleTreeNodeFromDistribution(nd.dist, childToks, childCount, rng, &picked);
        out[cont.size()] = picked;
        cont.push_back(picked);
        if (accIdx >= 0) {
          curRow = childRows[accIdx];
          nodeCont.push_back(picked);
          continue;
        }
        break; // no child is that token: start next cycle from it
      }
    }
    return out;
  }
};

} // namespace

int main(int argc, char **argv) {
  uint32_t N = 2000;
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

    // 12 tests (3 prefixes x 4 positions) + 9 synthetic tests => Bonferroni over 21.
    const double alphaSynth = 0.001 / 9.0;
    const double alphaModel = 0.001 / 12.0;

    bool allOk = runSyntheticTests(engine.gpu(), alphaSynth);

    const std::vector<std::pair<const char *, std::string>> prefixes = {
        {"prose", "Explain in one sentence why the sky appears blue during the day."},
        {"code", "Write a C function int gcd(int a, int b) that returns the greatest common divisor."},
        {"math", "Solve for x: 3x + 7 = 22. Answer concisely."},
    };

    std::printf("\n=== Real-model tree spec vs plain chi-square (N=%u, T=%.2f, k=%u, p=%.2f, min_p=%.3f, rows=%u, "
                "Bonferroni alpha=%.2e) ===\n",
                N, sp.temperature, sp.topK, sp.topP, sp.minP, policy.rows, alphaModel);

    for (size_t pIdx = 0; pIdx < prefixes.size(); ++pIdx) {
      const auto prompt = chatTokens(tok, prefixes[pIdx].second);
      PrefixSampler ps{engine, draft, prompt, policy, sp, {}, 0};
      std::map<uint32_t, uint32_t> plainH[4], specH[4];
      SamplingRng rPlain(SamplingRng::deriveSeed(sp.seed, pIdx, 1));
      SamplingRng rSpec(SamplingRng::deriveSeed(sp.seed, pIdx, 2));
      for (uint32_t i = 0; i < N; ++i) {
        const auto a = ps.drawPlain(rPlain);
        for (int pos = 0; pos < 4; ++pos) ++plainH[pos][a[pos]];
      }
      for (uint32_t i = 0; i < N; ++i) {
        const auto b = ps.drawSpec(rSpec);
        for (int pos = 0; pos < 4; ++pos) ++specH[pos][b[pos]];
      }
      std::printf("prefix %-5s (%u unique GPU nodes evaluated):\n", prefixes[pIdx].first, ps.gpuEvals);
      for (int pos = 0; pos < 4; ++pos) {
        const StatResult sr = compareHistograms(plainH[pos], specH[pos], N);
        const bool pass = sr.pValue > alphaModel;
        allOk &= pass;
        std::printf("  pos %d: chi2=%7.2f df=%3d p=%.6f TV=%.4f buckets=%d  %s\n", pos + 1, sr.chi2, sr.df, sr.pValue,
                    sr.tv, sr.buckets, pass ? "PASS" : "FAIL");
      }
    }

    // Seed determinism check on live uncached Speculator::generate.
    std::printf("\n=== Live uncached seed determinism check ===\n");
    Speculator speculator(engine, draft);
    const auto detPrompt = chatTokens(tok, prefixes[1].second);
    auto runLive = [&](SamplingParams ssp) {
      std::vector<uint32_t> ids;
      speculator.generate(detPrompt, 32, policy, [&](uint32_t t) { ids.push_back(t); }, ssp);
      return ids;
    };
    SamplingParams s1 = sp; s1.seed = 12345;
    SamplingParams s2 = sp; s2.seed = 99999;
    const auto outA = runLive(s1);
    const auto outB = runLive(s1);
    const auto outC = runLive(s2);
    const bool detSame = (outA == outB) && !outA.empty();
    const bool detDiff = (outA != outC);
    allOk &= detSame && detDiff;
    std::printf("  same seed identical: %s (%zu tokens)\n", detSame ? "PASS" : "FAIL", outA.size());
    std::printf("  diff seed distinct : %s\n", detDiff ? "PASS" : "FAIL");

    // Plain decoding, one token a step, after the same prompt ingest path.
    Sampler plainSampler(engine.gpu());
    auto runPlain = [&](const SamplingParams &ssp) {
      engine.reset();
      SamplingRng rng(ssp.seed);
      uint32_t row = 0; // the logits row after the last token
      if (detPrompt.size() >= 33 && Prefill::enabled(engine)) {
        Prefill pf(engine);
        pf.ingest(detPrompt.data(), uint32_t(detPrompt.size()));
      } else {
        for (size_t i = 0; i < detPrompt.size(); i += Engine::kMaxRows) {
          const uint32_t rows = uint32_t(std::min<size_t>(Engine::kMaxRows, detPrompt.size() - i));
          engine.forward(detPrompt.data() + i, rows);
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
    SamplingParams gsp;
    gsp.temperature = 0.0f;
    const auto plainGreedy = runPlain(gsp);
    const bool gOk = (runLive(gsp) == plainGreedy);
    allOk &= gOk;
    std::printf("  T=0 spec == greedy : %s (%zu tokens)\n", gOk ? "PASS" : "FAIL", plainGreedy.size());
    SamplingParams pure;
    pure.temperature = 1.0f;
    for (SamplingParams ssp : {sp, pure}) {
      uint32_t same = 0;
      for (ssp.seed = 1; ssp.seed <= 4; ++ssp.seed) same += runLive(ssp) == runPlain(ssp);
      allOk &= same == 4;
      std::printf("  T=%.1f spec == plain: %s (%u of 4 seeds)\n", ssp.temperature, same == 4 ? "PASS" : "FAIL", same);
    }

    std::printf("\nOVERALL: %s\n", allOk ? "PASS" : "FAIL");
    return allOk ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "sample_check: %s\n", e.what());
    return 1;
  }
}
