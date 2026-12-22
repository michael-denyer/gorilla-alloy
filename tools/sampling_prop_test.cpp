// Model-free, deterministic-seed property tests for src/sampling_cpu.{hpp,cpp}.
#include "../src/sampling_cpu.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

using namespace q4e;

namespace {

int gFailures = 0;

void fail(const char *what, const char *detail = nullptr) {
  if (++gFailures <= 20) {
    if (detail) std::printf("FAIL: %s (%s)\n", what, detail);
    else std::printf("FAIL: %s\n", what);
  }
}

bool expectThrows(const SamplingParams &p, const char *label) {
  try {
    p.validate();
    fail("validate should throw", label);
    return false;
  } catch (const std::runtime_error &) {
    return true;
  }
}

bool expectOk(const SamplingParams &p, const char *label) {
  try {
    p.validate();
    return true;
  } catch (const std::exception &e) {
    fail(label, e.what());
    return false;
  }
}

bool refBetter(const CandPair &a, const CandPair &b) {
  const bool aNaN = std::isnan(a.logit);
  const bool bNaN = std::isnan(b.logit);
  if (aNaN != bNaN) return !aNaN;
  if (!aNaN && a.logit != b.logit) return a.logit > b.logit;
  return a.id < b.id;
}

double refWeight(float z, double zMax, double invT) {
  if (std::isnan(z) || std::isnan(zMax)) return 0.0;
  if (double(z) == zMax) return 1.0;
  if (!std::isfinite(zMax)) return 0.0;
  return std::exp((double(z) - zMax) * invT);
}

// Independent straightforward FP64 oracle for canonical order: top-k -> min-p -> top-p.
FilteredDistribution oracleFilter(const float *logits, uint32_t vocab, const SamplingParams &p) {
  std::vector<CandPair> all;
  all.reserve(vocab);
  for (uint32_t i = 0; i < vocab; ++i) all.push_back({i, logits[i]});
  std::sort(all.begin(), all.end(), refBetter);

  FilteredDistribution out;
  out.argmax = all[0].id;
  out.zMax = double(all[0].logit);

  if (p.isGreedy() || p.topK == 1) {
    out.ids = {all[0].id};
    out.weights = {1.0};
    out.totalWeight = 1.0;
    return out;
  }

  // Step 1: top-k
  if (p.topK > 0 && p.topK < all.size()) all.resize(p.topK);

  // Step 2: min-p (always keeping top-1)
  const double invT = 1.0 / double(p.temperature);
  const double dZMax = double(all[0].logit);
  std::vector<double> ws;
  std::vector<uint32_t> ids;
  for (size_t i = 0; i < all.size(); ++i) {
    double w = refWeight(all[i].logit, dZMax, invT);
    if (i == 0) {
      if (!(w > 0.0)) w = 1.0;
    } else {
      if (p.minP > 0.0f && w < double(p.minP)) break;
    }
    ids.push_back(all[i].id);
    ws.push_back(w);
  }

  // Step 3: top-p (always keeping top-1)
  double sum = 0.0;
  for (double w : ws) sum += w;
  if (p.topP < 1.0f && ids.size() > 1) {
    const double cutoff = double(p.topP) * sum;
    double cum = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
      cum += ws[i];
      if (cum >= cutoff) {
        ids.resize(i + 1);
        ws.resize(i + 1);
        sum = cum;
        break;
      }
    }
  }

  out.ids = std::move(ids);
  out.weights = std::move(ws);
  out.totalWeight = sum;
  return out;
}

void testValidate() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  expectOk({0.0f, 0, 1.0f, 0.0f, 0}, "default greedy");
  expectOk({-0.0f, 0, 1.0f, 0.0f, 0}, "negative zero greedy");
  expectOk({FLT_TRUE_MIN, 1, FLT_TRUE_MIN, 0.0f, 1}, "tiny positive temp and topP");
  expectOk({0.7f, 40, 0.9f, 0.05f, 42}, "typical params");
  expectOk({FLT_MAX, UINT32_MAX, 1.0f, 1.0f, UINT64_MAX}, "extreme valid params");
  expectOk({1.0f, 0, 0.001f, 0.999f, 7}, "narrow valid params");

  expectThrows({-FLT_TRUE_MIN, 0, 1.0f, 0.0f, 0}, "negative tiny temp");
  expectThrows({-1.0f, 0, 1.0f, 0.0f, 0}, "negative temp");
  expectThrows({-FLT_MAX, 0, 1.0f, 0.0f, 0}, "negative max temp");
  expectThrows({qnan, 0, 1.0f, 0.0f, 0}, "NaN temp");
  expectThrows({inf, 0, 1.0f, 0.0f, 0}, "+inf temp");
  expectThrows({-inf, 0, 1.0f, 0.0f, 0}, "-inf temp");

  expectThrows({1.0f, 0, 0.0f, 0.0f, 0}, "topP = 0");
  expectThrows({1.0f, 0, -0.0f, 0.0f, 0}, "topP = -0");
  expectThrows({1.0f, 0, -0.5f, 0.0f, 0}, "topP < 0");
  expectThrows({1.0f, 0, std::nextafter(1.0f, 2.0f), 0.0f, 0}, "topP > 1 ulp");
  expectThrows({1.0f, 0, 2.0f, 0.0f, 0}, "topP = 2");
  expectThrows({1.0f, 0, qnan, 0.0f, 0}, "NaN topP");
  expectThrows({1.0f, 0, inf, 0.0f, 0}, "+inf topP");
  expectThrows({1.0f, 0, -inf, 0.0f, 0}, "-inf topP");

  expectThrows({1.0f, 0, 1.0f, -FLT_TRUE_MIN, 0}, "minP < 0 tiny");
  expectThrows({1.0f, 0, 1.0f, -0.1f, 0}, "minP < 0");
  expectThrows({1.0f, 0, 1.0f, std::nextafter(1.0f, 2.0f), 0}, "minP > 1 ulp");
  expectThrows({1.0f, 0, 1.0f, 1.5f, 0}, "minP = 1.5");
  expectThrows({1.0f, 0, 1.0f, qnan, 0}, "NaN minP");
  expectThrows({1.0f, 0, 1.0f, inf, 0}, "+inf minP");
  expectThrows({1.0f, 0, 1.0f, -inf, 0}, "-inf minP");

  // Empty vocab and empty distribution errors.
  {
    bool threw = false;
    try {
      float dummy = 0.0f;
      buildFilteredDistributionCpu(&dummy, 0, {});
    } catch (const std::runtime_error &) {
      threw = true;
    }
    if (!threw) fail("buildFilteredDistributionCpu should throw on empty vocab");
  }
  {
    bool threw = false;
    try {
      FilteredDistribution empty;
      SamplingRng rng(1);
      sampleFromDistribution(empty, rng);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    if (!threw) fail("sampleFromDistribution should throw on empty distribution");
  }
}

void testRng() {
  const uint64_t seeds[] = {0, 1, 2, 42, 0x9e3779b97f4a7c15ull, 0xdeadbeefcafebabeull, UINT64_MAX};
  std::unordered_set<uint64_t> firstU64;
  for (uint64_t s : seeds) {
    SamplingRng a(s), b(s);
    double sum = 0.0;
    constexpr int kDraws = 10000;
    for (int i = 0; i < kDraws; ++i) {
      const uint64_t ua = a.nextU64();
      const uint64_t ub = b.nextU64();
      if (ua != ub) fail("SamplingRng nextU64 not deterministic");
      if (i == 0 && !firstU64.insert(ua).second) fail("distinct seeds collided on first draw");

      const double da = a.nextDouble();
      const double db = b.nextDouble();
      if (da != db) fail("SamplingRng nextDouble not deterministic");
      if (!std::isfinite(da) || da < 0.0 || da >= 1.0) fail("nextDouble out of [0, 1)");
      sum += da;

      const float fa = a.nextFloat();
      const float fb = b.nextFloat();
      if (fa != fb) fail("SamplingRng nextFloat not deterministic");
      if (!std::isfinite(fa) || fa < 0.0f || fa >= 1.0f) fail("nextFloat out of [0, 1)");
    }
    const double mean = sum / kDraws;
    if (mean < 0.45 || mean > 0.55) fail("nextDouble mean far from 0.5");
  }

  // deriveSeed determinism & separation.
  const uint64_t d0 = SamplingRng::deriveSeed(123, 0, 0);
  if (d0 != SamplingRng::deriveSeed(123, 0, 0)) fail("deriveSeed not deterministic");
  if (d0 == SamplingRng::deriveSeed(123, 1, 0)) fail("deriveSeed did not diverge on a");
  if (d0 == SamplingRng::deriveSeed(123, 0, 1)) fail("deriveSeed did not diverge on b");
  if (d0 == SamplingRng::deriveSeed(124, 0, 0)) fail("deriveSeed did not diverge on base");
}

void checkDistribution(const std::vector<float> &logits, const SamplingParams &p, uint64_t seed, const char *tag) {
  const uint32_t vocab = uint32_t(logits.size());
  const FilteredDistribution got = buildFilteredDistributionCpu(logits.data(), vocab, p);
  const FilteredDistribution want = oracleFilter(logits.data(), vocab, p);

  if (got.ids.empty() || got.ids.size() != got.weights.size()) {
    fail("empty or mismatched ids/weights", tag);
    return;
  }
  if (got.argmax != want.argmax || got.ids[0] != want.argmax) {
    fail("top-1 / argmax mismatch", tag);
    return;
  }
  if (p.topK > 0 && got.ids.size() > p.topK) {
    fail("top-k cardinality exceeded", tag);
    return;
  }

  std::unordered_set<uint32_t> seen;
  double sum = 0.0;
  for (size_t i = 0; i < got.ids.size(); ++i) {
    const uint32_t id = got.ids[i];
    const double w = got.weights[i];
    if (id >= vocab) fail("id out of range", tag);
    if (!seen.insert(id).second) fail("duplicate id", tag);
    if (!std::isfinite(w) || !(w >= 0.0)) fail("negative or non-finite weight", tag);
    if (i > 0) {
      const CandPair prev{got.ids[i - 1], logits[got.ids[i - 1]]};
      const CandPair cur{id, logits[id]};
      if (!refBetter(prev, cur)) fail("ids not sorted descending by (logit, -id)", tag);
      if (!p.isGreedy() && p.minP > 0.0f && w / got.weights[0] < double(p.minP))
        fail("min-p threshold violated", tag);
    }
    sum += w;
  }

  if (!std::isfinite(got.totalWeight) || !(got.totalWeight > 0.0)) fail("invalid totalWeight", tag);
  if (std::fabs(got.totalWeight - sum) > 1e-12 * std::max(1.0, sum)) fail("totalWeight != sum(weights)", tag);

  // Exact agreement with independent canonical top-k -> min-p -> top-p oracle.
  if (got.ids != want.ids) {
    if (gFailures < 10) {
      std::printf("  detail: v=%u T=%g k=%u topP=%g minP=%g zMax=%g got=%zu want=%zu\n", vocab, p.temperature, p.topK,
                  p.topP, p.minP, double(got.zMax), got.ids.size(), want.ids.size());
    }
    fail("ids differ from canonical oracle", tag);
    return;
  }
  for (size_t i = 0; i < got.weights.size(); ++i) {
    if (std::fabs(got.weights[i] - want.weights[i]) > 1e-12 * std::max(1.0, want.weights[i]))
      fail("weight differs from canonical oracle", tag);
  }

  // sampleFromLogitsCpu determinism and support invariant.
  SamplingRng r1(seed), r2(seed);
  for (int d = 0; d < 16; ++d) {
    const uint32_t s1 = sampleFromLogitsCpu(logits.data(), vocab, p, r1);
    const uint32_t s2 = sampleFromLogitsCpu(logits.data(), vocab, p, r2);
    if (s1 != s2) fail("sampleFromLogitsCpu not deterministic", tag);
    if (s1 >= vocab || !seen.count(s1)) fail("sampled token outside surviving support", tag);
  }
}

// A seed must keep giving the same tokens, so pin the generator, how many numbers a token takes, and
// how a number picks a token.
void testSeedsStayStable() {
  SamplingRng known(0); // the first outputs of the reference SplitMix64 for seed 0
  for (uint64_t want : {0xe220a8397b1dcdafull, 0x6e789e6aa1b965f4ull, 0x06c45d188009454full})
    if (known.nextU64() != want) fail("SamplingRng is not SplitMix64");

  // At T = 0.01 the second token's weight, exp(-800), is 0. The draw must still take one number.
  const SamplingParams cold{0.01f, 40, 1.0f, 0.0f, 0};
  const float clear[] = {10.0f, 2.0f}, tie[] = {1.0f, 1.0f};
  SamplingRng used(0), once(0);
  if (sampleFromLogitsCpu(clear, 2, cold, used) != 0) fail("picked a token of weight 0");
  once.nextDouble();
  if (sampleFromLogitsCpu(tie, 2, cold, used) != (once.nextDouble() < 0.5 ? 0u : 1u))
    fail("a token of weight 0 changed how many numbers a draw takes");

  // Top-p 0.5 leaves one token, which takes no number.
  SamplingRng kept(0);
  sampleFromLogitsCpu(clear, 2, {1.0f, 0, 0.5f, 0.0f, 0}, kept);
  if (kept.nextU64() != 0xe220a8397b1dcdafull) fail("a single candidate took a number");

  // The weights are 3 and 1, so three draws in four pick the first token.
  const float skewed[] = {std::log(3.0f), 0.0f};
  const SamplingParams plain{1.0f, 0, 1.0f, 0.0f, 0};
  SamplingRng draws(7);
  int first = 0;
  for (int i = 0; i < 40000; ++i) first += sampleFromLogitsCpu(skewed, 2, plain, draws) == 0;
  if (first < 29500 || first > 30500) fail("draws do not follow the weights");
}

void testCanonicalOrderExplicit() {
  // Construct logits where top-k -> min-p -> top-p strictly differs from alternative orders:
  // T=1.0: logits [2, 2, 1, 0, -0.5] => unnorm [1, 1, e^-1=0.368, e^-2=0.135, e^-2.5=0.082].
  // With topK=4 (drops -0.5), minP=0.2 (keeps [0,1,2], sum=2.368), topP=0.85 (cutoff=2.013 > 2.0 => keeps [0,1,2]).
  // If topP ran before minP on topK=4 (sum=2.503, cutoff=2.128), it also keeps 3; pick topP=0.83:
  //   after topK=4 + minP=0.2: sum=2.368, 0.83*2.368 = 1.965 <= 2.0 => keeps ONLY {0, 1}.
  //   if topK ran last instead: sum on all 5 = 2.585, 0.83*2.585 = 2.146 > 2.0 => keeps {0, 1, 2}!
  const std::vector<float> logits = {2.0f, 2.0f, 1.0f, 0.0f, -0.5f};
  SamplingParams p{1.0f, 4, 0.83f, 0.2f, 1};
  const FilteredDistribution d = buildFilteredDistributionCpu(logits.data(), 5, p);
  if (d.ids != std::vector<uint32_t>{0, 1}) fail("explicit canonical order test (top-k -> min-p -> top-p)");

  // minP=1.0 keeps only exact ties with top-1 (capped by topK).
  SamplingParams pTie{1.0f, 0, 1.0f, 1.0f, 1};
  const std::vector<float> tieLogits = {1.0f, 3.0f, 2.0f, 3.0f, 3.0f, -5.0f};
  const FilteredDistribution dt = buildFilteredDistributionCpu(tieLogits.data(), 6, pTie);
  if (dt.ids != std::vector<uint32_t>{1, 3, 4}) fail("minP=1.0 should keep only top-1 ties");

  // Single-element distribution always returns that element.
  SamplingRng rng(99);
  for (int i = 0; i < 10; ++i) {
    if (sampleFromDistribution(d, rng) >= 2) fail("sampleFromDistribution returned out-of-support token");
  }
}

void testRandomizedAndAdversarial() {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  const std::vector<std::vector<float>> edgeLogits = {
      {0.0f},
      {qnan},
      {-inf},
      {inf},
      {0.0f, 0.0f, 0.0f, 0.0f},
      {-inf, -inf, -inf},
      {qnan, qnan, qnan},
      {qnan, -inf, -inf},
      {qnan, 0.0f, 0.0f, -inf, 1.0f, 1.0f, qnan},
      {inf, 1.0f, inf, -inf, qnan, 2.0f},
      {-FLT_MAX, -FLT_MAX, -FLT_MAX},
      {FLT_MAX, FLT_MAX, -FLT_MAX, 0.0f},
      {1e20f, 1e20f - 1e14f, -1e20f, 0.0f},
      {FLT_TRUE_MIN, 0.0f, -FLT_TRUE_MIN, qnan},
  };
  const float temps[] = {0.0f, 1e-30f, 1e-6f, 0.2f, 0.7f, 1.0f, 5.0f, 1e6f, 1e20f};
  const uint32_t topKs[] = {0, 1, 2, 3, 5, 100};
  const float topPs[] = {1e-4f, 0.25f, 0.5f, 0.9f, 1.0f};
  const float minPs[] = {0.0f, 0.01f, 0.2f, 0.5f, 1.0f};

  uint64_t seed = 1000;
  for (size_t li = 0; li < edgeLogits.size(); ++li) {
    for (size_t ti = 0; ti < std::size(temps); ++ti) {
      const float t = temps[ti];
      for (uint32_t k : topKs) {
        const SamplingParams p{t, k, topPs[(li + k) % 5], minPs[(li + ti) % 5], seed};
        checkDistribution(edgeLogits[li], p, seed++, "edge");
      }
    }
  }

  std::mt19937_64 gen(0x5a5a5a5a12345678ull);
  const uint32_t vocabs[] = {1, 2, 3, 4, 7, 16, 37, 128, 513};
  for (int trial = 0; trial < 1200; ++trial) {
    const uint32_t v = vocabs[gen() % 9];
    std::vector<float> logits(v);
    const int shape = int(gen() % 6);
    std::normal_distribution<float> norm(0.0f, shape == 0 ? 3.0f : (shape == 1 ? 0.01f : 25.0f));
    for (uint32_t i = 0; i < v; ++i) {
      if (shape == 2) logits[i] = float(int(gen() % 5) - 2);                 // heavy ties
      else if (shape == 3 && (gen() % 4) == 0) logits[i] = -inf;             // sparse -inf
      else if (shape == 4 && (gen() % 6) == 0) logits[i] = qnan;             // NaNs mixed in
      else if (shape == 4 && (gen() % 6) == 1) logits[i] = -inf;
      else if (shape == 5 && (gen() % 5) == 0) logits[i] = (gen() & 1) ? 1e12f : -1e12f;
      else logits[i] = norm(gen);
    }
    if (shape == 4 && v > 0 && (gen() % 2)) logits[0] = qnan; // force NaN at index 0

    const float t = temps[gen() % 9];
    uint32_t k = 0;
    switch (gen() % 5) {
      case 0: k = 0; break;
      case 1: k = 1; break;
      case 2: k = uint32_t(1 + (gen() % std::min<uint32_t>(v, 16))); break;
      case 3: k = v; break;
      default: k = v + 7; break;
    }
    const float topP = topPs[gen() % 5];
    const float minP = minPs[gen() % 5];
    checkDistribution(logits, {t, k, topP, minP, seed}, seed, "random");
    ++seed;
  }
}

} // namespace

int main() {
  testValidate();
  testRng();
  testSeedsStayStable();
  testCanonicalOrderExplicit();
  testRandomizedAndAdversarial();
  std::printf("sampling_prop_test: %d failures\n", gFailures);
  return gFailures != 0;
}
