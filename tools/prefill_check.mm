// Times chunked prefill against 16-row Engine::forward and checks that both leave the same state and logits. For the
// check the chunked path takes the 16-row path's experts at every layer, so that only rounding separates the two:
// without that, one near tie between two experts changes everything after it. The limits are about twice what LICENSE
// gives; another text can exceed them, on a few tokens that rounding changes a lot.
#include "../kernels/kv_layout.h"
#include "../src/dequant.hpp"
#include "../src/encoder.hpp"
#include "../src/engine.hpp"
#include "../src/prefill.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace q4e;

namespace {

using Clock = std::chrono::steady_clock;
double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

using Layers = std::vector<std::vector<float>>;

struct Snapshot {
  Layers logits, pleHist;                 // one entry
  Layers gdnState, conv;                  // by GDN layer
  Layers keys, values, qsaIndex;          // by attention layer
};

std::vector<float> floats(BufView v, size_t n) {
  const auto *p = reinterpret_cast<const float *>(v.host);
  return {p, p + n};
}

std::vector<float> bf16Floats(const uint8_t *bytes, size_t n) {
  const auto *p = reinterpret_cast<const uint16_t *>(bytes);
  std::vector<float> out(n);
  std::transform(p, p + n, out.begin(), bf16ToFloat);
  return out;
}

// The cached keys or values [nTok][2][256] (kernels/kv_layout.h), each group of 256 with its scale.
std::vector<float> cached(BufView codes, BufView scales, uint32_t nTok) {
  const auto *c = reinterpret_cast<const int8_t *>(codes.host);
  const auto *s = reinterpret_cast<const float *>(scales.host);
  std::vector<float> out(size_t(nTok) * 512);
  for (uint32_t i = 0; i < out.size(); ++i) out[i] = c[kv_blk_byte(i / 512, i / 256 % 2, i % 256)] * s[i / 256];
  return out;
}

Snapshot capture(const Engine &eng, uint32_t nTok, const std::vector<float> &logits) {
  Snapshot sn;
  sn.logits = {logits};
  sn.pleHist = {floats(eng.s.pleHist, 9 * 8192)};
  constexpr uint64_t kConvHalfBytes = 3ull * 8192 * 2;
  for (const LayerState &st : eng.state) {
    if (st.S.buffer) {
      sn.gdnState.push_back(floats(st.S, 32 * 128 * 128));
      sn.conv.push_back(bf16Floats(st.conv.host + (eng.parity() ^ 1u) * kConvHalfBytes, 3 * 8192));
    } else {
      sn.keys.push_back(cached(st.kCodes, st.kScales, nTok));
      sn.values.push_back(cached(st.vCodes, st.vScales, nTok));
      if (st.qsaIndex.buffer) sn.qsaIndex.push_back(bf16Floats(st.qsaIndex.host, size_t(nTok / kQsaBlock) * kQsaDim));
    }
  }
  return sn;
}

// Regression: a reply that ends on a branch must leave the state that the same tokens in a chain leave.
void checkFlushedBranch(Engine &eng, const std::vector<uint32_t> &tokens) {
  const auto nextLogits = [&](const std::vector<uint32_t> &step, const int32_t *parents,
                              const std::vector<uint32_t> &path) {
    eng.reset();
    eng.forward(step.data(), uint32_t(step.size()), parents);
    eng.accept(path);
    eng.flushPending();
    eng.forward(&tokens[2], 1);
    eng.accept(1);
    return floats(eng.s.logits, Engine::kVocab);
  };
  const int32_t branch[] = {-1, 0, 0};
  if (nextLogits({tokens[0], tokens[2], tokens[1]}, branch, {0, 2}) !=
      nextLogits({tokens[0], tokens[1]}, nullptr, {0, 1}))
    throw std::runtime_error("flushPending() left another state after a branch than after a chain");

  // Nine or more kept rows take the kernels for 16. Row 1 is a dropped guess, so every kept row after it moves.
  std::vector<uint32_t> chain(tokens.begin(), tokens.begin() + std::min<size_t>(tokens.size(), 11)), wide = chain;
  wide.insert(wide.begin() + 1, tokens[2]);
  std::vector<int32_t> parents(wide.size());
  std::iota(parents.begin(), parents.end(), -1);
  parents[1] = parents[2] = 0;
  std::vector<uint32_t> chainPath(chain.size()), widePath(chain.size());
  std::iota(chainPath.begin(), chainPath.end(), 0);
  std::iota(widePath.begin() + 1, widePath.end(), 2);
  if (nextLogits(wide, parents.data(), widePath) != nextLogits(chain, nullptr, chainPath))
    throw std::runtime_error("flushPending() left another state after a wide branch than after a chain");
}

// The 8 experts of every token at every layer, [token][layer][8].
using Routes = std::vector<std::array<std::array<uint32_t, 8>, Engine::kLayers>>;

// Runs the chunked path with the experts of `routes` in place of its own. Returns how often its own were others.
// The last layer keeps its own: it runs for the last token alone, on the kernels that decode.
uint32_t ingestPinned(Engine &eng, Prefill &pf, const std::vector<uint32_t> &tokens, uint32_t chunkSize,
                      const Routes &routes) {
  uint32_t pos = 0, layer = 0, others = 0, chunkRows = 0;
  eng.gpu().afterDispatch = [&](const std::string &kernel, std::initializer_list<BufView> buffers, MTLSize grid) {
    if (kernel == "prefill_hc_norm_q8_codes" || kernel == "prefill_hc_norm_q8" ||
        kernel == "prefill_hc_norm_f32" || kernel == "prefill_moe_combine_hc_norm_q8_codes") {
      chunkRows = uint32_t(grid.width);
      return;
    }
    if (kernel != "prefill_moe_route") return;
    const uint32_t rows = chunkRows;
    const auto *logits = reinterpret_cast<const float *>(buffers.begin()[0].host);
    auto *ids = reinterpret_cast<uint32_t *>(buffers.begin()[3].host);
    auto *weights = reinterpret_cast<float *>(buffers.begin()[4].host);
    for (uint32_t r = 0; r < rows; ++r, logits += 256, ids += 8, weights += 8) {
      const auto &pinned = routes.at(pos + r)[layer];
      others += !std::is_permutation(pinned.begin(), pinned.end(), ids);
      float top = -INFINITY, sum = 0;
      for (uint32_t e : pinned) top = std::max(top, logits[e]);
      for (uint32_t e : pinned) sum += std::exp(logits[e] - top);
      for (uint32_t k = 0; k < 8; ++k) ids[k] = pinned[k], weights[k] = std::exp(logits[pinned[k]] - top) / sum;
    }
    if (++layer == Engine::kLayers - 1) layer = 0, pos += rows;
  };
  eng.gpu().profiling = true;
  eng.reset();
  pf.ingest(tokens.data(), uint32_t(tokens.size()), chunkSize);
  eng.gpu().profiling = false;
  eng.gpu().afterDispatch = nullptr;
  return others;
}

// The relative L2 difference of n floats, infinite if it is not a number.
double relL2(const float *got, const float *ref, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = double(got[i]) - ref[i];
    num += d * d;
    den += double(ref[i]) * ref[i];
  }
  const double error = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  return std::isnan(error) ? INFINITY : error;
}

std::vector<double> layerErrors(const Layers &got, const Layers &ref) {
  std::vector<double> out;
  for (size_t i = 0; i < ref.size(); ++i) out.push_back(relL2(got[i].data(), ref[i].data(), ref[i].size()));
  return out;
}

// By layer, the error of the token at `rank` (0.5: the median, 1: the worst) among its tokens' 512 cached floats.
// Rounding alone changes a few tokens of a long prompt a lot from layer 16 on: chunks of 128 and of 700 tokens differ
// there as much as either differs from the 16-row path. The median token and the first layers show a fault. A token
// with a value that is not a number is one in any layer.
std::vector<double> tokenErrors(const Layers &got, const Layers &ref, double rank, size_t layers) {
  std::vector<double> out;
  for (size_t i = 0; i < layers; ++i) {
    std::vector<double> errors;
    for (size_t t = 0; t < ref[i].size(); t += 512) errors.push_back(relL2(&got[i][t], &ref[i][t], 512));
    std::sort(errors.begin(), errors.end());
    out.push_back(std::isinf(errors.back()) ? INFINITY : errors[size_t(rank * double(errors.size() - 1))]);
  }
  return out;
}

// Prints the worst of the errors by layer; false if it is above `limit`.
bool within(const char *what, const std::vector<double> &errors, double limit, bool showLayers) {
  double worst = 0;
  for (double e : errors) worst = std::max(worst, e);
  const bool ok = worst <= limit;
  std::printf("  %-34s %.4f (limit %.3f)  %s\n", what, worst, limit, ok ? "PASS" : "FAIL");
  if (showLayers)
    for (size_t i = 0; i < errors.size(); ++i)
      std::printf("%s%.4f%s", i ? " " : "    ", errors[i], i + 1 == errors.size() ? "\n" : "");
  return ok;
}

std::string readFile(const std::string &path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: prefill_check GGUF METALLIB PROMPT_FILE [--chunk N] [--max-tok M] "
                         "[--profile] [--skip-ref] [--layers]\n");
    return 2;
  }
  const std::string gguf = argv[1];
  const std::string metallib = argv[2];
  const std::string promptPath = argv[3];
  uint32_t chunkSize = 256;
  uint32_t maxTok = 0;
  bool profile = false;
  bool skipRef = false;
  bool showLayers = false;
  for (int i = 4; i < argc; ++i) {
    const std::string f = argv[i];
    if (f == "--chunk" && i + 1 < argc) chunkSize = uint32_t(std::atoi(argv[++i]));
    else if (f == "--max-tok" && i + 1 < argc) maxTok = uint32_t(std::atoi(argv[++i]));
    else if (f == "--profile") profile = true;
    else if (f == "--skip-ref") skipRef = true;
    else if (f == "--layers") showLayers = true;
    else {
      std::fprintf(stderr, "unknown flag: %s\n", f.c_str());
      return 2;
    }
  }

  Engine eng(gguf, metallib);
  Tokenizer tok(eng.model());
  auto tokens = chatTokens(tok, readFile(promptPath));
  if (maxTok > 0 && tokens.size() > maxTok) tokens.resize(maxTok);
  if (tokens.size() > Engine::kDefaultMaxContext) tokens.resize(Engine::kDefaultMaxContext);
  const uint32_t N = uint32_t(tokens.size());
  std::printf("prompt: %u tokens (chunk=%u)\n", N, chunkSize);

  Prefill pf(eng);

  // Warm-up (1 small run so Metal pipelines compile before timing).
  // Regression: Engine::reset() must clear arrival counters left dirty by a failed dispatch.
  std::memset(eng.s.hcDone.host, 2, Engine::kMaxRows * 4);
  std::memset(eng.s.routeDone.host, 2, 4);
  std::memset(eng.s.m2dCounters.host, 2, 256 * 4);
  eng.reset();
  for (uint32_t i = 0; i < Engine::kMaxRows * 4; ++i)
    if (eng.s.hcDone.host[i]) throw std::runtime_error("reset() left hcDone non-zero");
  for (uint32_t i = 0; i < 4; ++i)
    if (eng.s.routeDone.host[i]) throw std::runtime_error("reset() left routeDone non-zero");
  for (uint32_t i = 0; i < 256 * 4; ++i)
    if (eng.s.m2dCounters.host[i]) throw std::runtime_error("reset() left m2dCounters non-zero");
  checkFlushedBranch(eng, tokens);
  eng.reset();
  pf.ingest(tokens.data(), std::min<uint32_t>(N, 64), chunkSize);

  // Reference 16-row path.
  Snapshot ref;
  Routes routes(N);
  if (!skipRef) {
    eng.reset();
    std::vector<uint32_t> out;
    const auto t0 = Clock::now();
    for (uint32_t i = 0; i < N; i += Engine::kMaxRows) {
      const uint32_t rows = std::min(Engine::kMaxRows, N - i);
      out = eng.forward(tokens.data() + i, rows);
      const auto *ids = reinterpret_cast<const uint32_t *>(eng.s.ids.host);
      for (uint32_t L = 0; L < Engine::kLayers; ++L)
        for (uint32_t r = 0; r < rows; ++r)
          std::copy_n(ids + (size_t(L) * Engine::kMaxRows + r) * 9, 8, routes[i + r][L].begin());
      eng.accept(rows);
    }
    const double refMs = elapsedMs(t0, Clock::now());
    std::printf("16-row ref:  %.2f ms (%.0f tok/s), next=%u\n", refMs, double(N) * 1e3 / refMs, out.back());
    const std::vector<float> logits = floats(at(eng.s.logits, (out.size() - 1) * Engine::kVocab), Engine::kVocab);
    eng.flushPending(); // the last rows are committed with the next step
    ref = capture(eng, N, logits);
  }

  // Chunked prefill (unprofiled timing, best of 3 after warm-up).
  double bestMs = 1e30;
  std::vector<double> runs;
  uint32_t pfNext = 0;
  for (int r = 0; r < 3; ++r) {
    eng.reset();
    const auto t0 = Clock::now();
    pfNext = *pf.ingest(tokens.data(), N, chunkSize);
    const double ms = elapsedMs(t0, Clock::now());
    runs.push_back(ms);
    bestMs = std::min(bestMs, ms);
  }
  std::sort(runs.begin(), runs.end());
  std::printf("prefill c%u:  med %.2f ms (%.0f tok/s), min %.2f ms (%.0f tok/s), next=%u\n",
              chunkSize, runs[1], double(N) * 1e3 / runs[1], bestMs, double(N) * 1e3 / bestMs, pfNext);

  bool ok = true;
  if (!skipRef) {
    const uint32_t others = ingestPinned(eng, pf, tokens, chunkSize, routes);
    const Snapshot got = capture(eng, N, floats(eng.s.logits, Engine::kVocab));
    const double share = double(others) / (double(N) * (Engine::kLayers - 1));
    std::printf("with the 16-row path's experts (its own were others for %u, %.2f%%):\n", others, 100 * share);
    const size_t attention = ref.keys.size();
    ok &= within("logits", layerErrors(got.logits, ref.logits), 0.05, showLayers);
    ok &= within("GDN state", layerErrors(got.gdnState, ref.gdnState), 0.05, showLayers);
    ok &= within("GDN convolution", layerErrors(got.conv, ref.conv), 0.05, showLayers);
    ok &= within("PLE history", layerErrors(got.pleHist, ref.pleHist), 0.002, showLayers);
    ok &= within("keys, median token", tokenErrors(got.keys, ref.keys, 0.5, attention), 0.025, showLayers);
    ok &= within("values, median token", tokenErrors(got.values, ref.values, 0.5, attention), 0.03, showLayers);
    ok &= within("keys, any token, layers 3 to 11", tokenErrors(got.keys, ref.keys, 1, 3), 0.08, showLayers);
    ok &= within("values, any token, layers 3 to 11", tokenErrors(got.values, ref.values, 1, 3), 0.08, showLayers);
    ok &= within("attention index", layerErrors(got.qsaIndex, ref.qsaIndex), 0.05, showLayers);
  }

  if (profile) {
    eng.reset();
    eng.gpu().profiling = true;
    eng.gpu().kernelTimes.clear();
    pf.ingest(tokens.data(), N, chunkSize);
    eng.gpu().profiling = false;
    std::vector<std::pair<double, std::pair<std::string, uint64_t>>> rows;
    double tot = 0;
    uint64_t totCalls = 0;
    for (const auto &[k, v] : eng.gpu().kernelTimes) {
      rows.push_back({v.seconds * 1e3, {k, v.calls}});
      tot += v.seconds * 1e3;
      totCalls += v.calls;
    }
    std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::printf("\nprofile (total %.2f ms across %llu dispatches):\n", tot, (unsigned long long)totCalls);
    for (const auto &[ms, kc] : rows)
      std::printf("  %7.2f ms (%5.1f%%)  %5llu calls  %s\n", ms, 100.0 * ms / tot,
                  (unsigned long long)kc.second, kc.first.c_str());
  }
  return ok ? 0 : 1;
}
