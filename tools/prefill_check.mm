// Verification and profiling tool for chunked prefill vs 16-row Engine::forward.
#include "../src/encoder.hpp"
#include "../src/engine.hpp"
#include "../src/prefill.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace q4e;

namespace {

using Clock = std::chrono::steady_clock;
double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Snapshot {
  std::vector<float> logits;
  uint32_t argmax = 0;
  std::vector<std::vector<float>> S;
  std::vector<std::vector<uint16_t>> conv;
  std::vector<std::vector<int8_t>> kCodes, vCodes;
  std::vector<std::vector<float>> kScales, vScales;
  std::vector<float> pleHist;
};

Snapshot capture(const Engine &eng, uint32_t nTok, uint32_t logitRow, uint32_t convHalf) {
  Snapshot sn;
  const float *lp = reinterpret_cast<const float *>(eng.s.logits.host) + size_t(logitRow) * Engine::kVocab;
  sn.logits.assign(lp, lp + Engine::kVocab);
  sn.argmax = uint32_t(std::max_element(sn.logits.begin(), sn.logits.end()) - sn.logits.begin());
  constexpr uint64_t kConvHalfBytes = 3ull * 8192 * 2;
  for (uint32_t L = 0; L < Engine::kLayers; ++L) {
    const LayerState &st = eng.state[L];
    if ((L + 1) % 4 == 0) {
      const size_t nBytes = size_t(nTok) * 2 * 256;
      const size_t nSc = size_t(nTok) * 2;
      sn.kCodes.emplace_back(reinterpret_cast<const int8_t *>(st.kCodes.host),
                             reinterpret_cast<const int8_t *>(st.kCodes.host) + nBytes);
      sn.vCodes.emplace_back(reinterpret_cast<const int8_t *>(st.vCodes.host),
                             reinterpret_cast<const int8_t *>(st.vCodes.host) + nBytes);
      sn.kScales.emplace_back(reinterpret_cast<const float *>(st.kScales.host),
                              reinterpret_cast<const float *>(st.kScales.host) + nSc);
      sn.vScales.emplace_back(reinterpret_cast<const float *>(st.vScales.host),
                              reinterpret_cast<const float *>(st.vScales.host) + nSc);
    } else {
      const float *sp = reinterpret_cast<const float *>(st.S.host);
      sn.S.emplace_back(sp, sp + 32 * 128 * 128);
      const uint16_t *cp = reinterpret_cast<const uint16_t *>(st.conv.host + uint64_t(convHalf) * kConvHalfBytes);
      sn.conv.emplace_back(cp, cp + 3 * 8192);
    }
  }
  const float *ph = reinterpret_cast<const float *>(eng.s.pleHist.host);
  sn.pleHist.assign(ph, ph + 9 * 8192);
  return sn;
}

double relL2(const std::vector<float> &a, const std::vector<float> &b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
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
    std::fprintf(stderr, "usage: prefill_check GGUF METALLIB PROMPT_FILE [--chunk N] [--max-tok M] [--profile] [--skip-ref] [--layers]\n");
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
  if (tokens.size() > Engine::kMaxContext) tokens.resize(Engine::kMaxContext);
  const uint32_t N = uint32_t(tokens.size());
  std::printf("prompt: %u tokens (chunk=%u)\n", N, chunkSize);

  Prefill pf(eng);

  // Warm-up (1 small run so Metal pipelines compile before timing).
  eng.reset();
  pf.ingest(tokens.data(), std::min<uint32_t>(N, 64), chunkSize);

  // Reference 16-row path.
  Snapshot ref;
  if (!skipRef) {
    eng.reset();
    std::vector<uint32_t> out;
    const auto t0 = Clock::now();
    for (uint32_t i = 0; i < N; i += Engine::kMaxRows) {
      const uint32_t rows = std::min(Engine::kMaxRows, N - i);
      out = eng.forward(tokens.data() + i, rows);
      eng.accept(rows);
    }
    const double refMs = elapsedMs(t0, Clock::now());
    std::printf("16-row ref:  %.2f ms (%.0f tok/s), next=%u\n", refMs, double(N) * 1e3 / refMs, out.back());
    // Save logits/KV before dummy fold step overwrites logits[0]; fold commits last batch into S, conv[parity()], pleHist.
    const float *refLogitPtr = reinterpret_cast<const float *>(eng.s.logits.host) + size_t(out.size() - 1) * Engine::kVocab;
    const std::vector<float> savedLogits(refLogitPtr, refLogitPtr + Engine::kVocab);
    const uint32_t savedArgmax = out.back();
    if (N < Engine::kMaxContext) {
      const uint32_t dummy = savedArgmax;
      eng.forward(&dummy, 1);
      eng.accept(0);
    }
    ref = capture(eng, N, 0, eng.parity() ^ 1u);
    ref.logits = savedLogits;
    ref.argmax = savedArgmax;
  }

  // Chunked prefill (unprofiled timing, best of 3 after warm-up).
  double bestMs = 1e30;
  std::vector<double> runs;
  uint32_t pfNext = 0;
  Snapshot got;
  for (int r = 0; r < 3; ++r) {
    eng.reset();
    const auto t0 = Clock::now();
    pfNext = pf.ingest(tokens.data(), N, chunkSize);
    const double ms = elapsedMs(t0, Clock::now());
    runs.push_back(ms);
    bestMs = std::min(bestMs, ms);
    if (r == 0) got = capture(eng, N, 0, eng.parity() ^ 1u);
  }
  std::sort(runs.begin(), runs.end());
  std::printf("prefill c%u:  med %.2f ms (%.0f tok/s), min %.2f ms (%.0f tok/s), next=%u\n",
              chunkSize, runs[1], double(N) * 1e3 / runs[1], bestMs, double(N) * 1e3 / bestMs, pfNext);

  if (!skipRef) {
    double maxLogitDiff = 0;
    for (size_t i = 0; i < ref.logits.size(); ++i)
      maxLogitDiff = std::max(maxLogitDiff, std::fabs(double(got.logits[i]) - double(ref.logits[i])));
    const double logitRel = relL2(got.logits, ref.logits);
    std::printf("logits: argmax ref=%u got=%u (%s), relL2=%.5f, maxAbs=%.4f\n",
                ref.argmax, got.argmax, ref.argmax == got.argmax ? "MATCH" : "DIFF", logitRel, maxLogitDiff);

    double worstS = 0;
    size_t worstSL = 0;
    for (size_t i = 0; i < ref.S.size(); ++i) {
      const double e = relL2(got.S[i], ref.S[i]);
      if (e > worstS) worstS = e, worstSL = i;
      if (showLayers) {
        double rN = 0, gN = 0;
        for (float v : ref.S[i]) rN += double(v) * v;
        for (float v : got.S[i]) gN += double(v) * v;
        std::printf("  gdn[%2zu] S relL2=%.5f (|ref|=%.3f |got|=%.3f)\n", i, e, std::sqrt(rN), std::sqrt(gN));
      }
    }
    if (showLayers) {
      for (size_t i = 0; i < ref.kScales.size(); ++i) {
        double num = 0, den = 0;
        for (size_t j = 0; j < ref.kScales[i].size(); ++j) {
          const double d = double(got.kScales[i][j]) - double(ref.kScales[i][j]);
          num += d * d;
          den += double(ref.kScales[i][j]) * ref.kScales[i][j];
        }
        std::printf("  attn[%2zu] kScale relL2=%.5f\n", i, den > 0 ? std::sqrt(num / den) : std::sqrt(num));
      }
      double rP = 0, gP = 0;
      for (float v : ref.pleHist) rP += double(v) * v;
      for (float v : got.pleHist) gP += double(v) * v;
      std::printf("  pleHist |ref|=%.3f |got|=%.3f\n", std::sqrt(rP), std::sqrt(gP));
    }
    size_t convDiffs = 0;
    for (size_t i = 0; i < ref.conv.size(); ++i)
      for (size_t j = 0; j < ref.conv[i].size(); ++j)
        convDiffs += (ref.conv[i][j] != got.conv[i][j]);
    std::printf("gdn: worst S relL2=%.5f (gdn_idx=%zu, %s 2%%), conv exact diffs=%zu\n",
                worstS, worstSL, worstS <= 0.02 ? "PASS" : "FAIL", convDiffs);

    size_t kDiff = 0, vDiff = 0, kTot = 0, vTot = 0;
    int maxKD = 0, maxVD = 0;
    double maxKs = 0, maxVs = 0;
    for (size_t i = 0; i < ref.kCodes.size(); ++i) {
      for (size_t j = 0; j < ref.kCodes[i].size(); ++j) {
        const int d = std::abs(int(ref.kCodes[i][j]) - int(got.kCodes[i][j]));
        if (d) ++kDiff, maxKD = std::max(maxKD, d);
        ++kTot;
      }
      for (size_t j = 0; j < ref.vCodes[i].size(); ++j) {
        const int d = std::abs(int(ref.vCodes[i][j]) - int(got.vCodes[i][j]));
        if (d) ++vDiff, maxVD = std::max(maxVD, d);
        ++vTot;
      }
      for (size_t j = 0; j < ref.kScales[i].size(); ++j)
        maxKs = std::max(maxKs, std::fabs(double(ref.kScales[i][j]) - double(got.kScales[i][j])));
      for (size_t j = 0; j < ref.vScales[i].size(); ++j)
        maxVs = std::max(maxVs, std::fabs(double(ref.vScales[i][j]) - double(got.vScales[i][j])));
    }
    std::printf("kv: kDiff=%zu/%zu (maxD=%d, maxScaleD=%.3e), vDiff=%zu/%zu (maxD=%d, maxScaleD=%.3e)\n",
                kDiff, kTot, maxKD, maxKs, vDiff, vTot, maxVD, maxVs);
    std::printf("pleHist: relL2=%.5f\n", relL2(got.pleHist, ref.pleHist));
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
  return 0;
}
