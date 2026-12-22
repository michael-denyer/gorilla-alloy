// Steps the GPU engine and the CPU reference through the tokens of a target
// dump, or of a text file in the chat template, one at a time, the reference
// routing to the GPU's experts at every layer (Model::pinnedRoutes), and
// compares each position's captures and logits.
// With routes pinned, only rounding separates the two, so a capture error
// that grows with position is a bug in carried state.
// pinned_check GGUF METALLIB TARGET_DUMP|TEXT [POSITIONS]
#include "../src/engine.hpp"
#include "../src/gguf.hpp"
#include "../src/reference.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4e;

namespace {

// 25% and 20% above the worst the first 30 positions of LICENSE reach on a correct build.
constexpr double kCaptureLimit = 0.065, kLogitsLimit = 0.045;

std::vector<uint32_t> readTokens(const char *path, const GgufModel &model) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error(std::string("cannot open ") + path);
  const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  uint32_t h[3] = {};
  if (bytes.size() >= sizeof h) std::memcpy(h, bytes.data(), sizeof h);
  if (h[0] != 0x44543451 && h[0] != 0x45543451) return chatTokens(Tokenizer(model), bytes);
  if (bytes.size() < sizeof h + uint64_t(h[2]) * 4) throw std::runtime_error("short target dump");
  std::vector<uint32_t> tokens(h[2]);
  std::memcpy(tokens.data(), bytes.data() + sizeof h, tokens.size() * 4);
  return tokens;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: pinned_check GGUF METALLIB TARGET_DUMP|TEXT [POSITIONS]\n");
    return 2;
  }
  try {
    GgufModel model(argv[1]);
    const std::vector<uint32_t> tokens = readTokens(argv[3], model);
    const uint32_t count = uint32_t(tokens.size());
    const uint32_t positions = std::min<uint32_t>(argc > 4 ? uint32_t(std::atoi(argv[4])) : count - 1, count - 1);
    if (!count || !positions) throw std::runtime_error("no positions to check");

    Engine engine(argv[1], argv[2]);
    ref::Model reference(model);
    engine.reset();
    reference.reset();
    std::vector<uint8_t> pinned(Engine::kLayers * 8);
    reference.pinnedRoutes = pinned.data();
    double worstCapture = 0, worstLogits = 0, smallestGap = INFINITY;
    bool failed = false;
    for (uint32_t pos = 0; pos < positions; ++pos) {
      const uint32_t gpuTop = engine.forward(&tokens[pos], 1)[0];
      engine.accept(1);
      const auto *ids = reinterpret_cast<const uint32_t *>(engine.s.ids.host);
      for (uint32_t L = 0; L < Engine::kLayers; ++L)
        for (uint32_t k = 0; k < 8; ++k) pinned[L * 8 + k] = uint8_t(ids[L * Engine::kMaxRows * 9 + k]);
      const ref::Vec logits = reference.step(tokens[pos]);

      const auto *gpuCaps = reinterpret_cast<const float *>(engine.s.captures.host);
      double err[5];
      for (uint32_t L = 0; L < 5; ++L) {
        const float *g = gpuCaps + L * 2048, *c = reference.captures.data() + L * 2048;
        double num = 0, den = 0;
        for (uint32_t i = 0; i < 2048; ++i) num += (g[i] - c[i]) * double(g[i] - c[i]), den += double(c[i]) * c[i];
        err[L] = std::sqrt(num / std::max(den, 1e-30));
        worstCapture = std::max(worstCapture, err[L]);
        failed = failed || !(err[L] <= kCaptureLimit);
      }
      const auto *gpuLogits = reinterpret_cast<const float *>(engine.s.logits.host);
      const uint32_t refTop = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
      double num = 0, den = 0, second = -INFINITY, maxDiff = 0;
      for (uint32_t v = 0; v < Engine::kVocab; ++v) {
        num += (gpuLogits[v] - logits[v]) * double(gpuLogits[v] - logits[v]), den += double(logits[v]) * logits[v];
        maxDiff = std::max(maxDiff, std::fabs(double(gpuLogits[v]) - logits[v]));
        if (v != refTop) second = std::max(second, double(logits[v]));
      }
      const double logitsErr = std::sqrt(num / std::max(den, 1e-30)), gap = logits[refTop] - second;
      worstLogits = std::max(worstLogits, logitsErr);
      smallestGap = std::min(smallestGap, gap);
      failed = failed || !(logitsErr <= kLogitsLimit) || gpuTop != refTop;
      std::printf("pos %3u token %6u  capture err by layer 20..36: %.2e %.2e %.2e %.2e %.2e  logits err %.2e  "
                  "(max %.3f)  top %s (gap %.3f)\n",
                  pos, tokens[pos], err[0], err[1], err[2], err[3], err[4], logitsErr, maxDiff,
                  gpuTop == refTop ? "same" : "DIFF", gap);
      std::fflush(stdout);
    }
    std::printf("%u positions: worst capture err %.2e (limit %.2e), worst logits err %.2e (limit %.2e), "
                "smallest top-two gap %.3f\n%s\n",
                positions, worstCapture, kCaptureLimit, worstLogits, kLogitsLimit, smallestGap,
                failed ? "FAILED" : "ok");
    return failed ? 1 : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "pinned_check: %s\n", e.what());
    return 1;
  }
}
