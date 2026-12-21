// Steps the GPU engine and the CPU reference through a target dump's tokens
// one at a time, the reference routing to the GPU's experts at every layer
// (Model::pinnedRoutes), and compares each position's captures and logits.
// With routes pinned, only rounding separates the two, so a capture error
// that grows with position is a bug in carried state.
// pinned_check GGUF METALLIB TARGET_DUMP [POSITIONS]
#include "../src/engine.hpp"
#include "../src/gguf.hpp"
#include "../src/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace q4e;

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: pinned_check GGUF METALLIB TARGET_DUMP [POSITIONS]\n");
    return 2;
  }
  try {
    FILE *f = std::fopen(argv[3], "rb");
    if (!f) throw std::runtime_error("cannot open the target dump");
    uint32_t h[3];
    if (std::fread(h, 4, 3, f) != 3 || (h[0] != 0x44543451 && h[0] != 0x45543451))
      throw std::runtime_error("not a target dump");
    std::vector<uint32_t> tokens(h[2]);
    if (std::fread(tokens.data(), 4, h[2], f) != h[2]) throw std::runtime_error("short target dump");
    std::fclose(f);
    const uint32_t positions = std::min<uint32_t>(argc > 4 ? uint32_t(std::atoi(argv[4])) : h[2] - 1, h[2] - 1);

    Engine engine(argv[1], argv[2]);
    GgufModel model(argv[1]);
    ref::Model reference(model);
    engine.reset();
    reference.reset();
    std::vector<uint8_t> pinned(Engine::kLayers * 8);
    reference.pinnedRoutes = pinned.data();
    double worst = 0;
    uint32_t sameTop = 0;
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
        worst = std::max(worst, err[L]);
      }
      const auto *gpuLogits = reinterpret_cast<const float *>(engine.s.logits.host);
      const uint32_t refTop = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
      double num = 0, den = 0;
      for (uint32_t v = 0; v < Engine::kVocab; ++v)
        num += (gpuLogits[v] - logits[v]) * double(gpuLogits[v] - logits[v]), den += double(logits[v]) * logits[v];
      sameTop += gpuTop == refTop;
      std::printf("pos %3u token %6u  capture err by layer 20..36: %.2e %.2e %.2e %.2e %.2e  logits err %.2e  top %s\n",
                  pos, tokens[pos], err[0], err[1], err[2], err[3], err[4], std::sqrt(num / std::max(den, 1e-30)),
                  gpuTop == refTop ? "same" : "DIFF");
      std::fflush(stdout);
    }
    std::printf("%u positions: worst capture err %.2e, same top token at %u\n", positions, worst, sameTop);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "pinned_check: %s\n", e.what());
    return 1;
  }
  return 0;
}
