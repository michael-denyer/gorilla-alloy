// Feeds a target dump's tokens (`gorilla-alloy ref-target-dump`) to the GPU engine, the
// prompt in chunks of 16, as `gorilla-alloy greedy` does below 33 tokens, then one token a step. At each
// position it compares the GPU's captures (the mixer mix of layers 20..36)
// with the reference's; at each generated position, the GPU's best token and
// logit with its logit of the reference's token. Each position also counts
// the layers whose eight routed experts differ from the reference's.
// greedy_trace GGUF METALLIB TARGET_DUMP [PROMPT_ROWS [DETAIL_POSITION]]
// (prompt rows a step, default 16; the largest channel differences of each
// capture at DETAIL_POSITION)
#include "../src/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace q4e;

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: greedy_trace GGUF METALLIB TARGET_DUMP [PROMPT_ROWS]\n");
    return 2;
  }
  try {
    FILE *f = std::fopen(argv[3], "rb");
    if (!f) throw std::runtime_error("cannot open the target dump");
    uint32_t h[3];
    if (std::fread(h, 4, 3, f) != 3 || (h[0] != 0x44543451 && h[0] != 0x45543451))
      throw std::runtime_error("not a target dump");
    const uint32_t prompt = h[1], total = h[2];
    const bool haveRoutes = h[0] == 0x45543451;
    constexpr size_t kCap = 5 * 2048;
    std::vector<uint32_t> tokens(total);
    std::vector<float> caps(size_t(total - 1) * kCap);
    std::vector<uint8_t> routes(size_t(total - 1) * Engine::kLayers * 8);
    if (std::fread(tokens.data(), 4, total, f) != total || std::fread(caps.data(), 4, caps.size(), f) != caps.size() ||
        (haveRoutes && std::fread(routes.data(), 1, routes.size(), f) != routes.size()))
      throw std::runtime_error("short target dump");
    std::fclose(f);

    const uint32_t chunk = argc > 4 ? uint32_t(std::atoi(argv[4])) : Engine::kMaxRows;
    const long detail = argc > 5 ? std::atol(argv[5]) : -1;
    if (chunk < 1 || chunk > Engine::kMaxRows) throw std::runtime_error("PROMPT_ROWS is 1 to 16");
    Engine engine(argv[1], argv[2]);
    engine.reset();
    double worstPrompt = 0;
    for (uint32_t at = 0; at + 1 < total;) {
      const uint32_t rows = at < prompt ? std::min(chunk, prompt - at) : 1;
      const std::vector<uint32_t> best = engine.forward(tokens.data() + at, rows);
      engine.accept(rows);
      const auto *gpuCaps = reinterpret_cast<const float *>(engine.s.captures.host);
      const auto *logits = reinterpret_cast<const float *>(engine.s.logits.host);
      const auto *ids = reinterpret_cast<const uint32_t *>(engine.s.ids.host);
      const auto *router = reinterpret_cast<const float *>(engine.s.routerLogits.host);
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t pos = at + r;
        double err = 0, layerErr[5]; // relative L2 errors of the five layers' captures, and the worst
        for (uint32_t L = 0; L < 5; ++L) {
          const float *g = gpuCaps + r * kCap + L * 2048, *c = caps.data() + size_t(pos) * kCap + L * 2048;
          double num = 0, den = 0;
          for (uint32_t i = 0; i < 2048; ++i) num += (g[i] - c[i]) * double(g[i] - c[i]), den += double(c[i]) * c[i];
          err = std::max(err, layerErr[L] = std::sqrt(num / std::max(den, 1e-30)));
          if (long(pos) != detail) continue;
          uint32_t order[2048];
          for (uint32_t i = 0; i < 2048; ++i) order[i] = i;
          std::partial_sort(order, order + 6, order + 2048,
                            [&](uint32_t a, uint32_t b) { return std::fabs(g[a] - c[a]) > std::fabs(g[b] - c[b]); });
          double rest = 0, restDen = 0;
          for (uint32_t k = 6; k < 2048; ++k)
            rest += (g[order[k]] - c[order[k]]) * double(g[order[k]] - c[order[k]]),
                restDen += double(c[order[k]]) * c[order[k]];
          std::printf("detail pos %u layer %u: rms ref %.4f;", pos, 20 + 4 * L, std::sqrt(den / 2048));
          for (uint32_t k = 0; k < 6; ++k) std::printf(" [%u] gpu %.4f ref %.4f;", order[k], g[order[k]], c[order[k]]);
          std::printf(" rel err without these 6: %.2e\n", std::sqrt(rest / std::max(restDen, 1e-30)));
        }
        int differing = 0, first = -1; // layers whose routed experts differ from the reference's, and the first
        float gap = 0; // at the first: the GPU's logit of its worst expert the reference lacks, less its best the reference took
        for (uint32_t L = 0; haveRoutes && L < Engine::kLayers; ++L) {
          uint32_t gpu[8], ref[8];
          for (uint32_t k = 0; k < 8; ++k)
            gpu[k] = ids[(L * Engine::kMaxRows + r) * 9 + k], ref[k] = routes[(size_t(pos) * Engine::kLayers + L) * 8 + k];
          std::sort(gpu, gpu + 8);
          std::sort(ref, ref + 8);
          if (std::equal(gpu, gpu + 8, ref)) continue;
          if (++differing > 1) continue;
          first = int(L);
          const float *lg = router + (L * Engine::kMaxRows + r) * 256;
          float worstOwn = INFINITY, bestMissed = -INFINITY;
          for (uint32_t k = 0; k < 8; ++k) {
            if (!std::binary_search(ref, ref + 8, gpu[k])) worstOwn = std::min(worstOwn, lg[gpu[k]]);
            if (!std::binary_search(gpu, gpu + 8, ref[k])) bestMissed = std::max(bestMissed, lg[ref[k]]);
          }
          gap = worstOwn - bestMissed;
        }
        if (pos + 1 < prompt) {
          worstPrompt = std::max(worstPrompt, err);
          std::printf("prompt %3u token %6u  capture err by layer 20..36: %.2e %.2e %.2e %.2e %.2e  routes differ "
                      "at %d layers, first %d (gpu router gap %.4f)\n",
                      pos, tokens[pos], layerErr[0], layerErr[1], layerErr[2], layerErr[3], layerErr[4], differing,
                      first, gap);
          continue;
        }
        const float *l = logits + size_t(r) * Engine::kVocab;
        const uint32_t want = tokens[pos + 1], got = best[r];
        float second = -INFINITY;
        for (uint32_t v = 0; v < Engine::kVocab; ++v)
          if (v != got) second = std::max(second, l[v]);
        std::printf("gen %3u  capture err %.2e  gpu %6u ref %6u %s  best - ref %.4f  best - second %.4f  routes "
                    "differ at %d layers, first %d (gpu router gap %.4f)\n",
                    pos + 1 - prompt, err, got, want, got == want ? "same" : "DIFF", l[got] - l[want],
                    l[got] - second, differing, first, gap);
      }
      at += rows;
    }
    std::printf("prompt positions: worst capture err %.2e\n", worstPrompt);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "greedy_trace: %s\n", e.what());
    return 1;
  }
  return 0;
}
