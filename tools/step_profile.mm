// GPU time of each kernel in a target step, one row and ROWS rows, after a
// short prompt: every dispatch runs alone (Gpu::profiling), so the table's
// sum exceeds an unprofiled step's GPU time by the per-dispatch overhead,
// which the last lines show.
// The tokens are a target dump's (tools/greedy_trace.mm reads the same
// format), so the experts are routed as in real text.
// step_profile GGUF METALLIB TARGET_DUMP [ROWS] [STEPS]
#include "../src/encoder.hpp"
#include "../src/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using namespace q4e;

namespace {

std::vector<uint32_t> text; // the dump's tokens
uint32_t at = 0;            // the next token to feed

struct Times {
  double gpu = 0, wall = 0, encode = 0; // seconds a step: GPU, forward() on the CPU's clock, encoding before the commit
};

// `steps` steps of `rows` rows, a chain of the text's next tokens, each committing every row.
Times run(Engine &engine, uint32_t rows, uint32_t steps) {
  Times t;
  for (uint32_t i = 0; i < steps; ++i) {
    if (at + rows > text.size() || engine.position() + rows > engine.maxContext()) {
      engine.reset();
      at = 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    engine.forward(text.data() + at, rows);
    t.wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    t.gpu += engine.lastGpuSeconds();
    t.encode += engine.lastEncodeSeconds();
    engine.accept(rows);
    at += rows;
  }
  t.gpu /= steps, t.wall /= steps, t.encode /= steps;
  return t;
}

void report(Engine &engine, uint32_t rows, uint32_t steps) {
  Gpu &gpu = engine.gpu();
  const Times plain = run(engine, rows, steps);
  gpu.kernelTimes.clear();
  gpu.profiling = true;
  run(engine, rows, steps);
  gpu.profiling = false;
  std::vector<std::pair<std::string, Gpu::KernelTime>> rowsByTime(gpu.kernelTimes.begin(), gpu.kernelTimes.end());
  std::sort(rowsByTime.begin(), rowsByTime.end(),
            [](const auto &a, const auto &b) { return a.second.seconds > b.second.seconds; });
  double total = 0;
  uint64_t calls = 0;
  for (const auto &[name, t] : rowsByTime) total += t.seconds, calls += t.calls;
  std::printf("\n%u-row step: %.2f ms GPU unprofiled; profiled kernels %.2f ms in %llu dispatches a step\n", rows,
              1e3 * plain.gpu, 1e3 * total / steps, static_cast<unsigned long long>(calls / steps));
  std::printf("unprofiled forward(): %.2f ms wall, of which %.2f ms encoding before the commit\n", 1e3 * plain.wall,
              1e3 * plain.encode);
  // The last step's routed experts: distinct ones a layer, and their bytes against the measured bandwidth.
  const auto *ids = reinterpret_cast<const uint32_t *>(engine.s.ids.host);
  double distinct = 0, expertBytes = 0;
  for (uint32_t L = 0; L < Engine::kLayers; ++L) {
    std::vector<bool> seen(256);
    uint32_t n = 0;
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t k = 0; k < 8; ++k) {
        const uint32_t e = ids[(L * Engine::kMaxRows + r) * 9 + k];
        if (e < 256 && !seen[e]) seen[e] = true, ++n;
      }
    const LayerWeights &w = engine.layers[L];
    distinct += n;
    expertBytes += double(n) * (w.gateExps.expertBytes + w.upExps.expertBytes + w.downExps.expertBytes);
  }
  std::printf("routed experts: %.1f distinct a layer, %.0f MB a step, %.2f ms at 273.5 GB/s\n",
              distinct / Engine::kLayers, expertBytes / 1e6, 1e3 * expertBytes / 273.5e9);
  std::printf("%-48s %8s %10s %7s %10s\n", "kernel", "calls", "ms/step", "share", "us/call");
  for (const auto &[name, t] : rowsByTime)
    std::printf("%-48s %8.0f %10.3f %6.1f%% %10.1f\n", name.c_str(), double(t.calls) / steps, 1e3 * t.seconds / steps,
                100 * t.seconds / total, 1e6 * t.seconds / t.calls);
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: step_profile GGUF METALLIB TARGET_DUMP [ROWS] [STEPS]\n");
    return 2;
  }
  try {
    FILE *f = std::fopen(argv[3], "rb");
    if (!f) throw std::runtime_error("cannot open the target dump");
    uint32_t h[3];
    if (std::fread(h, 4, 3, f) != 3 || (h[0] != 0x44543451 && h[0] != 0x45543451))
      throw std::runtime_error("not a target dump");
    text.resize(h[2]);
    if (std::fread(text.data(), 4, h[2], f) != h[2]) throw std::runtime_error("short target dump");
    std::fclose(f);
    const uint32_t rows = argc > 4 ? uint32_t(std::atoi(argv[4])) : 11;
    const uint32_t steps = argc > 5 ? uint32_t(std::atoi(argv[5])) : 8;
    Engine engine(argv[1], argv[2]);
    engine.reset();
    run(engine, 16, 4); // first touch of the weights
    report(engine, 1, steps);
    report(engine, rows, steps);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "step_profile: %s\n", e.what());
    return 1;
  }
  return 0;
}
