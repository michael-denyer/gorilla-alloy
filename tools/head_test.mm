// Checks the output head that computes no logits (Logits::None) against the full one, for the hidden states of a text
// and for states parallel to what the head leaves out of a token's weights, where its bound is nearly the logit: both
// must find the same best tokens, and no logit may be above its tile's bound.
#include "../src/encoder.hpp"
#include "../src/engine.hpp"
#include "../src/kernel_args.h"
#include "../src/layout_check.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>

using namespace q4e;

namespace {

constexpr uint32_t kTiles = Engine::kVocab / 32, kWidth = Engine::kHidden;

struct Result {
  uint32_t rows = 0, failures = 0, tiles = 0;
  double tightest = 0; // the largest part of a bound's margin that a logit used
};

void check(Engine &e, uint32_t rows, Result &result) {
  const auto best = [&](Logits logits) {
    Encoder enc(e);
    e.score(enc, rows, logits);
    enc.finish();
    const auto *tokens = reinterpret_cast<const uint32_t *>(e.s.argmax.host);
    return std::vector<uint32_t>(tokens, tokens + rows);
  };
  const std::vector<uint32_t> want = best(Logits::All), got = best(Logits::None);
  const auto *bounds = reinterpret_cast<const HeadBound *>(e.s.headBounds.host);
  result.rows += rows;
  result.tiles += *reinterpret_cast<const uint32_t *>(e.s.headGroups.host);
  for (uint32_t r = 0; r < rows; ++r) {
    result.failures += got[r] != want[r];
    for (uint32_t t = 0; t < kTiles; ++t) {
      const float *logits = reinterpret_cast<const float *>(e.s.logits.host) + size_t(r) * Engine::kVocab + t * 32;
      const float top = *std::max_element(logits, logits + 32);
      const HeadBound b = bounds[r * kTiles + t];
      result.failures += !(top <= b.bound);
      result.tightest = std::max(result.tightest, double(top - b.best) / double(b.bound - b.best));
    }
  }
}

// What the upper 4 bits of a token's Q6_K codes leave out of its weights, scaled to `length`.
std::vector<float> leftOut(const Weight &w, uint32_t token, float length) {
  std::vector<float> d(kWidth);
  double sum = 0;
  for (uint32_t k = 0; k < kWidth; ++k) {
    const uint8_t *block = w.t->data + token * w.rowBytes + k / 256 * 210;
    const uint32_t i = k % 256, quarter = i / 32 % 4;
    const uint32_t code = block[i / 128 * 64 + quarter % 2 * 32 + i % 32] >> (quarter / 2 * 4);
    __fp16 scale;
    std::memcpy(&scale, block + 208, 2);
    d[k] = (float(code & 3) - 1.5f) * scale * int8_t(block[192 + i / 16]);
    sum += d[k] * d[k];
  }
  for (float &v : d) v *= length / float(std::sqrt(sum));
  return d;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: head_test GGUF METALLIB TEXT\n");
    return 2;
  }
  Engine e(argv[1], argv[2]);
  std::stringstream text;
  text << std::ifstream(argv[3]).rdbuf();
  const std::vector<uint32_t> tokens = Tokenizer(e.model()).encode(text.str());
  uint32_t failures = 0;
  const auto report = [&](const char *what, const Result &r) {
    std::printf("%-32s %4u rows, %8u tiles rescored, at most %.3f of a bound's margin used, %u failures\n",
                what, r.rows, r.tiles, r.tightest, r.failures);
    failures += r.failures + (r.rows == 0);
  };

  for (const uint32_t rows : {1u, 2u, 7u, 8u, 9u, 15u, 16u}) {
    Result r;
    e.reset();
    for (uint32_t at = 0; at < 320 && at + rows <= tokens.size(); at += rows) {
      e.forward(&tokens[at], rows);
      e.accept(rows);
      check(e, rows, r);
    }
    report(("text, " + std::to_string(rows) + " rows a step").c_str(), r);
  }

  Result worst;
  std::mt19937 rng(5);
  for (uint32_t step = 0; step < 20; ++step) {
    const uint32_t rows = (step % 4 == 0) ? 7u : ((step % 4 == 1) ? 9u : ((step % 4 == 2) ? 15u : 16u));
    for (uint32_t r = 0; r < rows; ++r) {
      const std::vector<float> x = leftOut(e.output, rng() % Engine::kVocab, r % 2 ? -100.0f : 100.0f);
      std::memcpy(e.s.xBf16.host + r * kWidth * 2, bf16ProbeBuffer(e.gpu(), x).host, kWidth * 2);
    }
    check(e, rows, worst);
  }
  report("states along the left-out part", worst);

  Result tiny;
  for (const float length : {1e-3f, 1e-9f, 1e-18f, 1e-30f, 1e-36f, 0.0f}) {
    for (uint32_t r = 0; r < 16; ++r) {
      const std::vector<float> x = leftOut(e.output, rng() % Engine::kVocab, r % 2 ? -length : length);
      std::memcpy(e.s.xBf16.host + r * kWidth * 2, bf16ProbeBuffer(e.gpu(), x).host, kWidth * 2);
    }
    check(e, 16, tiny);
  }
  report("tiny states", tiny);
  return failures != 0;
}
