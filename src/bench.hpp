#pragma once

#include "speculate.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace q4e {

struct BenchOptions {
  std::string prompts = "tools/bench_prompts.json"; // its "short" prompts
  std::string out;                                  // JSON lines of each request, when set
  uint32_t rounds = 5;
  uint32_t maxTokens = 512;
  std::optional<uint64_t> nonceSeed; // fixed PRNG seed for prompt nonces (random when unset)
  TreePolicy policy;
  SamplingParams sampling;
};

// The glimmer bench's short-prompt decode measurement on this engine: each
// round sends every short prompt behind a fresh nonce, and decode tok/s is
// the median over rounds of each round's mean over the prompts (bench.py's
// "Decode, all short prompts"), with splash's definitions of each request's
// rates (server/metrics.py).
int runBench(Engine &target, DraftModel &draft, const BenchOptions &options);

} // namespace q4e
