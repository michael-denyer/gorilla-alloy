#pragma once

#include "speculate.hpp"

#include <string>

namespace q4e {

struct BenchOptions {
  std::string prompts = "/tmp/glimmer-bench/bench/prompts.json"; // its "short" prompts
  std::string out;                                                // JSON lines of each request, when set
  uint32_t rounds = 5;
  uint32_t maxTokens = 512;
  bool fourBitDraft = false; // DraftModel's IQ4_NL draft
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
