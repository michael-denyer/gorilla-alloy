#pragma once

#include <cstdint>

namespace q4e {

// What Speculator::generate reports of a reply. Unlike speculate.hpp, this header needs no Metal.
struct GenerationStats {
  uint32_t promptTokens = 0, cachedTokens = 0, generated = 0;
  // The draft rows verified and accepted. A cycle counts whole, also when emit ends the reply inside it.
  uint32_t cycles = 0, drafted = 0, accepted = 0;
  uint32_t firstEmission = 0;                     // tokens emitted with the first one
  double ttft = 0;                                // start to the first token, seconds
  double decode = 0;                              // first token to done, seconds
  // The decode cycles' wall time in the draft's context and proposal, the
  // tree's building and the target's verify step with its commit, seconds.
  double draftTime = 0, buildTime = 0, verifyTime = 0;
  double verifyGpuTime = 0; // the verify steps' GPU time, first command buffer's start to the last's end, seconds
  uint32_t lookupCycles = 0, lookupAccepted = 0; // cycles the lookup chain added rows, tokens accepted on them
  uint32_t onlineCostRejected = 0;               // adaptive onlineCost samples outside bounds checks
  bool stopped = false;                          // ended at a stop token
  bool cancelled = false;                         // ended because emit or beforeChunk returned false
};

} // namespace q4e
