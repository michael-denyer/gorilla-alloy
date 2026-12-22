#pragma once

#include "speculate.hpp"

#include <functional>
#include <optional>
#include <vector>

namespace q4e {

// Thrown by a callback of Session::generate to end the generation.
struct StopEarly {};

// Speculative decoding that keeps the state after its last prompt and after its last reply, so that
// a prompt which goes on from either costs only its new tokens.
class Session {
public:
  Session(Engine &engine, DraftModel &draft) : engine_(engine), draft_(draft), speculator_(engine, draft) {}

  void warmup(const TreePolicy &policy) { speculator_.warmup(policy); }

  struct Result {
    uint32_t cachedTokens = 0;            // of the prompt, taken from the kept state
    std::optional<GenerationStats> stats; // empty when a callback threw StopEarly
  };
  // As Speculator::generate, from as far into the prompt as the kept state reaches.
  Result generate(const std::vector<uint32_t> &prompt, uint32_t maxTokens, const TreePolicy &policy,
                  const std::function<void(uint32_t)> &emit, const SamplingParams &sampling,
                  const std::function<void()> &beforeChunk);

private:
  // Brings back the state that `prompt` goes on from, and returns how many of its tokens that covers.
  uint32_t resume(const std::vector<uint32_t> &prompt);
  void abandonReply();

  Engine &engine_;
  DraftModel &draft_;
  Speculator speculator_;
  bool liveValid_ = false; // the engine and the draft hold the state after the last reply
  Engine::Snapshot promptSnap_;
  DraftModel::Snapshot draftPromptSnap_;
};

} // namespace q4e
