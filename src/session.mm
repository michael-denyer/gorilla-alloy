#include "session.hpp"

#include <cstring>

namespace q4e {

namespace {
bool goesOnFrom(const std::vector<uint32_t> &prompt, const std::vector<uint32_t> &cached) {
  return !cached.empty() && prompt.size() > cached.size() &&
         std::memcmp(cached.data(), prompt.data(), cached.size() * sizeof(uint32_t)) == 0;
}
} // namespace

uint32_t Session::resume(const std::vector<uint32_t> &prompt) {
  if (liveValid_ && goesOnFrom(prompt, engine_.history())) {
    engine_.flushPending();
    return engine_.position();
  }
  if (promptSnap_.valid() && goesOnFrom(prompt, promptSnap_.tokens)) {
    engine_.restoreSnapshot(promptSnap_);
    draft_.restoreSnapshot(draftPromptSnap_);
    return uint32_t(promptSnap_.tokens.size());
  }
  promptSnap_.clear();
  liveValid_ = false;
  return 0;
}

void Session::abandonReply() {
  // A draft proposal submitted ahead may still be running, and it writes the buffers reused next. The next
  // prompt resets the engine and the draft, so nothing else of the reply has to be undone.
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [engine_.gpu().queue() commandBuffer];
    [cb commit];
    [cb waitUntilCompleted];
  }
  liveValid_ = false;
}

GenerationStats Session::generate(const std::vector<uint32_t> &prompt, uint32_t maxTokens, const TreePolicy &policy,
                                  const std::function<bool(uint32_t)> &emit, const SamplingParams &sampling,
                                  const std::function<bool()> &beforeChunk) {
  try {
    const uint32_t cachedTokens = resume(prompt);
    const GenerationStats stats = speculator_.generate(
        prompt, maxTokens, policy, emit, sampling, cachedTokens,
        [&] {
          engine_.saveSnapshot(promptSnap_);
          draft_.saveSnapshot(draftPromptSnap_);
        },
        beforeChunk);
    // A cancelled generation leaves part of a prompt, or a state that usually goes past the end of the reply, so the
    // next turn starts from the snapshot. What the snapshot relies on has not changed since it was saved.
    liveValid_ = !stats.cancelled && engine_.position() == draft_.contextLength();
    return stats;
  } catch (...) {
    abandonReply();
    promptSnap_.clear();
    throw;
  }
}

} // namespace q4e
