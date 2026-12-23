#pragma once

#include "engine.hpp"

#include <cstdint>
#include <functional>
#include <optional>

namespace q4e {

class Encoder;

// Chunked prefill engine (64-256 rows per chunk) reusing target Engine's existing
// repacked weight buffers (DenseM2d, native IQ expert planes, shared planes, BF16 router,
// interleaved Q8_0 hc inject) with zero extra weight RAM.
class Prefill {
public:
  using CaptureCallback = std::function<void(Encoder &enc, BufView captures, uint32_t rows)>;

  static constexpr uint32_t kMaxChunk = 2048;
  static constexpr uint32_t kGdnBlock = 32;
  static constexpr uint32_t kMaxBlocks = kMaxChunk / kGdnBlock;

  static bool enabled(const Engine &eng);
  static uint32_t defaultChunkSize();

  // Lazily allocates ~65 MB of bf16/fp32 prefill scratch bound to `eng`.
  explicit Prefill(Engine &eng);

  // Ingests prompt[startPos..count-1] into `eng` (startPos must match eng.position() with fold()==0),
  // runs Engine::head(enc, 1) on the final token, sets eng.position()=count with fold_=0,
  // and returns the predicted first generated token (also left in eng.s.logits[0]).
  // If `onCaptures` is set, invokes it on each chunk's F32 captures [rows][5][2048]
  // inside the chunk's Encoder before finishing the chunk.
  // `beforeChunk` runs before each chunk and returns whether to go on. After a false, ingest returns
  // nothing and `eng` needs reset().
  std::optional<uint32_t> ingest(const uint32_t *tokens, uint32_t count, uint32_t chunkSize = 0,
                                 const CaptureCallback &onCaptures = {}, uint32_t startPos = 0,
                                 const std::function<bool()> &beforeChunk = {});

private:
  void ensureTokens(uint32_t count);
  void ingestChunk(Encoder &enc, uint32_t pos0, uint32_t rows, uint32_t convInHalf, uint32_t qsaPendHalf, bool isFinal,
                   bool wantCaptures);
  void hcNorm(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew);
  void hcDownUp(Encoder &enc, const HyperWeights &h, uint32_t rows);
  void gdn(Encoder &enc, uint32_t L, uint32_t rows, uint32_t convInHalf);
  void attention(Encoder &enc, uint32_t L, uint32_t pos0, uint32_t rows, uint32_t qsaPendHalf);
  void moe(Encoder &enc, uint32_t L, uint32_t rows);
  void ple(Encoder &enc, uint32_t pos0, uint32_t rows);
  void zeroTail(Encoder &enc, BufView buf, uint32_t width, uint32_t rows);

  Engine &eng_;
  // Token buffer (grown as needed for long prompts).
  BufView allTokens_;
  uint32_t allTokensCap_ = 0;

  // Per-chunk scratch (allocated for kMaxChunk rows, 16-row aligned).
  BufView streams_, nBf_, lowBf_, xBf_, branchBf_, w0_, w1_;
  BufView P_, BA_, qGdn_, kGdn_, vGdn_, logDecay_, beta_, oGdn_, hOutBf_;
  BufView gdnW_, gdnU_, gdnM_, gdnG_, gdnGte_, gdnGend_;
  BufView Q_, K_, V_, qOut_, gOutBf_;
  BufView qsaQ_, qsaK_, qsaQBf_, qsaScores_, qsaSel_;
  uint32_t qsaScoreStride_ = 0;
  BufView routerLogits_, ids_, routeW_, sharedGate_;
  BufView expSlots_, expSlotRows_, tileBuf_;
  BufView expActBf_, expOutBf_, sharedActBf_, sharedOutBf_;
  BufView pleIdx_, pleRows_, pleK_, pleV_, pleCin_, pleGated_;
  BufView captures_;
  BufView stageArena_; // aliased scratch shared by mutually-exclusive hc/ple/gdn/attn+qsa/moe stages
};

} // namespace q4e
