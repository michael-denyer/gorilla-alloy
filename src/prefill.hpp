#pragma once

#include "engine.hpp"

#include <cstdint>
#include <functional>
#include <optional>

namespace q4e {

class Encoder;

// Chunked prefill engine (up to kMaxChunk rows per chunk) reusing target Engine's existing
// repacked weight buffers (DenseM2d, native IQ expert planes, shared planes, BF16 router,
// interleaved Q8_0 hc inject) with zero extra weight RAM.
class Prefill {
public:
  using CaptureCallback = std::function<void(Encoder &enc, BufView captures, uint32_t rows)>;

  static constexpr uint32_t kMaxChunk = 2048;
  static constexpr uint32_t kGdnBlock = 16;
  static constexpr uint32_t kMaxBlocks = kMaxChunk / kGdnBlock;

  static bool enabled(const Engine &eng);

  // Allocates the bf16/fp32 prefill scratch bound to `eng`, ~340 MiB at the default 32K context length.
  explicit Prefill(Engine &eng);

  // Ingests prompt[startPos..count-1] into `eng` (startPos must match eng.position() with fold()==0),
  // runs Engine::head(enc, 1) on the final token, sets eng.position()=count with fold_=0,
  // and returns the predicted first generated token (also left in eng.s.logits[0]).
  // If `onCaptures` is set, invokes it on each chunk's F32 captures [rows][5][2048]
  // inside the chunk's Encoder before finishing the chunk (capture writes are skipped for chunks
  // strictly outside DFlash2's 2048-token window).
  // `beforeChunk` runs before each chunk and returns whether to go on. After a false, ingest returns
  // nothing and `eng` needs reset().
  std::optional<uint32_t> ingest(const uint32_t *tokens, uint32_t count, uint32_t chunkSize = 0,
                                 const CaptureCallback &onCaptures = {}, uint32_t startPos = 0,
                                 const std::function<bool()> &beforeChunk = {});

  // Runs prefill over tokens[0..count-1] including layer-39 MoE, finalHyper, and the
  // output head on every row (in 64-row BF16 batches), invoking callbacks per chunk/batch.
  // Used by tools/extract_kd to export offline KD captures and top-K target logits.
  void extract(const uint32_t *tokens, uint32_t count, uint32_t chunkSize,
               const std::function<void(uint32_t pos0, uint32_t rows, const float *captures)> &onCaptures,
               const std::function<void(uint32_t pos0, uint32_t rows, const uint16_t *logitsBf16)> &onLogits);

private:
  void ensureTokens(uint32_t count);
  void ingestChunk(Encoder &enc, uint32_t pos0, uint32_t rows, uint32_t convInHalf, uint32_t qsaPendHalf, bool isFinal,
                   bool wantCaptures, bool allRowsHead = false);
  void hcNorm(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew);
  void moeCombineHcNorm(Encoder &enc, const HyperWeights &h, uint32_t rows, BufView wPrev, BufView wNew);
  void hcDownUp(Encoder &enc, const HyperWeights &h, uint32_t rows);
  void gdn(Encoder &enc, uint32_t L, uint32_t rows, uint32_t convInHalf);
  void attention(Encoder &enc, uint32_t L, uint32_t pos0, uint32_t rows, uint32_t qsaPendHalf);
  void moe(Encoder &enc, uint32_t L, uint32_t rows, bool skipCombine = false);
  void ple(Encoder &enc, uint32_t pos0, uint32_t rows);

  Engine &eng_;
  // Token buffer (grown as needed for long prompts).
  BufView allTokens_;
  uint32_t allTokensCap_ = 0;

  // Per-chunk scratch (allocated for kMaxChunk rows, 16-row aligned).
  BufView streams_, nBf_, nCodes_, nScales_, lowBf_, hcPart_, hcDone_, xBf_, branchBf_, w0_, w1_;
  BufView P_, BA_, gdnKq_, vGdn_, oGdn_, hOutBf_, gdnSol_;
  BufView Q_, K_, V_, qOut_, qCodes_, qScales_, gOutBf_;
  BufView qsaQ_, qsaK_, qsaQBf_, qsaScores_, qsaCodes_, qsaScales_, qsaLimits_, qsaMasks_;
  BufView qsaUnionLists_, qsaUnionCounts_;
  uint32_t qsaScoreStride_ = 0;
  uint32_t qsaMaskWords_ = 0;
  BufView routerLogits_, ids_, routeW_, sharedGate_;
  BufView expSlots_, expSlotRows_, tileBuf_;
  BufView expActBf_, expOutBf_, sharedActBf_, sharedOutBf_;
  BufView pleEntries_, pleRows_, pleK_, pleV_, pleCin_, pleGated_;
  BufView i8Act_, i8Codes_, i8Scales_, i8Terms_;
  BufView captures_;
  BufView kdHeadBuf_; // lazily allocated on first extract() call
  BufView stageArena_; // aliased scratch shared by mutually-exclusive hc/ple/gdn/attn+qsa/moe stages
};

} // namespace q4e
