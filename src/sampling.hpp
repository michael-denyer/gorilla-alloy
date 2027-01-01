#pragma once

#include "engine.hpp"
#include "sampling_cpu.hpp"

#include <cstdint>
#include <vector>

namespace q4e {

struct TreeSampleResult {
  std::vector<uint32_t> path; // accepted verify tree row indices starting with 0
  uint32_t bonusToken = 0;    // next token sampled after path.back()
};

// GPU-accelerated sampler (with exact CPU fallback on candidate buffer overflow).
// Used only when params.temperature > 0.
class Sampler {
public:
  static constexpr uint32_t kMaxExtract = 4096;

  explicit Sampler(Gpu &gpu);

  // True when every tree node unconditionally draws one uniform from rng and can be
  // sampled in parallel inside the verify command buffer (enabling draft_.proposeAhead).
  static bool canBatchSample(const SamplingParams &params, uint32_t vocab);

  // True when top-k / top-p candidates for all rows can be pre-extracted in one dispatch
  // inside the verify command buffer before CPU tree-walking.
  static bool canBatchExtract(const SamplingParams &params, uint32_t vocab);

  // Encode multi-row GPU sampling (for canBatchSample) into an open verify Encoder,
  // writing sampled token IDs directly into outTokens[0..rows-1] (e.g. target.s.argmax).
  void encodeBatchSample(Encoder &enc, BufView logits, BufView outTokens, uint32_t row0, uint32_t rows, uint32_t vocab,
                         const SamplingParams &params, const float *rowU);

  // Encode multi-row GPU candidate extraction (for top-k / top-p) into an open verify Encoder.
  void encodeBatchExtract(Encoder &enc, BufView logits, uint32_t row0, uint32_t rows, uint32_t vocab,
                          const SamplingParams &params);

  // Walk a verify tree using stats/candidates previously populated by encodeBatchExtract.
  TreeSampleResult sampleTreePreextracted(BufView logits, uint32_t vocab, const uint32_t *tokens,
                                          const int32_t *parents, uint32_t rows, const SamplingParams &params,
                                          SamplingRng &rng);

  // Sample one token from logits[row][0..vocab-1].
  uint32_t sampleRow(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params, SamplingRng &rng);

  // One node of a verify tree: draws the next token into *outToken as sampleRow() does,
  // and returns the index of the child that is that token, or -1 if none is. The draw
  // never looks at the children, so the tree cannot change what a seed gives.
  int sampleTreeNode(BufView logits, uint32_t row, uint32_t vocab, const uint32_t *children, uint32_t childCount,
                     const SamplingParams &params, SamplingRng &rng, uint32_t *outToken);

  // Walks a verify tree from row 0 for as long as it holds the sampled tokens.
  TreeSampleResult sampleTree(BufView logits, uint32_t vocab, const uint32_t *tokens, const int32_t *parents,
                              uint32_t rows, const SamplingParams &params, SamplingRng &rng);

private:
  struct RowStats {
    float zMax;
    float sumOut;
    uint32_t count;
    uint32_t overflow;
    uint32_t sampled;
    uint32_t argmax;
  };
  struct Cand {
    uint32_t id;
    float logit;
  };

  void encodePass(Encoder &enc, BufView logits, BufView outTokens, bool writeArgmax, uint32_t row0, uint32_t rows,
                  uint32_t vocab, const SamplingParams &params, float extractOffset, uint32_t maxExtract,
                  const float *rowU, bool needSample);
  void dispatchExtract(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                       float extractOffset, uint32_t maxExtract, float u, bool needSample);
  bool tryBuildExactFromGpu(const RowStats &stats, const Cand *raw, uint32_t vocab, float extractOffset,
                            const SamplingParams &params, FilteredDistribution &out) const;
  uint32_t samplePreextractedRow(BufView logits, uint32_t row, uint32_t vocab, const SamplingParams &params,
                                 SamplingRng &rng);

  Gpu &gpu_;
  BufView statsBuf_;
  BufView candsBuf_;
  BufView splitBuf_;
  BufView dummyOutTok_;
};

} // namespace q4e
