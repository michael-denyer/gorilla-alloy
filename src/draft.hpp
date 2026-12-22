#pragma once

#include "engine.hpp"
#include "safetensors.hpp"

#include <memory>
#include <vector>

namespace q4e {

class Encoder;

// The DFlash2 draft on the GPU (docs/spec/quant_draft_verify.md §2): a context
// ring built from the target's captures, and for each anchor the lattice a
// verify policy reads: every proposal position's 16 best tokens over splash's
// narrow vocabulary, their logits, and the selector's edges.
class DraftModel {
public:
  static constexpr uint32_t kRows = 8, kProposals = 7, kCandidates = 16, kLayers = 5;
  static constexpr uint32_t kWindow = 2048, kMaxContextRows = 16, kCaptureWidth = 5 * 2048;
  // Splash's narrow draft vocabulary: tokens below kNarrowLow and from kNarrowHigh.
  static constexpr uint32_t kNarrowLow = 95744, kNarrowHigh = 248000, kNarrow = 96064;

  struct Lattice {
    uint32_t ids[kProposals][kCandidates];
    float logits[kProposals][kCandidates];
    // [position][predecessor][candidate]; position 0's predecessor 0 is the anchor.
    float edges[kProposals][kCandidates][kCandidates];
  };

  // With fourBit, the layers' and fc's matrices are quantized to IQ4_NL as
  // they load: the draft then reads about a quarter of its BF16 bytes a
  // propose, and only its acceptance can change.
  DraftModel(Gpu &gpu, const Safetensors &weights, const GgufModel &target, bool fourBit = false);

  void reset() { length_ = 0; }
  uint32_t contextLength() const { return length_; }
  void advanceContext(uint32_t rows) { length_ += rows; }
  struct Snapshot {
    std::vector<BufView> rings; // ringKAllBf16_/ringVAllBf16_ (fourBit_) or layers_[0..4].ringK/V
    uint32_t length = 0;
  };
  void saveSnapshot(Snapshot &snap) const;
  void restoreSnapshot(const Snapshot &snap);
  bool canRunAhead() const { return fourBit_ && embedding_.type == GgmlType::BF16; }
  // Encodes the context rows of the next `rows` positions from their captures,
  // [rows][kCaptureWidth] F32.
  void addContext(Encoder &enc, BufView captures, uint32_t rows);
  // Encodes the block forward and head after `anchor`, the token at position
  // contextLength(). Writes the block's embeddings now, so no earlier propose
  // may still be running.
  void propose(Encoder &enc, uint32_t anchor);
  // Encodes GPU-side tree acceptance, capture gather, context update, and the
  // next cycle's full draft proposal as a tail command buffer behind target
  // verify. Caller advances contextLength() via advanceContext(path.size())
  // once verify completes.
  void proposeAhead(Encoder &enc, BufView argmax, BufView captures, BufView embeddingView, const uint32_t *tokens,
                    const int32_t *parents, uint32_t treeRows, uint32_t maxAccept = 0);
  // The last propose's lattice, once its command buffer has finished.
  Lattice lattice() const;

private:
  struct Layer {
    Weight attnDyn, q, k, v, o, mlpDyn, gate, up, down;
    BufView inNorm, postNorm, qNorm, kNorm, attnBase, mlpBase; // F32
    BufView ringK, ringV;                                      // [kWindow][256] F32
  };

  Weight bf16(const std::string &name, uint32_t N, uint32_t K);
  BufView f32(const std::string &name, const std::vector<uint64_t> &shape);

  Gpu &gpu_;
  const Safetensors &weights_;
  bool fourBit_;
  const Tensor &embedding_;
  BufView file_;
  std::vector<std::unique_ptr<Tensor>> tensors_;
  std::vector<Layer> layers_;
  Weight fc_, selector_, head_;
  BufView hiddenNorm_, finalNorm_, predecessors_, successors_, invFreq_;
  std::vector<float> mask_;
  // Scratch.
  BufView ctxF_, ctxH_, ctxK_, ctxV_;
  BufView hIn_, h_, h1_, x_, dyn_, c_, q_, k_, v_, a_, o_, gate_, up_, act_, m_;
  BufView normed_, logits_, ids_, vals_, sel_, edges_;
  BufView topkTmpI_, topkTmpV_;
  struct Af4Mat {
    BufView tile; // AF4G64 super-tile: [N/32][K/64][1152 bytes]
    uint32_t K = 0, N = 0;
  };
  struct Af4Layer {
    Af4Mat attnDyn, qkv, o, mlpDyn, gate, up, down;
    BufView ringKBf16, ringVBf16; // slice of ringKAllBf16_/ringVAllBf16_
  };
  std::vector<Af4Layer> af4Layers_;
  Af4Mat af4Fc_, af4Sel_, af4CtxKvAll_;
  BufView kNormAll_, ringKAllBf16_, ringVAllBf16_;
  BufView headM2d_; // AF4G32 super-tile: [kNarrow/32][H/32][640 bytes]
  // BF16 scratch for fourBit_ path (16-row aligned for matmul2d(16, 32, 16)).
  BufView bCap_, bCtxF_, bCtxH_, bCtxKvAll_;
  BufView bHIn_, bH_, bH1_, bX_, bDyn_, bC_, bQkv_, bA_, bO_, bAct_, bM_, bNormed_;
  BufView topkTmpI256_, topkTmpV256_, aheadState_;
  std::vector<uint16_t> maskBf16_;
  uint32_t length_ = 0;
};

} // namespace q4e
