#pragma once

#include "draft_config.hpp"
#include "encoder.hpp"
#include "engine.hpp"
#include "safetensors.hpp"
#include "verify_tree.hpp"

#include <array>
#include <vector>

namespace q4e {

// The DFlash2 draft on the GPU (docs/spec/quant_draft_verify.md §2; docs/GLOSSARY.md has the words). It keeps a
// context built from the target's captures, and proposes a lattice after an anchor: every proposal position's 16
// best tokens over splash's narrow vocabulary, their logits, and the selector's edges. The reply never depends on
// it: a poor proposal costs only time.
class DraftModel {
public:
  static constexpr uint32_t kProposals = Lattice::kProposals, kCandidates = Lattice::kCandidates;
  static constexpr uint32_t kCaptureWidth = 5 * 2048;

  using Lattice = q4e::Lattice;

  // One verify step of the target: the tree it ran, and for each of its rows the target's next token and its
  // captures, [rows][kCaptureWidth] F32.
  struct VerifyStep {
    BufView argmax, captures;
    const uint32_t *tokens;
    const int32_t *parents;
    uint32_t rows;
  };

  // Packs the matrices to 4 bits as they load: a propose then reads about a quarter of their BF16 bytes, and only
  // the acceptance can change. `embedding` is the GPU's view of the target's token embedding.
  DraftModel(Gpu &gpu, const Safetensors &weights, const GgufModel &target, BufView embedding);
  ~DraftModel();

  // The positions that the context covers.
  uint32_t contextLength() const { return length_; }
  const DraftConfig &config() const { return cfg_; }
  const std::array<uint32_t, 5> &captureLayers() const { return cfg_.captureLayers; }
  // Empties the context, and drops the outcome of work that is still running.
  void reset();
  struct Snapshot {
    std::vector<BufView> rings; // copies of ringKAll_ and ringVAll_
    uint32_t length = 0;
  };
  void saveSnapshot(Snapshot &snap) const;
  void restoreSnapshot(const Snapshot &snap);

  // Adds a prompt's next `rows` positions to the context, from their captures, in the caller's pass. Skips those
  // that the `following` positions after them would push out of the window.
  void addContext(Encoder &enc, BufView captures, uint32_t rows, uint32_t following = 0);
  // Adds the rows of a verify step that the reply takes.
  void accept(const VerifyStep &step, const std::vector<uint32_t> &path);
  // The lattice after `anchor`, the token that follows the context.
  Lattice propose(uint32_t anchor);
  // A head start on the next accept and propose, given while the target still runs `step`: the GPU itself finds
  // the path of the target's own tokens, at most `most` rows, and goes on from it. The lattice is the same as
  // without a head start.
  void proposeAhead(const VerifyStep &step, uint32_t most);
  // Waits for the work that is still running. Throws, as propose does, if it failed or if a head start went on
  // from another path or anchor than the reply's; the context is then wrong until a reset.
  void finish();

private:
  static constexpr uint32_t kRows = 8, kLayers = 5, kWindow = 2048, kMaxContextRows = 16;
  // Splash's narrow draft vocabulary: tokens below kNarrowLow and from kNarrowHigh.
  static constexpr uint32_t kNarrowLow = 95744, kNarrowHigh = 248000, kNarrow = 96064;

  struct Af4Mat {
    BufView tile; // AF4G64 super-tile: [N/32][K/64][1152 bytes]
    uint32_t K = 0, N = 0;
  };
  struct Layer {
    Af4Mat attnDyn, qkv, o, mlpDyn, gate, up, down;
    BufView inNorm, postNorm, qNorm, kNorm, attnBase, mlpBase; // F32
    BufView ringK, ringV;                                      // slices of ringKAll_ and ringVAll_
  };

  BufView f32(const std::string &name, const std::vector<uint64_t> &shape);
  // Dispatches a kernel that ends with a DraftStart: `known`, or start_ as draft_accept writes it.
  void dispatchFrom(Encoder &enc, const DraftStart *known, const char *kernel, std::initializer_list<BufView> buffers,
                    MTLSize grid, MTLSize group) const;
  void encodeContext(Encoder &enc, const DraftStart *known, BufView captures, uint32_t rows) const;
  void encodeProposal(Encoder &enc, const DraftStart *known) const;
  void submit(Encoder &enc);

  Gpu &gpu_;
  const Safetensors &weights_;
  DraftConfig cfg_;
  uint32_t qDim_ = 2048, kvDim_ = 256, qkvDim_ = 2560;
  BufView embedding_;
  std::vector<Layer> layers_;
  Af4Mat af4Fc_, af4Sel_, af4CtxKvAll_; // af4CtxKvAll_: every layer's K and V projection, stacked
  BufView headM2d_;                     // AF4G32 super-tile: [kNarrow/32][H/32][640 bytes]
  BufView hiddenNorm_, finalNorm_, kNormAll_, predecessors_, successors_, invFreq_;
  BufView ringKAll_, ringVAll_; // the context: [kLayers][kWindow][256] BF16
  // BF16 scratch (16-row aligned for matmul2d(16, 32, 16)).
  BufView bCap_, bCtxF_, bCtxH_, bCtxKvAll_;
  BufView bHIn_, bH_, bH1_, bX_, bDyn_, bC_, bQkv_, bA_, bO_, bAct_, bM_, bNormed_;
  BufView topkTmpI256_, topkTmpV256_;
  BufView attnPart_;
  BufView logits_, ids_, vals_, sel_, edges_;
  BufView start_; // a DraftStart, where the GPU finds it
  uint32_t length_ = 0;
  Encoder::AsyncTicket running_; // the passes that nothing has waited for yet
  bool ahead_ = false;           // the last of them is a head start
  DraftStart expected_{};        // what the GPU has to find in it, as accept and propose were told
};

} // namespace q4e
