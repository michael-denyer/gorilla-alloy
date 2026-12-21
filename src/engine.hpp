#pragma once

#include "experts_repack.hpp"
#include "moe_pack.hpp"
#include "gguf.hpp"
#include "gpu.hpp"
#include "kernel_args.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace q4e {

// Lossless plane-of-64 weight view for Metal 4 matmul2d dense kernels.
struct DenseM2d {
  BufView buf;        // contiguous [plane0 | plane1 | meta]
  uint64_t p1Off = 0; // byte offset of plane1 within buf
  uint64_t metaOff = 0;
  explicit operator bool() const { return buf.buffer != nullptr; }
};

// A weight matrix in place in the mmapped GGUF: its buffer view and row shape.
struct Weight {
  const Tensor *t = nullptr;
  BufView view;
  BufView tileView;           // optional lossless tile-major repack (dense Q8_0/IQ4_XS/Q5_K)
  DenseM2d m2d;               // optional lossless plane-of-64 repack for matmul2d(16, 32, 16)
  uint32_t K = 0, N = 0;      // inputs per row, rows (per expert for 3-D tensors)
  uint64_t rowBytes = 0, expertBytes = 0;
  explicit operator bool() const { return t != nullptr; }
};

struct HyperWeights {
  BufView norm;   // F32 [8192]
  Weight down;    // [256][8192]
  Weight up;      // [8192][256]
  BufView inject; // F32 [4][8192], empty for the final mix
};

struct LayerWeights {
  bool attention = false;
  HyperWeights mixerHyper, ffnHyper;
  // GDN
  Weight qkvGate, betaAlpha, ssmOut;
  BufView ssmA, ssmDtBias, ssmNorm, ssmConv; // F32
  // attention
  Weight q, k, v, o;
  BufView qNorm, kNorm; // F32
  // QSA indexer (attention layers)
  Weight qsaQProj, qsaKProj; // BF16 [2048, 512], [2048, 128]
  BufView qsaQNorm, qsaKNorm; // F32 [128]
  // MoE
  Weight router;      // F32 [256][2048]
  BufView routerBf16; // BF16 [256][2048] when every router value is bf16-exact
  BufView sharedGate; // F32 [2048]
  Weight gateExps, upExps, downExps;
  ExpertQ4 gateQ4, upQ4, downQ4;
  MoeNativePlanes gateM2d, upM2d, downM2d;
  Weight gateShared, upShared, downShared;
  MoeNativePlanes gateSharedM2d, upSharedM2d, downSharedM2d;
  // PLE (layer 1)
  Weight pleKey, pleValue;
  BufView pleKeyNorm, pleQueryNorm, pleConvNorm, pleTaps; // F32
};

class Encoder;
class RepackCache;

// Per-layer sequence state.
struct LayerState {
  BufView S, conv, tape[2];                 // GDN: state, conv history, step tapes (alternating)
  BufView kCodes, kScales, vCodes, vScales; // attention: INT8 KV cache [maxContext][2][256] / [maxContext][2]
  BufView qsaIndex;                         // QSA: bfloat[maxQsaBlocks][128] pooled keys of complete blocks
  BufView qsaPending;                       // QSA: bfloat[2][3][128] open-block raw keys (ping-ponged by parity_)
  BufView qsaKeyTape[2];                    // QSA: bfloat[kMaxRows][128] raw keys of the current step's rows
};

// Step scratch for up to kMaxRows rows.
struct Scratch {
  BufView tokens, before;
  BufView streams, n, nBf16, w0, w1, low, lowBf16, g, x, xBf16, branch;
  BufView m2dPartials, m2dCounters; // single-pass K-split scratch for dense_m2d
  BufView P, BA, u, q, o, hOut, hOutBf16;     // GDN
  BufView Q, K, V, qOut, gOut, gOutBf16;      // attention
  BufView attnPart;                 // [kMaxRows][16][kAttnMaxSplits][kAttnPart]: attn_decode's splits
  // QSA indexer scratch (attention layers, shared across layers).
  BufView qsaQ, qsaK;               // float[kMaxRows][512], float[kMaxRows][128]
  BufView qsaQBf;                   // bfloat[kMaxRows][4][128]
  BufView qsaBlockKeys;             // bfloat[kMaxRows][128] (path-completed blocks for current step)
  BufView qsaScores;                // float[kMaxRows][maxQsaBlocks]
  BufView qsaMask;                  // uint32_t[kMaxRows][maxQsaMaskWords]
  BufView qsaList;                  // uint32_t[kMaxRows][kQsaMaxSelected]
  BufView qsaCounts;                // uint32_t[kMaxRows]
  // routerLogits [kLayers][kMaxRows][256] and ids [kLayers][kMaxRows][9]: each
  // layer's router logits and routed slots (moe), kept through the step.
  BufView routerLogits, ids, routeWeights, expGate, expUp, expAct, expOut, groups, routeDone;
  BufView expActBf16, expOutBf16;
  BufView pleIdx, pleRows, pleK, pleV, pleCin, pleGated, pleHist;
  BufView logits, argmax;
  BufView captures; // [rows][5][2048]: the mixer mix of layers 20, 24, 28, 32, 36, the draft's features
};

struct EngineOptions {
  // Copy weights into GPU buffers instead of binding the mmapped files, so a
  // test makes only the layers it binds resident.
  // The embedding and the PLE table are never copied (tests feed the streams
  // and the gathered rows).
  bool copyWeights = false;
  bool allLayers = true;
  std::vector<uint32_t> layers; // bound when allLayers is false
  bool globals = true;          // final mix and head, and the tables when not copying
  bool groupExperts = true;     // one read of each routed expert a step (matmul_grouped), else one a slot
  uint32_t maxContext = 32768;  // KV and QSA capacity; validated against GGUF context_length and memory
  bool useCache = true;         // persistent on-disk repack cache (--no-cache / GORILLA_ALLOY_NO_CACHE=1 disables)
  std::string cacheDir;         // override cache directory (--cache-dir PATH / GORILLA_ALLOY_CACHE_DIR)
};

class Engine {
public:
  static constexpr uint32_t kMaxRows = 16;
  static constexpr uint32_t kLayers = 40;
  static constexpr uint32_t kHidden = 2048;
  static constexpr uint32_t kVocab = 248320;
  static constexpr uint32_t kDefaultMaxContext = 32768;
  static constexpr uint32_t kMaxContext = kDefaultMaxContext; // legacy alias; use maxContext() for runtime capacity

  Engine(const std::string &gguf, const std::string &metallib, const EngineOptions &options = {});
  ~Engine();

  // Starts a new sequence.
  void reset();
  // Runs `rows` tokens after the committed sequence and returns the greedy
  // next token after each. Row 0 follows the committed tokens; row r > 0
  // follows parents[r] < r (without parents, row r - 1). Each row's result is
  // that of decoding its path one token at a time. Nothing is committed until
  // accept().
  std::vector<uint32_t> forward(const uint32_t *tokens, uint32_t rows, const int32_t *parents = nullptr);
  // Commits the first `count` rows of the last forward, which must be a chain.
  void accept(uint32_t count);
  // Commits a path of the last forward's rows: row 0, then each row's child.
  void accept(const std::vector<uint32_t> &path);
  const StepTree &step() const { return step_; }
  uint32_t position() const { return position_; }
  uint32_t maxContext() const { return maxContext_; }
  uint32_t maxQsaBlocks() const { return maxQsaBlocks_; }
  uint32_t maxQsaMaskWords() const { return maxQsaMaskWords_; }
  uint32_t parity() const { return parity_; }
  uint32_t fold() const { return fold_; }
  const std::vector<uint32_t> &history() const { return history_; }
  // Updates host tracking after chunked prefill writes tokens startPos..count-1 directly into state/KV/QSA.
  void setPrefillPosition(const uint32_t *tokens, uint32_t count, bool flipParity = false);
  // Commits any pending folded rows from the previous step into S/conv/qsaPending/pleHist/KV so fold() == 0.
  void flushPending();

  struct Snapshot {
    std::vector<uint32_t> tokens;
    uint32_t parity = 0;
    std::vector<BufView> S;          // 30 GDN layers
    std::vector<BufView> conv;       // 30 GDN layers (both halves)
    std::vector<BufView> qsaPending; // 10 attention layers (both halves)
    BufView pleHist;                 // 9 * 8192 * 4 bytes
    bool valid() const { return !tokens.empty(); }
    void clear() { tokens.clear(); }
  };
  void saveSnapshot(Snapshot &snap);
  void restoreSnapshot(const Snapshot &snap);
  double lastGpuSeconds() const { return gpuSeconds_; }
  double lastEncodeSeconds() const { return encodeSeconds_; } // CPU, before the step's commit
  bool repackCacheHit() const { return repackCacheHit_; }
  const std::string &repackCachePath() const { return repackCachePath_; }
  uint64_t repackCacheBytes() const { return repackCacheBytes_; }

  // Blocks of a step, for tests. Inputs and outputs are in the scratch.
  // begin() writes a step's inputs; accept() ends it.
  void begin(const uint32_t *tokens, uint32_t rows, const int32_t *parents = nullptr);
  void embed(Encoder &enc, uint32_t rows);
  void layer(Encoder &enc, uint32_t L, uint32_t rows);
  void blocks(Encoder &enc, uint32_t L, uint32_t rows); // the layer after its PLE
  void mix(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew);
  void gdn(Encoder &enc, uint32_t L, uint32_t rows);
  void attention(Encoder &enc, uint32_t L, uint32_t rows);
  void moe(Encoder &enc, uint32_t L, uint32_t rows);
  void pleHash(Encoder &enc, uint32_t rows);
  void pleFromIdx(Encoder &enc, uint32_t rows); // gather through the head
  void head(Encoder &enc, uint32_t rows);

  GgufModel &model() { return *model_; }
  Gpu &gpu() { return *gpu_; }

  Weight weight(const std::string &name);
  BufView f32(const std::string &name);  // F32 tensor in place, or a widened copy of a BF16 one
  BufView view(const Tensor &t);

  std::vector<LayerWeights> layers;
  std::vector<LayerState> state;
  HyperWeights finalHyper;
  Weight embedding, output, pleTable;
  PleArgs ple{};
  Scratch s;
  BufView invFreq; // RoPE inverse frequencies [32]

private:
  HyperWeights hyper(const std::string &stem, bool inject);
  void bindLayer(uint32_t L);
  std::unique_ptr<GgufModel> model_;
  std::unique_ptr<RepackCache> repackCache_;
  std::unique_ptr<Gpu> gpu_;
  EngineOptions options_;
  std::vector<BufView> files_;
  std::vector<uint32_t> history_, pending_, folded_;
  uint32_t maxContext_ = kDefaultMaxContext, maxQsaBlocks_ = 0, maxQsaMaskWords_ = 0;
  uint32_t position_ = 0, fold_ = 0, parity_ = 0;
  StepTree step_{};
  bool moved_ = false; // the previous step committed rows off its first ones
  bool open_ = false;
  bool dirty_ = false;
  double gpuSeconds_ = 0, encodeSeconds_ = 0;
  bool repackCacheHit_ = false;
  std::string repackCachePath_;
  uint64_t repackCacheBytes_ = 0;
};

// The view `floats` floats past v.
inline BufView at(BufView v, uint64_t floats) {
  return {v.buffer, v.offset + floats * 4, v.host ? v.host + floats * 4 : nullptr};
}

} // namespace q4e
