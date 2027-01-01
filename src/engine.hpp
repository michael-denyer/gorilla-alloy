#pragma once

#include "moe_pack.hpp"
#include "gguf.hpp"
#include "gpu.hpp"
#include "kernel_args.h"

#include <array>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace q4e {

// Lossless plane-of-64 weight view [plane0 | plane1 | meta] for Metal 4 matmul2d kernels.
struct DenseM2d {
  BufView buf;
  uint64_t p1Off = 0; // 0 when the format has no second plane
  uint64_t metaOff = 0; // 0 when the format has no metadata plane
  explicit operator bool() const { return buf.buffer != nullptr; }
  BufView p0() const { return buf.slice(0, p1Off ? p1Off : (metaOff ? metaOff : buf.bytes)); }
  BufView p1() const { return p1Off ? buf.slice(p1Off, (metaOff ? metaOff : buf.bytes) - p1Off) : p0(); }
  BufView meta() const { return metaOff ? buf.slice(metaOff, buf.bytes - metaOff) : p0(); }
};

// A weight matrix in the mmapped GGUF, its row shape and its repacked copy, which the GPU reads.
struct Weight {
  const Tensor *t = nullptr;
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
  BufView qsaQProj, qsaKProj; // BF16 [2048, 512], [2048, 128]
  BufView qsaQNorm, qsaKNorm; // F32 [128]
  // MoE
  Weight router;      // F32 [256][2048]
  BufView routerBf16; // BF16 [256][2048]: the router, whose values must all be bf16-exact
  BufView sharedGate; // F32 [2048]
  Weight gateExps, upExps, downExps;
  Weight gateShared, upShared, downShared;
  // PLE (layer 1)
  Weight pleKey, pleValue;
  BufView pleKeyNorm, pleQueryNorm, pleConvNorm, pleTaps; // F32
};

class Encoder;
class RepackCache;

// Per-layer sequence state.
struct LayerState {
  BufView S, conv, tape[2];                 // GDN: state, conv history, step tapes (alternating)
  BufView kCodes, kScales, vCodes, vScales; // attention: INT8 KV cache [kvCap/4][2][1024] (kv_layout.h) / [maxContext][2]
  BufView qsaIndex;                         // QSA: bfloat[maxQsaBlocks][128] pooled keys of complete blocks
  BufView qsaPending;                       // QSA: bfloat[2][3][128] open-block raw keys (ping-ponged by parity_)
  BufView qsaKeyTape[2];                    // QSA: bfloat[kMaxRows][128] raw keys of the current step's rows
};

// Step scratch for up to kMaxRows rows.
struct Scratch {
  BufView tokens;
  BufView streams, n, w0, w1, hcWPart, hcDone, lowBf16, xBf16, branch;
  BufView m2dPartials, m2dCounters; // single-pass K-split scratch for dense_m2d
  BufView P, BA, hOutBf16;          // GDN
  BufView Q, K, V, qOut, gOutBf16;  // attention
  BufView attnPart;                 // [kMaxRows][16][kAttnMaxSplits][kAttnPart]: attn_decode_gqa8's splits
  // QSA indexer scratch (attention layers, shared across layers).
  BufView qsaQBf;                   // bfloat[kMaxRows][4][128]
  BufView qsaBlockKeys;             // bfloat[kMaxRows][128] (path-completed blocks for current step)
  BufView qsaScores;                // float[kMaxRows][maxQsaBlocks]
  BufView qsaMask;                  // uint32_t[kMaxRows][maxQsaMaskWords]
  BufView qsaList;                  // uint32_t[kMaxRows][kQsaMaxSelected]
  BufView qsaCounts;                // uint32_t[kMaxRows]
  // routerLogits [kLayers][kMaxRows][256] and ids [kLayers][kMaxRows][9]: each
  // layer's router logits and routed slots (moe), kept through the step.
  BufView routerLogits, ids, routeWeights, groups, routeDone;
  BufView expActBf16, expOutBf16;
  BufView pleEntries; // the PLE table entries of each row, as in the GGUF
  BufView pleRows, pleK, pleV, pleCin, pleGated, pleHist;
  BufView logits, argmax;
  // Logits::None (kernels/dense_m2d.metal): |x| of each row, HeadBound[rows][tiles], the tiles to rescore, and their
  // HeadScore[tile][kMaxRows]. The last two start with one tile a row, the seeds.
  BufView headNorms, headBounds, headTiles, headGroups, headScores;
  BufView captures; // [rows][5][2048]: the mixer mix of the configured capture layers (default 20, 24, 28, 32, 36)
};

struct EngineOptions {
  bool allLayers = true;
  std::vector<uint32_t> layers; // bound when allLayers is false
  bool globals = true;          // embedding, PLE table, final mix and head
  uint32_t maxContext = 0;      // KV and QSA capacity; 0: kDefaultMaxContext
  bool useCache = true;         // persistent on-disk repack cache (--no-cache / GORILLA_ALLOY_NO_CACHE=1 disables)
  std::string cacheDir;         // override cache directory (--cache-dir PATH / GORILLA_ALLOY_CACHE_DIR)
};

// What a step computes besides s.argmax: the logits of all tokens, in s.logits, or none, which takes 0.5 ms less.
enum class Logits { All, None };

class Engine {
public:
  static constexpr uint32_t kMaxRows = 16;
  static constexpr uint32_t kLayers = 40;
  static constexpr uint32_t kHidden = 2048;
  static constexpr uint32_t kVocab = 248320;
  static constexpr uint32_t kDefaultMaxContext = 32768;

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
  // Encodes the same step for the caller to commit. The next tokens are then in s.argmax.
  void encode(Encoder &enc, const uint32_t *tokens, uint32_t rows, const int32_t *parents = nullptr,
              Logits logits = Logits::All);
  // Commits the first `count` rows of the last forward, which must be a chain.
  void accept(uint32_t count);
  // Commits a path of the last forward's rows: row 0, then each row's child.
  void accept(const std::vector<uint32_t> &path);
  const StepTree &step() const { return step_; }
  uint32_t position() const { return uint32_t(history_.size()); }
  uint32_t maxContext() const { return maxContext_; }
  uint32_t maxQsaBlocks() const { return maxQsaBlocks_; }
  uint32_t parity() const { return parity_; }
  uint32_t fold() const { return uint32_t(folded_.size()); }
  const std::vector<uint32_t> &history() const { return history_; }
  // Updates host tracking after chunked prefill writes tokens startPos..count-1 directly into state/KV/QSA.
  void setPrefillPosition(const uint32_t *tokens, uint32_t count, bool flipParity = false);
  // Commits any pending folded rows from the previous step into S/conv/qsaPending/pleHist/KV so fold() == 0.
  void flushPending();

  struct Snapshot {
    std::vector<uint32_t> tokens;
    uint32_t parity = 0;
    std::vector<BufView> state; // copies of recurrentState()
    bool valid() const { return !tokens.empty(); }
    void clear() { tokens.clear(); }
  };
  void setCaptureLayers(const std::array<uint32_t, 5> &layers) {
    for (uint32_t L : layers)
      if (L >= kLayers) throw std::runtime_error("capture layer out of range");
    captureLayers_ = layers;
  }
  const std::array<uint32_t, 5> &captureLayers() const { return captureLayers_; }
  void saveSnapshot(Snapshot &snap);
  void restoreSnapshot(const Snapshot &snap);
  double lastGpuSeconds() const { return gpuSeconds_; }
  double lastEncodeSeconds() const { return encodeSeconds_; } // CPU, before the step's commit
  bool repackCacheHit() const { return repackCacheHit_; }
  const std::string &repackCachePath() const { return repackCachePath_; }

  // Blocks of a step, for tests. Inputs and outputs are in the scratch.
  // begin() writes a step's inputs; accept() ends it.
  void begin(const uint32_t *tokens, uint32_t rows, const int32_t *parents = nullptr);
  void embed(Encoder &enc, uint32_t rows);
  void layer(Encoder &enc, uint32_t L, uint32_t rows, bool fusePrevMoe = false, bool skipMoeCombine = false);
  void blocks(Encoder &enc, uint32_t L, uint32_t rows, bool fusePrevMoe = false, bool skipMoeCombine = false); // the layer after its PLE
  void mix(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew,
           bool fuseMoeCombine = false);
  void gdn(Encoder &enc, uint32_t L, uint32_t rows);
  void attention(Encoder &enc, uint32_t L, uint32_t rows);
  void moe(Encoder &enc, uint32_t L, uint32_t rows, bool skipCombine = false);
  void ple(Encoder &enc, uint32_t rows);
  // Copies a token's kPleBlocks blocks of the PLE table to `out`. back1 and back2 are the tokens before it, or kPleNone
  // before the start of the text. The CPU does this because the GPU would hold the whole 11.5 GB table in memory.
  void pleLookUp(uint32_t token, uint32_t back1, uint32_t back2, uint8_t *out) const;
  static constexpr uint32_t kPleNone = 0xFFFFFFFFu;
  void head(Encoder &enc, uint32_t rows, bool fuseMoeCombine = false, Logits logits = Logits::All);
  void score(Encoder &enc, uint32_t rows, Logits logits); // the head after its mix, of the states in s.xBf16

  GgufModel &model() { return *model_; }
  Gpu &gpu() { return *gpu_; }

  Weight weight(const std::string &name);
  BufView f32(const std::string &name);  // F32 tensor in place, or a widened copy of a BF16 one
  // GPU memory with a tensor's bytes: a copy if it is small, else its pages of the mapped file. Metal keeps whole buffers
  // resident, so a buffer over the file would hold all of it in memory, beside the repacked weights.
  BufView view(const Tensor &t);

  std::vector<LayerWeights> layers;
  std::vector<LayerState> state;
  HyperWeights finalHyper;
  BufView embedding;
  Weight output;
  BufView outputErrors; // float[kVocab]: q6UpperErrorNorms
  Scratch s;
  BufView invFreq; // RoPE inverse frequencies [32]

private:
  // The PLE hash and its table, IQ4_NL rows of 128 values in the mapped file.
  struct {
    const uint8_t *table = nullptr;
    uint64_t mult[3];
    uint32_t offset[16], vocab[16], eos;
  } ple_{};
  HyperWeights hyper(const std::string &stem, bool inject);
  void bindLayer(uint32_t L);
  std::unique_ptr<GgufModel> model_;
  std::unique_ptr<RepackCache> repackCache_;
  std::unique_ptr<Gpu> gpu_;
  // Brings the PLE table into the file cache, as each entry read from disk takes 0.1 ms. Declared after model_, so that it
  // ends before the file is unmapped.
  std::jthread readAhead_;
  EngineOptions options_;
  // The buffers, beside the keys and values, that hold what the committed tokens left behind.
  std::vector<BufView> recurrentState() const;
  // Makes `tokens` the committed sequence, with nothing left to fold.
  void setHistory(std::vector<uint32_t> tokens, uint32_t parity);
  // A step after the committed tokens, which folds in the rows that the last one committed.
  StepTree nextStep(uint32_t rows) const;
  std::vector<uint32_t> history_; // the committed tokens
  std::vector<uint32_t> pending_; // the open step's tokens
  std::vector<uint32_t> folded_;  // the last step's rows that were committed, which the next step folds into the state
  uint32_t maxContext_ = kDefaultMaxContext, maxQsaBlocks_ = 0, maxQsaMaskWords_ = 0;
  uint32_t parity_ = 0;
  std::array<uint32_t, 5> captureLayers_ = {20, 24, 28, 32, 36};
  StepTree step_{};
  bool open_ = false;
  double gpuSeconds_ = 0, encodeSeconds_ = 0;
  bool repackCacheHit_ = false;
  std::string repackCachePath_;
};

// The view `floats` floats past v.
inline BufView at(BufView v, uint64_t floats) { return v.slice(floats * 4); }

} // namespace q4e
