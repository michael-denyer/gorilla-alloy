// Slow scalar forward of the target on the CPU, written from docs/spec rather
// than from the kernels, so the GPU path has an independent check. One row at a
// time; dot products accumulate in double.
#pragma once

#include "gguf.hpp"

#include <array>
#include <string>
#include <vector>

namespace q4e::ref {

using Vec = std::vector<float>;

float bf(float x); // round to bfloat16, nearest even

// y[n] = sum_k W[first + n][k] x[k], n < count. Rows split over a few threads.
void matvec(const Tensor &t, uint64_t first, uint64_t count, const float *x, float *y);
// The same for nx vectors: Y[j][n] for X[j], j < nx, each weight row decoded once.
void matmat(const Tensor &t, uint64_t first, uint64_t count, const float *X, uint32_t nx, float *Y);

class Model {
public:
  static constexpr uint32_t kNone = 0xFFFFFFFFu;
  explicit Model(const GgufModel &m);

  void reset();
  // Runs one token after the committed ones, commits it, returns the logits.
  Vec step(uint32_t token);

  // Blocks, one row each. Streams are [4][2048] F32.
  void embed(uint32_t token, float *streams) const;
  // Hyper-connection mix. With branch, streams += branch * wPrev first. wNew
  // (when given) receives the injection weights.
  Vec mix(const std::string &stem, float *streams, const float *branch, const float *wPrev, float *wNew) const;
  std::array<uint32_t, 16> pleIndex(uint32_t token, uint32_t back1, uint32_t back2) const;
  // Adds the n-gram embedding into the streams and pushes the conv input into the history.
  void ple(float *streams, uint32_t token, uint32_t back1, uint32_t back2);
  Vec gdn(uint32_t L, const float *x);                      // advances that layer's state
  Vec attention(uint32_t L, uint32_t pos, const float *x);  // stores the row's K/V at pos
  Vec moe(uint32_t L, const float *x) const;
  Vec logits(float *streams, const float *branch, const float *wPrev) const;

  struct GdnState {
    Vec S, conv; // [32][128][128], [3][8192]
  };
  struct KvState {
    std::vector<int8_t> k, v; // [pos][2][256]
    Vec ks, vs;               // [pos][2]
    std::vector<float> qsaIndex;   // [completeBlocks][128] pooled bf16-rounded keys
    std::vector<float> qsaPending; // [3][128] raw bf16-rounded keys of open block
  };
  std::vector<GdnState> gdnState;
  std::vector<KvState> kv;
  Vec pleHist; // [9][8192], [8] the latest
  std::vector<uint32_t> tokens;
  // The last step's draft features: the mixer-mix inputs of layers 20, 24, 28, 32, 36.
  Vec captures; // [5][2048]
  mutable std::vector<uint8_t> routes = std::vector<uint8_t>(40 * 8); // last step's experts, [layer][8]
  // When set, layer L routes to pinnedRoutes[L * 8 .. L * 8 + 8) in that rank
  // order instead of its own top 8 (comparing with another implementation's routes).
  const uint8_t *pinnedRoutes = nullptr;

private:
  const Tensor &t(const std::string &name) const { return m_.tensor(name); }
  Vec all(const std::string &name) const; // whole tensor as F32
  Vec mv(const std::string &name, const float *x, uint64_t first = 0, uint64_t count = 0) const;
  const GgufModel &m_;
  std::array<uint64_t, 3> mult_;
  std::array<uint64_t, 16> offset_, vocab_;
  uint32_t eos_;
};

} // namespace q4e::ref
