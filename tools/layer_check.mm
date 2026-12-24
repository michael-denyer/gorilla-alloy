// Checks one layer (or the head) of the GPU forward against the CPU reference,
// over the steps of testSteps(); with bits:LAYER, each row of the tree step
// against decoding its path as a chain on the GPU. Weights are copied into
// GPU buffers, so only that layer becomes resident.
//
// usage: layer_check GGUF METALLIB LAYER|head|bits:LAYER
#include "../src/dequant.hpp"
#include "../src/encoder.hpp"
#include "../src/reference.hpp"
#include "../src/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace q4e;

namespace {

constexpr uint32_t H = 2048, W = 8192;
bool failed = false;

// The largest relative L2 error ||gpu - ref|| / ||ref|| a row of this kind of
// output may have: 16 to 22% above the worst a correct kernel reached over the
// default steps, from the inputs of four prompts and of faults injected upstream.
double l2Limit(const char *what) {
  if (!std::strcmp(what, "attn:out")) return 0.019;
  if (!std::strcmp(what, "gdn:out")) return 0.0095;
  if (!std::strcmp(what, "moe:out")) return 0.0085;
  if (!std::strcmp(what, "logits")) return 0.0012;
  return 0.004;
}

// A row fails when its relative L2 error is over l2Limit(what), or when any
// element differs by more than 2% of the row's largest value.
void compare(const char *what, uint32_t row, const float *gpu, const float *ref, uint32_t n) {
  double maxRef = 0, maxDiff = 0, diff2 = 0, ref2 = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const double d = std::fabs(double(gpu[i]) - ref[i]);
    maxRef = std::fmax(maxRef, std::fabs(ref[i]));
    maxDiff = std::fmax(maxDiff, d);
    diff2 += d * d, ref2 += double(ref[i]) * ref[i];
  }
  const double l2 = std::sqrt(diff2 / std::fmax(ref2, 1e-60));
  const bool bad = !(l2 <= l2Limit(what)) || !(maxDiff <= 0.02 * maxRef + 1e-30);
  failed = failed || bad;
  std::printf("  row %u %-12s max|ref| %-10.4g max|diff| %-10.4g max %.3f%% l2 %.3f%%%s\n", row, what, maxRef, maxDiff,
              100 * maxDiff / std::fmax(maxRef, 1e-30), 100 * l2, bad ? "  MISMATCH" : "");
}

float *f(BufView v) { return reinterpret_cast<float *>(v.host); }

// Deterministic, unequal streams for a row: the token's embedding, scaled per stream.
void makeInputs(const GgufModel &m, uint32_t token, uint32_t row, float *streams, float *branch, float *w) {
  std::vector<float> e(H);
  dequantizeRow(m.tensor("token_embd.weight"), token, e.data());
  for (uint32_t s = 0; s < 4; ++s)
    for (uint32_t d = 0; d < H; ++d) streams[s * H + d] = e[d] * (1.f + 0.5f * s) + 0.01f * std::sin(float(d + 7 * s + row));
  for (uint32_t d = 0; d < H; ++d) branch[d] = ref::bf(0.5f * e[(d * 7 + row) % H] + 0.003f * std::cos(float(d)));
  const float wp[4] = {0.9f, 1.1f, 1.0f, 0.8f};
  for (uint32_t s = 0; s < 4; ++s) w[s] = wp[s] + 0.01f * row;
}

// The scratch after each block of a step: [0] the inputs, then the PLE, mixer
// mix, mixer, FFN mix and MoE outputs.
struct Snap {
  std::vector<float> streams, x, branch, w0, w1;
};

struct Step {
  std::vector<uint32_t> tokens;
  std::vector<int32_t> parents; // row 0's is -1
  std::vector<uint32_t> keep;   // the committed path
};

// Runs one step of layer L, one block per command buffer, from inputs that
// depend only on each row's token and position. `seq` holds the committed
// tokens; for layer 1 the PLE rows come from a small table of the rows the
// reference's hash picks, so the full table never becomes resident.
std::vector<Snap> runStep(Engine &e, ref::Model &r, uint32_t L, const Step &st, const std::vector<uint32_t> &seq,
                          BufView mini) {
  const GgufModel &m = e.model();
  const uint32_t rows = uint32_t(st.tokens.size()), pos = e.position();
  e.begin(st.tokens.data(), rows, st.parents.data());
  const StepTree &tree = e.step();
  std::vector<float> in(rows * W), br(rows * H), w(rows * 4);
  for (uint32_t i = 0; i < rows; ++i)
    makeInputs(m, st.tokens[i], pos + tree.depth[i], &in[i * W], &br[i * H], &w[i * 4]);
  std::memcpy(f(e.s.streams), in.data(), in.size() * 4);
  std::memcpy(f(e.s.branch), br.data(), br.size() * 4);
  std::memcpy(f(e.s.w1), w.data(), w.size() * 4);
  if (L == 1) {
    Encoder hash(e);
    e.pleHash(hash, rows);
    hash.finish();
    const Tensor &table = m.tensor("per_layer_token_embd.weight");
    auto *idx = reinterpret_cast<uint32_t *>(e.s.pleIdx.host);
    for (uint32_t i = 0; i < rows; ++i) {
      const auto at = [&](uint32_t k) -> uint32_t { // the token k back from row i
        const int64_t q = int64_t(pos + tree.depth[i]) - k;
        if (q < 0) return ref::Model::kNone;
        return q < int64_t(seq.size()) ? seq[q] : st.tokens[tree.path[i][q - pos]];
      };
      const auto want = r.pleIndex(st.tokens[i], at(1), at(2));
      for (uint32_t h = 0; h < 16; ++h) {
        if (idx[i * 16 + h] != want[h]) {
          std::printf("  row %u ple index %u: gpu %u ref %u  MISMATCH\n", i, h, idx[i * 16 + h], want[h]);
          failed = true;
        }
        std::memcpy(mini.host + (i * 16 + h) * 72, table.data + uint64_t(want[h]) * 72, 72);
        idx[i * 16 + h] = i * 16 + h;
      }
    }
    e.pleTable.view = mini;
  }
  const auto take = [&] {
    const auto v = [&](BufView b, uint32_t n) { return std::vector<float>(f(b), f(b) + n); };
    const auto vBf = [&](BufView b, uint32_t n) {
      std::vector<float> out(n);
      const auto *p = reinterpret_cast<const uint16_t *>(b.host);
      for (uint32_t i = 0; i < n; ++i) {
        const uint32_t bits = uint32_t(p[i]) << 16;
        std::memcpy(&out[i], &bits, 4);
      }
      return out;
    };
    return Snap{v(e.s.streams, rows * W), vBf(e.s.xBf16, rows * H), v(e.s.branch, rows * H), v(e.s.w0, rows * 4),
                v(e.s.w1, rows * 4)};
  };
  double gpuMs = 0;
  const auto run = [&](auto &&fn) {
    Encoder enc(e);
    fn(enc);
    gpuMs += enc.finish() * 1e3;
    return take();
  };
  const LayerWeights &lw = e.layers[L];
  std::vector<Snap> snaps{take()};
  snaps.push_back(run([&](Encoder &enc) {
    if (L == 1) e.pleFromIdx(enc, rows);
  }));
  snaps.push_back(run([&](Encoder &enc) { e.mix(enc, lw.mixerHyper, rows, L >= 2, e.s.w1, e.s.w0); }));
  snaps.push_back(run([&](Encoder &enc) {
    if (lw.attention)
      e.attention(enc, L, rows);
    else
      e.gdn(enc, L, rows);
  }));
  snaps.push_back(run([&](Encoder &enc) { e.mix(enc, lw.ffnHyper, rows, true, e.s.w0, e.s.w1); }));
  snaps.push_back(run([&](Encoder &enc) { e.moe(enc, L, rows); }));
  std::printf("  gpu %.3f ms over 5 command buffers\n", gpuMs);
  return snaps;
}

EngineOptions layerOptions(uint32_t L) {
  EngineOptions opt;
  opt.copyWeights = true;
  opt.allLayers = false;
  opt.layers = {L};
  opt.globals = false;
  return opt;
}

// Three steps: a chain keeping 2 of 3 rows, a tree of 5 rows keeping the
// path 0, 2, 3 (off its first rows, so the folds and the KV move are
// exercised), then a chain of 3. LAYER_CHECK_LONG=N commits about N tokens
// first, in chains of 16, so attention spans several of attn_decode_gqa8's splits or, from kQsaThreshold on, is sparse.
std::vector<Step> testSteps(const Tokenizer &tok) {
  std::vector<Step> steps;
  if (const char *v = getenv("LAYER_CHECK_LONG")) {
    std::string text = "<|im_start|>user\n";
    while (tok.encode(text).size() < size_t(std::atoi(v)))
      text += "Decode speed on unified memory is bounded by the bytes of weights each token reads. ";
    const auto ids = tok.encode(text);
    for (size_t at = 0; at + 16 <= ids.size(); at += 16) {
      Step s;
      for (uint32_t k = 0; k < 16; ++k) {
        s.tokens.push_back(ids[at + k]);
        s.parents.push_back(int32_t(k) - 1);
        s.keep.push_back(k);
      }
      steps.push_back(s);
    }
  }
  const auto ids = tok.encode("<|im_start|>user\nWrite a haiku about memory bandwidth.<|im_end|>");
  steps.push_back({{ids[0], ids[1], ids[2]}, {-1, 0, 1}, {0, 1}});
  steps.push_back({{ids[3], ids[4], ids[5], ids[6], ids[7]}, {-1, 0, 0, 2, 1}, {0, 2, 3}});
  steps.push_back({{ids[8], ids[9], ids[10]}, {-1, 0, 1}, {0, 1, 2}});
  return steps;
}

int checkLayer(const std::string &gguf, const std::string &lib, uint32_t L) {
  Engine e(gguf, lib, layerOptions(L));
  const GgufModel &m = e.model();
  Tokenizer tok(m);
  ref::Model r(m);
  e.reset();
  std::vector<uint32_t> seq; // committed tokens
  BufView mini = e.gpu().alloc(Engine::kMaxRows * 16 * 72, "ple-mini");
  const std::string b = "blk." + std::to_string(L) + ".";
  struct RefState {
    std::vector<ref::Model::GdnState> gdn;
    std::vector<ref::Model::KvState> kv;
    ref::Vec pleHist;
  };
  for (const Step &st : testSteps(tok)) {
    const uint32_t rows = uint32_t(st.tokens.size()), pos = e.position();
    std::printf("layer %u: step at position %u, %u rows, keep %zu\n", L, pos, rows, st.keep.size());
    const std::vector<Snap> g = runStep(e, r, L, st, seq, mini);
    const StepTree &tree = e.step();
    // Reference, row by row, each from its parent's state.
    const RefState committed{r.gdnState, r.kv, r.pleHist};
    std::vector<RefState> after(rows);
    for (uint32_t i = 0; i < rows; ++i) {
      const RefState &from = i == 0 ? committed : after[st.parents[i]];
      r.gdnState = from.gdn, r.kv = from.kv, r.pleHist = from.pleHist;
      const uint32_t p = pos + tree.depth[i];
      const auto at = [&](uint32_t k) -> uint32_t {
        const int64_t q = int64_t(p) - k;
        if (q < 0) return ref::Model::kNone;
        return q < int64_t(seq.size()) ? seq[q] : st.tokens[tree.path[i][q - pos]];
      };
      const auto row = [&](const std::vector<float> &v, uint32_t n) {
        return std::vector<float>(&v[i * n], &v[i * n] + n);
      };
      if (L == 1) {
        auto st0 = row(g[0].streams, W);
        r.ple(st0.data(), st.tokens[i], at(1), at(2));
        compare("ple:streams", i, &g[1].streams[i * W], st0.data(), W);
      }
      auto st1 = row(g[1].streams, W);
      float wMix[4], wFfn[4];
      const auto x = r.mix(b + "hc_attn", st1.data(), L >= 2 ? &g[1].branch[i * H] : nullptr, &g[1].w1[i * 4], wMix);
      compare("mix:streams", i, &g[2].streams[i * W], st1.data(), W);
      compare("mix:x", i, &g[2].x[i * H], x.data(), H);
      compare("mix:w", i, &g[2].w0[i * 4], wMix, 4);
      const auto mb = e.layers[L].attention ? r.attention(L, p, &g[2].x[i * H]) : r.gdn(L, &g[2].x[i * H]);
      compare(e.layers[L].attention ? "attn:out" : "gdn:out", i, &g[3].branch[i * H], mb.data(), H);
      auto st3 = row(g[3].streams, W);
      const auto y = r.mix(b + "hc_ffn", st3.data(), &g[3].branch[i * H], &g[3].w0[i * 4], wFfn);
      compare("ffn:streams", i, &g[4].streams[i * W], st3.data(), W);
      compare("ffn:x", i, &g[4].x[i * H], y.data(), H);
      compare("ffn:w", i, &g[4].w1[i * 4], wFfn, 4);
      const auto fb = r.moe(L, &g[4].x[i * H]);
      compare("moe:out", i, &g[5].branch[i * H], fb.data(), H);
      after[i] = RefState{r.gdnState, r.kv, r.pleHist};
    }
    const RefState &kept = st.keep.empty() ? committed : after[st.keep.back()];
    r.gdnState = kept.gdn, r.kv = kept.kv, r.pleHist = kept.pleHist;
    e.accept(st.keep);
    for (uint32_t k : st.keep) seq.push_back(st.tokens[k]);
  }
  return 0;
}

// Elements of row ra of a and row rb of b (rows of w) whose bits differ, and the largest difference.
std::pair<uint32_t, double> bitDiff(const std::vector<float> &a, const std::vector<float> &b, uint32_t w, uint32_t ra,
                                    uint32_t rb) {
  uint32_t differ = 0;
  double worst = 0;
  for (uint32_t j = 0; j < w; ++j) {
    const float u = a[ra * w + j], v = b[rb * w + j];
    if (std::memcmp(&u, &v, 4)) ++differ, worst = std::fmax(worst, std::fabs(double(u) - v));
  }
  return {differ, worst};
}

// Each row of the tree step against decoding its path as a chain from the
// same committed state, block by block: the GPU's results should be the same
// bits, since a row's path goes through the same operations in the same order.
int checkTreeBits(const std::string &gguf, const std::string &lib, uint32_t L) {
  Engine e(gguf, lib, layerOptions(L));
  Tokenizer tok(e.model());
  ref::Model r(e.model());
  BufView mini = e.gpu().alloc(Engine::kMaxRows * 16 * 72, "ple-mini");
  const std::vector<Step> steps = testSteps(tok);
  const size_t treeAt = steps.size() - 2; // the tree step; the steps before it are committed first
  const Step &tree = steps[treeAt];
  std::vector<uint32_t> seq0;
  const auto commitBefore = [&] {
    e.reset();
    seq0.clear();
    for (size_t s = 0; s < treeAt; ++s) {
      runStep(e, r, L, steps[s], seq0, mini);
      e.accept(steps[s].keep);
      for (uint32_t k : steps[s].keep) seq0.push_back(steps[s].tokens[k]);
    }
  };
  commitBefore();
  const std::vector<Snap> t = runStep(e, r, L, tree, seq0, mini);
  const StepTree shape = e.step();
  e.accept(std::vector<uint32_t>{});
  // What each block writes: 1 streams, 2 branch, 4 x.
  const char *names[] = {"ple", "mix", "mixer", "ffn-mix", "moe"};
  const uint32_t writes[] = {1, 1 | 4, 2, 1 | 4, 2};
  for (uint32_t i = 0; i < tree.tokens.size(); ++i) {
    const uint32_t n = shape.depth[i] + 1;
    Step chain;
    for (uint32_t d = 0; d < n; ++d) {
      chain.tokens.push_back(tree.tokens[shape.path[i][d]]);
      chain.parents.push_back(int32_t(d) - 1);
    }
    commitBefore();
    const std::vector<Snap> c = runStep(e, r, L, chain, seq0, mini);
    e.accept(std::vector<uint32_t>{});
    for (uint32_t k = 1; k < 6; ++k) {
      const uint32_t out = writes[k - 1];
      const auto none = std::pair<uint32_t, double>{0, 0};
      const auto [ds, ws] = out & 1 ? bitDiff(t[k].streams, c[k].streams, W, i, n - 1) : none;
      const auto [db, wb] = out & 2 ? bitDiff(t[k].branch, c[k].branch, H, i, n - 1) : none;
      const auto [dx, wx] = out & 4 ? bitDiff(t[k].x, c[k].x, H, i, n - 1) : none;
      const bool same = ds + db + dx == 0;
      failed = failed || !same;
      if (same) {
        std::printf("  row %u (depth %u) %-8s same bits\n", i, n - 1, names[k - 1]);
        continue;
      }
      std::printf("  row %u (depth %u) %-8s streams %u differ (max %.3g), branch %u (max %.3g), x %u (max %.3g)"
                  "  MISMATCH\n",
                  i, n - 1, names[k - 1], ds, ws, db, wb, dx, wx);
    }
  }
  return 0;
}

int checkHead(const std::string &gguf, const std::string &lib) {
  EngineOptions opt;
  opt.copyWeights = true;
  opt.allLayers = false;
  Engine e(gguf, lib, opt);
  const GgufModel &m = e.model();
  ref::Model r(m);
  const uint32_t rows = 2, tokens[2] = {9419, 13};
  std::vector<float> in(rows * W), br(rows * H), w(rows * 4);
  for (uint32_t i = 0; i < rows; ++i) makeInputs(m, tokens[i], i, &in[i * W], &br[i * H], &w[i * 4]);
  std::memcpy(f(e.s.streams), in.data(), in.size() * 4);
  std::memcpy(f(e.s.branch), br.data(), br.size() * 4);
  std::memcpy(f(e.s.w1), w.data(), w.size() * 4);
  Encoder enc(e);
  e.head(enc, rows);
  std::printf("head: gpu %.3f ms\n", enc.finish() * 1e3);
  for (uint32_t i = 0; i < rows; ++i) {
    const auto logits = r.logits(&in[i * W], &br[i * H], &w[i * 4]);
    compare("logits", i, f(e.s.logits) + uint64_t(i) * Engine::kVocab, logits.data(), Engine::kVocab);
    const uint32_t want = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    const uint32_t got = reinterpret_cast<uint32_t *>(e.s.argmax.host)[i];
    std::printf("  row %u argmax gpu %u ref %u%s\n", i, got, want, got == want ? "" : "  MISMATCH");
    failed = failed || got != want;
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: layer_check GGUF METALLIB LAYER|head|bits:LAYER\n");
    return 2;
  }
  try {
    const std::string what = argv[3];
    if (what == "head")
      checkHead(argv[1], argv[2]);
    else if (what.rfind("bits:", 0) == 0)
      checkTreeBits(argv[1], argv[2], uint32_t(std::stoul(what.substr(5))));
    else
      checkLayer(argv[1], argv[2], uint32_t(std::stoul(what)));
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "layer_check: %s\n", ex.what());
    return 1;
  }
  std::printf(failed ? "FAILED\n" : "ok\n");
  return failed ? 1 : 0;
}
