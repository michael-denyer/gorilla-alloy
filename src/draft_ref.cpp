#include "draft_ref.hpp"

#include "dequant.hpp"
#include "model_shapes.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace q4e::ref {

namespace {
constexpr uint32_t H = 2048, kHeads = 16, kKvHeads = 2, kInter = 6144;
constexpr uint32_t kDyn = 512, kSel = 256;
constexpr float kEps = 1e-6f, kTheta = 1e7f;

float bf16(const uint8_t *p, uint64_t i) {
  uint16_t b;
  std::memcpy(&b, p + 2 * i, 2);
  return bf16ToFloat(b);
}

void rms(const float *x, const float *w, uint32_t n, float *out) {
  double s = 0;
  for (uint32_t i = 0; i < n; ++i) s += double(x[i]) * x[i];
  const float inv = float(1.0 / std::sqrt(s / n + kEps));
  for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

// NeoX rotation over the full head dimension: pairs (i, i + half).
void rope(float *x, uint32_t pos, uint32_t dim) {
  const uint32_t half = dim / 2u;
  for (uint32_t i = 0; i < half; ++i) {
    const double ang = double(pos) / std::pow(double(kTheta), double(i) / double(half));
    const float c = float(std::cos(ang)), s = float(std::sin(ang));
    const float a = x[i], b = x[i + half];
    x[i] = a * c - b * s;
    x[i + half] = b * c + a * s;
  }
}

float silu(float x) { return x / (1.f + std::exp(-x)); }

const uint32_t kStops[] = {248044, 248046};

// Affine 4-bit codes in groups of G weights, each group with an FP16 step and offset.
void quantize(float *w, uint64_t K, uint32_t G) {
  for (float *g = w; g < w + K; g += G) {
    const auto [mn, mx] = std::minmax_element(g, g + G);
    const float low = *mn, step = std::max((*mx - low) / 15.f, 1e-7f), inv = 1.f / step;
    for (uint32_t i = 0; i < G; ++i)
      g[i] = std::clamp(std::round((g[i] - low) * inv), 0.f, 15.f) * float(_Float16(step)) + float(_Float16(low));
  }
}

// Y[j][n] = row n . X[j], for the N rows of K weights that load(n, row) fills in.
std::vector<float> product(uint64_t N, uint64_t K, const float *X, uint32_t nx, const auto &load) {
  std::vector<float> Y(nx * N);
  auto work = [&](uint64_t a, uint64_t b) {
    std::vector<float> row(K);
    for (uint64_t n = a; n < b; ++n) {
      load(n, row.data());
      for (uint32_t j = 0; j < nx; ++j) {
        double s = 0;
        for (uint64_t k = 0; k < K; ++k) s += double(row[k]) * X[j * K + k];
        Y[j * N + n] = float(s);
      }
    }
  };
  const unsigned threads = std::max(4u, std::thread::hardware_concurrency());
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < threads; ++i) pool.emplace_back(work, N * i / threads, N * (i + 1) / threads);
  for (auto &t : pool) t.join();
  return Y;
}
} // namespace

Draft::Draft(const Safetensors &weights, const GgufModel &target)
    : w_(weights), target_(target), cfg_(loadDraftConfig(weights.path())) {
  requireModelShapes(target);
  dim_ = cfg_.headDim;
  qDim_ = kHeads * dim_;
  kvDim_ = kKvHeads * dim_;
}

std::vector<float> Draft::vec(const std::string &name, const std::vector<uint64_t> &shape) const {
  const auto &e = w_.tensor(name, shape);
  std::vector<float> out(e.bytes / 2);
  for (uint64_t i = 0; i < out.size(); ++i) out[i] = bf16(e.data, i);
  return out;
}

// Y[j][n] = W[n] . X[j] for a BF16 [N, K] weight.
std::vector<float> Draft::mv(const std::string &name, uint64_t N, uint64_t K, const float *X, uint32_t nx) const {
  const auto &e = w_.tensor(name, {N, K});
  return product(N, K, X, nx, [&](uint64_t n, float *row) {
    for (uint64_t k = 0; k < K; ++k) row[k] = bf16(e.data, n * K + k);
    if (fourBit) quantize(row, K, 64);
  });
}

// The context rows' K and V for one layer, from hc (no input norm, no conv).
void Draft::kv(uint32_t L, const float *hc, uint32_t pos, uint32_t rows, float *k, float *v) const {
  const std::string b = "layers." + std::to_string(L) + ".self_attn.";
  const auto K = mv(b + "k_proj.weight", kvDim_, H, hc, rows), V = mv(b + "v_proj.weight", kvDim_, H, hc, rows);
  const auto kn = vec(b + "k_norm.weight", {dim_});
  for (uint32_t h = 0; h < rows * kKvHeads; ++h) {
    const size_t off = size_t(h) * dim_;
    rms(&K[off], kn.data(), dim_, k + off);
    rope(k + off, pos + h / kKvHeads, dim_);
  }
  std::copy(V.begin(), V.end(), v);
}

void Draft::addContext(uint32_t pos, const float *captures, uint32_t rows) {
  if (pos != contextLength()) throw std::runtime_error("draft context out of order");
  const auto f = mv("fc.weight", H, 5 * H, captures, rows);
  const auto norm = vec("hidden_norm.weight", {H});
  std::vector<float> hc(rows * H);
  for (uint32_t r = 0; r < rows; ++r) rms(&f[r * H], norm.data(), H, &hc[r * H]);
  for (uint32_t L = 0; L < kLayers; ++L) {
    const size_t n = (size_t(pos) + rows) * kvDim_;
    const size_t base = size_t(pos) * kvDim_;
    k_[L].resize(n);
    v_[L].resize(n);
    kv(L, hc.data(), pos, rows, &k_[L][base], &v_[L][base]);
  }
}

double Draft::edge(uint32_t p, uint32_t a, uint32_t b) const {
  const std::vector<uint64_t> codebook = {target_.tensor("output.weight").dims[1], kSel};
  const auto &pred = w_.tensor("candidate_selector.predecessor_codebook", codebook);
  const auto &succ = w_.tensor("candidate_selector.successor_codebook", codebook);
  double e = 0;
  for (uint32_t d = 0; d < 256; ++d)
    e += double(bf16(pred.data, uint64_t(a) * 256 + d)) * sel_[p * 256 + d] * bf16(succ.data, uint64_t(b) * 256 + d);
  return e;
}

std::vector<uint32_t> Draft::propose(uint32_t anchor) {
  const uint32_t pos = contextLength(), R = kBlock;
  const Tensor &embd = target_.tensor("token_embd.weight");
  std::vector<float> h(R * H);
  for (uint32_t r = 0; r < R; ++r) dequantizeRow(embd, r == 0 ? anchor : cfg_.maskTokenId, &h[r * H]);

  for (uint32_t L = 0; L < kLayers; ++L) {
    const std::string b = "layers." + std::to_string(L) + ".";
    // conv(stage, in, dyn, base, res): two taps over block rows with per-row dynamic weights (groups of 16).
    const auto conv = [&](uint32_t s, const std::vector<float> &in, const std::vector<float> &dyn,
                          const std::vector<float> &base, const std::vector<float> *res) {
      std::vector<float> out(R * H);
      for (uint32_t r = 0; r < R; ++r)
        for (uint32_t ch = 0; ch < H; ++ch) {
          const uint32_t g = ch / 16;
          float o = in[r * H + ch] * (base[(s * 2 + 0) * H + ch] + dyn[r * 512 + (2 * s + 0) * 128 + g]);
          if (r > 0) o += in[(r - 1) * H + ch] * (base[(s * 2 + 1) * H + ch] + dyn[r * 512 + (2 * s + 1) * 128 + g]);
          if (res) o += (*res)[r * H + ch];
          out[r * H + ch] = o;
        }
      return out;
    };
    std::vector<float> x(R * H);
    const auto ln = vec(b + "input_layernorm.weight", {H});
    for (uint32_t r = 0; r < R; ++r) rms(&h[r * H], ln.data(), H, &x[r * H]);
    const auto dyn = mv(b + "attention_conv.kernel_projection.weight", kDyn, H, x.data(), R);
    const auto base = vec(b + "attention_conv.base_kernel", {2, 2, H});
    const auto c = conv(0, x, dyn, base, nullptr);
    auto q = mv(b + "self_attn.q_proj.weight", qDim_, H, c.data(), R);
    auto k = mv(b + "self_attn.k_proj.weight", kvDim_, H, c.data(), R);
    const auto v = mv(b + "self_attn.v_proj.weight", kvDim_, H, c.data(), R);
    const auto qn = vec(b + "self_attn.q_norm.weight", {dim_}), kn = vec(b + "self_attn.k_norm.weight", {dim_});
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t hd = 0; hd < kHeads; ++hd) {
        float *p = &q[r * qDim_ + hd * dim_];
        rms(p, qn.data(), dim_, p);
        rope(p, pos + r, dim_);
      }
      for (uint32_t hd = 0; hd < kKvHeads; ++hd) {
        float *p = &k[r * kvDim_ + hd * dim_];
        rms(p, kn.data(), dim_, p);
        rope(p, pos + r, dim_);
      }
    }
    // Attention over the context window and the block rows (causal or bidirectional).
    std::vector<float> a(R * qDim_);
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t hd = 0; hd < kHeads; ++hd) {
        const uint32_t kh = hd / (kHeads / kKvHeads);
        const float *qr = &q[r * qDim_ + hd * dim_];
        const uint32_t blockLen = cfg_.nonCausalBlock ? R : (r + 1u);
        const uint32_t end = pos + r + 1u;
        const uint32_t first = end > kWindow ? end - kWindow : 0;
        std::vector<double> sc;
        std::vector<const float *> vs;
        for (uint32_t j = first; j < pos; ++j) {
          double d = 0;
          for (uint32_t i = 0; i < dim_; ++i) d += double(qr[i]) * k_[L][j * kvDim_ + kh * dim_ + i];
          sc.push_back(d / std::sqrt(double(dim_)));
          vs.push_back(&v_[L][j * kvDim_ + kh * dim_]);
        }
        for (uint32_t j = 0; j < blockLen; ++j) {
          double d = 0;
          for (uint32_t i = 0; i < dim_; ++i) d += double(qr[i]) * k[j * kvDim_ + kh * dim_ + i];
          sc.push_back(d / std::sqrt(double(dim_)));
          vs.push_back(&v[j * kvDim_ + kh * dim_]);
        }
        const double m = *std::max_element(sc.begin(), sc.end());
        double den = 0;
        std::vector<double> num(dim_, 0.0);
        for (size_t j = 0; j < sc.size(); ++j) {
          const double p = std::exp(sc[j] - m);
          den += p;
          for (uint32_t i = 0; i < dim_; ++i) num[i] += p * vs[j][i];
        }
        for (uint32_t i = 0; i < dim_; ++i) a[r * qDim_ + hd * dim_ + i] = float(num[i] / den);
      }
    const auto o = mv(b + "self_attn.o_proj.weight", H, qDim_, a.data(), R);
    const auto h1 = conv(1, o, dyn, base, &h);
    std::vector<float> x2(R * H);
    const auto pln = vec(b + "post_attention_layernorm.weight", {H});
    for (uint32_t r = 0; r < R; ++r) rms(&h1[r * H], pln.data(), H, &x2[r * H]);
    const auto dyn2 = mv(b + "mlp_conv.kernel_projection.weight", kDyn, H, x2.data(), R);
    const auto base2 = vec(b + "mlp_conv.base_kernel", {2, 2, H});
    const auto c2 = conv(0, x2, dyn2, base2, nullptr);
    const auto gate = mv(b + "mlp.gate_proj.weight", kInter, H, c2.data(), R);
    const auto up = mv(b + "mlp.up_proj.weight", kInter, H, c2.data(), R);
    std::vector<float> act(R * kInter);
    for (uint32_t i = 0; i < R * kInter; ++i) act[i] = silu(gate[i]) * up[i];
    const auto m = mv(b + "mlp.down_proj.weight", H, kInter, act.data(), R);
    h = conv(1, m, dyn2, base2, &h1);
  }

  // Head on rows 1..7: the target's LM head, and the selector state.
  const uint32_t P = R - 1;
  std::vector<float> normed(P * H);
  const auto fn = vec("norm.weight", {H});
  for (uint32_t p = 0; p < P; ++p) rms(&h[(p + 1) * H], fn.data(), H, &normed[p * H]);
  const Tensor &head = target_.tensor("output.weight");
  const uint64_t V = head.dims[1];
  logits_.assign(P * V, -INFINITY);
  const auto fillLogits = [&](uint64_t first, uint64_t count) {
    const auto part = product(count, H, normed.data(), P, [&](uint64_t n, float *row) {
      dequantizeRow(head, first + n, row);
      if (fourBit) quantize(row, H, 32);
    });
    for (uint32_t p = 0; p < P; ++p) std::copy_n(&part[p * count], count, &logits_[p * V + first]);
  };
  if (narrow) {
    fillLogits(0, 95744);
    fillLogits(248000, V - 248000);
  } else {
    fillLogits(0, V);
  }
  sel_ = mv("candidate_selector.hidden_projection.weight", kSel, H, normed.data(), P);
  top16.assign(P, {});
  top16Logits.assign(P, {});

  std::vector<uint32_t> chain;
  bool open = true;
  uint32_t prev = anchor;
  for (uint32_t p = 0; p < P; ++p) {
    const float *lg = &logits_[p * V];
    std::vector<uint32_t> cand(V);
    for (uint32_t i = 0; i < V; ++i) cand[i] = i;
    std::partial_sort(cand.begin(), cand.begin() + 16, cand.end(),
                      [&](uint32_t x, uint32_t y) { return lg[x] > lg[y] || (lg[x] == lg[y] && x < y); });
    top16[p].assign(cand.begin(), cand.begin() + 16);
    for (uint32_t c = 0; c < 16; ++c) top16Logits[p].push_back(lg[cand[c]]);
    if (!open) continue;
    uint32_t best = cand[0];
    double bestScore = -INFINITY;
    for (uint32_t c = 0; c < 16; ++c) {
      const double score = lg[cand[c]] + edge(p, prev, cand[c]);
      if (score > bestScore) bestScore = score, best = cand[c];
    }
    if (std::find(std::begin(kStops), std::end(kStops), best) != std::end(kStops)) {
      open = false;
      continue;
    }
    chain.push_back(best);
    prev = best;
  }
  return chain;
}

} // namespace q4e::ref
