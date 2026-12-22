#include "draft_ref.hpp"

#include "dequant.hpp"
#include "model_shapes.hpp"
#include "reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace q4e::ref {

namespace {
constexpr uint32_t H = 2048, kHeads = 16, kKvHeads = 2, kDim = 128, kInter = 6144;
constexpr uint32_t kKv = kKvHeads * kDim, kDyn = 512, kSel = 256;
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

// NeoX rotation over the whole 128-dim head: pairs (i, i + 64).
void rope(float *x, uint32_t pos) {
  for (uint32_t i = 0; i < 64; ++i) {
    const double ang = double(pos) / std::pow(double(kTheta), double(i) / 64.0);
    const float c = float(std::cos(ang)), s = float(std::sin(ang));
    const float a = x[i], b = x[i + 64];
    x[i] = a * c - b * s;
    x[i + 64] = b * c + a * s;
  }
}

float silu(float x) { return x / (1.f + std::exp(-x)); }

const uint32_t kStops[] = {248044, 248046};
} // namespace

Draft::Draft(const Safetensors &weights, const GgufModel &target) : w_(weights), target_(target) {
  requireModelShapes(target);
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
  std::vector<float> Y(nx * N);
  auto work = [&](uint64_t a, uint64_t b) {
    std::vector<float> row(K);
    for (uint64_t n = a; n < b; ++n) {
      for (uint64_t k = 0; k < K; ++k) row[k] = bf16(e.data, n * K + k);
      for (uint32_t j = 0; j < nx; ++j) {
        double s = 0;
        for (uint64_t k = 0; k < K; ++k) s += double(row[k]) * X[j * K + k];
        Y[j * N + n] = float(s);
      }
    }
  };
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < 4; ++i) pool.emplace_back(work, N * i / 4, N * (i + 1) / 4);
  for (auto &t : pool) t.join();
  return Y;
}

// A context row's K and V for one layer, from hc (no input norm, no conv).
void Draft::kv(uint32_t L, const float *hc, uint32_t pos, float *k, float *v) const {
  const std::string b = "layers." + std::to_string(L) + ".self_attn.";
  const auto K = mv(b + "k_proj.weight", kKv, H, hc, 1), V = mv(b + "v_proj.weight", kKv, H, hc, 1);
  const auto kn = vec(b + "k_norm.weight", {kDim});
  for (uint32_t h = 0; h < kKvHeads; ++h) {
    rms(&K[h * kDim], kn.data(), kDim, k + h * kDim);
    rope(k + h * kDim, pos);
  }
  std::copy(V.begin(), V.end(), v);
}

void Draft::addContext(uint32_t pos, const float *captures) {
  if (pos != contextLength()) throw std::runtime_error("draft context out of order");
  const auto f = mv("fc.weight", H, 5 * H, captures, 1);
  std::vector<float> hc(H);
  rms(f.data(), vec("hidden_norm.weight", {H}).data(), H, hc.data());
  for (uint32_t L = 0; L < kLayers; ++L) {
    k_[L].resize((pos + 1) * 256);
    v_[L].resize((pos + 1) * 256);
    kv(L, hc.data(), pos, &k_[L][pos * 256], &v_[L][pos * 256]);
  }
}

void Draft::truncate(uint32_t positions) {
  for (uint32_t L = 0; L < kLayers; ++L) {
    k_[L].resize(uint64_t(positions) * 256);
    v_[L].resize(uint64_t(positions) * 256);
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
  for (uint32_t r = 0; r < R; ++r) dequantizeRow(embd, r == 0 ? anchor : kMask, &h[r * H]);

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
    auto q = mv(b + "self_attn.q_proj.weight", H, H, c.data(), R);
    auto k = mv(b + "self_attn.k_proj.weight", kKv, H, c.data(), R);
    const auto v = mv(b + "self_attn.v_proj.weight", kKv, H, c.data(), R);
    const auto qn = vec(b + "self_attn.q_norm.weight", {kDim}), kn = vec(b + "self_attn.k_norm.weight", {kDim});
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t hd = 0; hd < kHeads; ++hd) {
        float *p = &q[r * H + hd * kDim];
        rms(p, qn.data(), kDim, p);
        rope(p, pos + r);
      }
      for (uint32_t hd = 0; hd < kKvHeads; ++hd) {
        float *p = &k[r * 256 + hd * kDim];
        rms(p, kn.data(), kDim, p);
        rope(p, pos + r);
      }
    }
    // Attention over the context window and the block rows up to r.
    std::vector<float> a(R * H);
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t hd = 0; hd < kHeads; ++hd) {
        const uint32_t kh = hd / (kHeads / kKvHeads);
        const float *qr = &q[r * H + hd * kDim];
        const uint32_t first = pos + r + 1 > kWindow ? pos + r + 1 - kWindow : 0;
        std::vector<double> sc;
        std::vector<const float *> vs;
        for (uint32_t j = first; j < pos; ++j) {
          double d = 0;
          for (uint32_t i = 0; i < kDim; ++i) d += double(qr[i]) * k_[L][j * 256 + kh * kDim + i];
          sc.push_back(d / std::sqrt(double(kDim)));
          vs.push_back(&v_[L][j * 256 + kh * kDim]);
        }
        for (uint32_t j = 0; j <= r; ++j) {
          double d = 0;
          for (uint32_t i = 0; i < kDim; ++i) d += double(qr[i]) * k[j * 256 + kh * kDim + i];
          sc.push_back(d / std::sqrt(double(kDim)));
          vs.push_back(&v[j * 256 + kh * kDim]);
        }
        const double m = *std::max_element(sc.begin(), sc.end());
        double den = 0, num[kDim] = {};
        for (size_t j = 0; j < sc.size(); ++j) {
          const double p = std::exp(sc[j] - m);
          den += p;
          for (uint32_t i = 0; i < kDim; ++i) num[i] += p * vs[j][i];
        }
        for (uint32_t i = 0; i < kDim; ++i) a[r * H + hd * kDim + i] = float(num[i] / den);
      }
    const auto o = mv(b + "self_attn.o_proj.weight", H, H, a.data(), R);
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
  std::vector<float> logits(P * V, -INFINITY);
  if (narrow) {
    constexpr uint64_t kLow = 95744, kHigh = 248000;
    std::vector<float> part(P * std::max(kLow, V - kHigh));
    matmat(head, 0, kLow, normed.data(), P, part.data());
    for (uint32_t p = 0; p < P; ++p) std::copy_n(&part[p * kLow], kLow, &logits[p * V]);
    matmat(head, kHigh, V - kHigh, normed.data(), P, part.data());
    for (uint32_t p = 0; p < P; ++p) std::copy_n(&part[p * (V - kHigh)], V - kHigh, &logits[p * V + kHigh]);
  } else {
    matmat(head, 0, V, normed.data(), P, logits.data());
  }
  sel_ = mv("candidate_selector.hidden_projection.weight", kSel, H, normed.data(), P);
  top16.assign(P, {});
  top16Logits.assign(P, {});

  std::vector<uint32_t> chain;
  bool open = true;
  uint32_t prev = anchor;
  for (uint32_t p = 0; p < P; ++p) {
    const float *lg = &logits[p * V];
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
