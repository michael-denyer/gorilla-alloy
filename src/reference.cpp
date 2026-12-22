#include "reference.hpp"

#include "dequant.hpp"
#include "model_shapes.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace q4e::ref {

namespace {
constexpr uint32_t H = 2048, S = 4, W = S * H, kLayers = 40;
constexpr unsigned kThreads = 4;
constexpr float kEps = 1e-6f;

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float silu(float x) { return x * sigmoid(x); }

double dot(const float *a, const float *b, uint32_t n) {
  double s = 0;
  for (uint32_t i = 0; i < n; ++i) s += double(a[i]) * b[i];
  return s;
}

float rmsInverse(const float *x, uint32_t n) { return float(1.0 / std::sqrt(dot(x, x, n) / n + kEps)); }

void roundAll(Vec &v) {
  for (float &x : v) x = bf(x);
}
} // namespace

float bf(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000u) == 0x7F800000u) return x; // inf, nan
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  std::memcpy(&x, &u, 4);
  return x;
}

void matvec(const Tensor &t, uint64_t first, uint64_t count, const float *x, float *y) {
  const uint32_t K = uint32_t(t.dims[0]);
  auto work = [&](uint64_t a, uint64_t b) {
    Vec row(K);
    for (uint64_t n = a; n < b; ++n) {
      dequantizeRow(t, first + n, row.data());
      y[n] = float(dot(row.data(), x, K));
    }
  };
  if (count < 256) return work(0, count);
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < kThreads; ++i) pool.emplace_back(work, count * i / kThreads, count * (i + 1) / kThreads);
  for (auto &th : pool) th.join();
}

void matmat(const Tensor &t, uint64_t first, uint64_t count, const float *X, uint32_t nx, float *Y) {
  const uint32_t K = uint32_t(t.dims[0]);
  auto work = [&](uint64_t a, uint64_t b) {
    Vec row(K);
    for (uint64_t n = a; n < b; ++n) {
      dequantizeRow(t, first + n, row.data());
      for (uint32_t j = 0; j < nx; ++j) Y[j * count + n] = float(dot(row.data(), X + uint64_t(j) * K, K));
    }
  };
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < kThreads; ++i) pool.emplace_back(work, count * i / kThreads, count * (i + 1) / kThreads);
  for (auto &th : pool) th.join();
}

Model::Model(const GgufModel &m) : m_(m) {
  requireModelShapes(m);
  const auto mult = m.metaUs("qwen4exp.ple.layer_multipliers");
  const auto offs = m.metaUs("qwen4exp.ple.head_offsets");
  const auto voc = m.metaUs("qwen4exp.ple.head_vocab_sizes");
  if (mult.size() != 3 || offs.size() != 16 || voc.size() != 16) throw std::runtime_error("unexpected PLE metadata");
  std::copy(mult.begin(), mult.end(), mult_.begin());
  std::copy(offs.begin(), offs.end(), offset_.begin());
  std::copy(voc.begin(), voc.end(), vocab_.begin());
  eos_ = m.hasMeta("qwen4exp.ple.eos_token_id") ? uint32_t(m.metaU("qwen4exp.ple.eos_token_id")) : 248044;
  reset();
}

void Model::reset() {
  gdnState.assign(kLayers, {});
  kv.assign(kLayers, {});
  for (uint32_t L = 0; L < kLayers; ++L)
    if ((L + 1) % 4 != 0) gdnState[L] = {Vec(32 * 128 * 128, 0.f), Vec(3 * 8192, 0.f)};
  pleHist.assign(9 * W, 0.f);
  tokens.clear();
  captures.assign(5 * H, 0.f);
}

Vec Model::all(const std::string &name) const {
  const Tensor &x = t(name);
  Vec out(x.elements());
  dequantize(x.type, x.data, 0, x.elements(), out.data());
  return out;
}

Vec Model::mv(const std::string &name, const float *x, uint64_t first, uint64_t count) const {
  const Tensor &w = t(name);
  if (!count) count = w.elements() / w.dims[0];
  Vec y(count);
  matvec(w, first, count, x, y.data());
  return y;
}

void Model::embed(uint32_t token, float *streams) const {
  const Tensor &e = t("token_embd.weight");
  if (token >= e.dims[1]) token = 0;
  Vec row(H);
  dequantizeRow(e, token, row.data());
  for (uint32_t s = 0; s < S; ++s)
    for (uint32_t d = 0; d < H; ++d) streams[s * H + d] = bf(row[d]);
}

// docs/spec/hc_ple_moe_head.md §2.1.
Vec Model::mix(const std::string &stem, float *streams, const float *branch, const float *wPrev, float *wNew) const {
  if (branch)
    for (uint32_t s = 0; s < S; ++s)
      for (uint32_t d = 0; d < H; ++d) streams[s * H + d] += branch[d] * wPrev[s];
  const Vec norm = all(stem + "_norm.weight");
  Vec v(W), n(W);
  for (uint32_t s = 0; s < S; ++s) {
    const float scale = rmsInverse(streams + s * H, H);
    for (uint32_t d = 0; d < H; ++d) {
      const uint32_t c = s * H + d;
      v[c] = streams[c] * scale * norm[c];
      n[c] = bf(v[c]);
    }
  }
  const std::string down = stem + (wNew ? "_down_inject.weight" : "_down.weight");
  if (wNew) {
    const Vec inject = mv(down, v.data(), 256, 4);
    for (uint32_t j = 0; j < S; ++j) wNew[j] = 2.f * sigmoid(inject[j] / 4.f);
  }
  Vec low = mv(down, n.data(), 0, 256);
  for (float &x : low) x = bf(silu(bf(x) / 4.f));
  Vec g = mv(stem + "_up.weight", low.data());
  roundAll(g);
  Vec x(H);
  for (uint32_t d = 0; d < H; ++d) {
    float sum = 0.f;
    for (uint32_t s = 0; s < S; ++s) sum += n[s * H + d] * sigmoid(g[s * H + d]);
    x[d] = bf(sum / 4.f);
  }
  return x;
}

// §4.1.
std::array<uint32_t, 16> Model::pleIndex(uint32_t token, uint32_t back1, uint32_t back2) const {
  uint64_t c[3] = {token, 0, 0};
  bool cut = false;
  const uint32_t prev[2] = {back1, back2};
  for (int b = 0; b < 2; ++b) {
    cut = cut || prev[b] == kNone || prev[b] == eos_;
    c[b + 1] = cut ? eos_ : prev[b];
  }
  const uint64_t h2 = (c[0] * mult_[0]) ^ (c[1] * mult_[1]);
  const uint64_t h3 = h2 ^ (c[2] * mult_[2]);
  std::array<uint32_t, 16> idx;
  for (int g = 0; g < 8; ++g) idx[g] = uint32_t(h2 % vocab_[g] + offset_[g]);
  for (int g = 0; g < 8; ++g) idx[8 + g] = uint32_t(h3 % vocab_[8 + g] + offset_[8 + g]);
  return idx;
}

// §4.2 to §4.5.
void Model::ple(float *streams, uint32_t token, uint32_t back1, uint32_t back2) {
  const auto idx = pleIndex(token, back1, back2);
  const Tensor &table = t("per_layer_token_embd.weight");
  Vec r(16 * 128);
  for (int h = 0; h < 16; ++h) {
    dequantizeRow(table, idx[h], r.data() + h * 128);
    for (int i = 0; i < 128; ++i) r[h * 128 + i] = bf(r[h * 128 + i]);
  }
  Vec k = mv("blk.1.ple_key.weight", r.data()), val = mv("blk.1.ple_value.weight", r.data());
  roundAll(k);
  roundAll(val);
  const Vec keyNorm = all("blk.1.ple_norm_key.weight"), queryNorm = all("blk.1.ple_norm_query.weight");
  const Vec convNorm = all("blk.1.ple_norm_conv.weight"), taps = all("blk.1.ple_conv1d.weight");
  float gate[S];
  for (uint32_t s = 0; s < S; ++s) {
    const float ks = rmsInverse(k.data() + s * H, H), qs = rmsInverse(streams + s * H, H);
    double d = 0;
    for (uint32_t i = 0; i < H; ++i) {
      const uint32_t c = s * H + i;
      d += double(k[c] * ks * keyNorm[c]) * (streams[c] * qs * queryNorm[c]);
    }
    const float score = float(d / std::sqrt(2048.0));
    gate[s] = sigmoid((score > 0 ? 1.f : score < 0 ? -1.f : 0.f) * std::sqrt(std::max(std::fabs(score), 1e-6f)));
  }
  const double vss = dot(val.data(), val.data(), H);
  Vec gated(W), cin(W);
  for (uint32_t s = 0; s < S; ++s) {
    const float cs = float(1.0 / std::sqrt(double(gate[s]) * gate[s] * vss / H + kEps));
    for (uint32_t d = 0; d < H; ++d) {
      const uint32_t c = s * H + d;
      gated[c] = val[d] * gate[s];
      cin[c] = bf(gated[c] * cs * convNorm[c]);
    }
  }
  for (uint32_t c = 0; c < W; ++c) {
    // taps k = 0..3 read 9, 6, 3 and 0 rows back; hist[9 + t] is t rows back.
    float sum = 0.f;
    for (int kk = 0; kk < 4; ++kk) {
      const int back = (3 - kk) * 3;
      const float in = back == 0 ? cin[c] : pleHist[(9 - back) * W + c];
      sum += taps[c * 4 + kk] * in;
    }
    streams[c] += gated[c] + silu(sum);
  }
  std::memmove(pleHist.data(), pleHist.data() + W, 8 * W * sizeof(float));
  std::memcpy(pleHist.data() + 8 * W, cin.data(), W * sizeof(float));
}

// docs/spec/gdn_attention.md §2.3, GGUF head order.
Vec Model::gdn(uint32_t L, const float *x) {
  const std::string b = "blk." + std::to_string(L) + ".";
  GdnState &st = gdnState[L];
  Vec P = mv(b + "attn_qkv_gate.weight", x), ba = mv(b + "ssm_beta_alpha.weight", x);
  roundAll(P);
  roundAll(ba);
  const Vec w = all(b + "ssm_conv1d.weight"), A = all(b + "ssm_a"), dtb = all(b + "ssm_dt.bias");
  const Vec norm = all(b + "ssm_norm.weight");
  Vec u(8192);
  for (uint32_t c = 0; c < 8192; ++c) {
    const float hist[4] = {st.conv[c], st.conv[8192 + c], st.conv[2 * 8192 + c], P[c]};
    float acc = 0.f;
    for (int tap = 0; tap < 4; ++tap) acc += hist[tap] * w[c * 4 + tap];
    u[c] = bf(silu(bf(acc)));
    st.conv[c] = hist[1];
    st.conv[8192 + c] = hist[2];
    st.conv[2 * 8192 + c] = hist[3];
  }
  Vec q(2048), k(2048);
  for (uint32_t h = 0; h < 16; ++h) {
    const float qs = rmsInverse(&u[h * 128], 128), ks = rmsInverse(&u[2048 + h * 128], 128);
    for (uint32_t d = 0; d < 128; ++d) {
      q[h * 128 + d] = bf(bf(u[h * 128 + d] * qs) * (1.f / 128.f));
      k[h * 128 + d] = bf(bf(u[2048 + h * 128 + d] * ks) * float(1.0 / std::sqrt(128.0)));
    }
  }
  Vec hOut(4096);
  for (uint32_t tv = 0; tv < 32; ++tv) {
    const uint32_t h = tv % 16;
    const float beta = bf(sigmoid(ba[tv]));
    const float xa = bf(ba[32 + tv] + dtb[tv]);
    const float sp = bf(std::max(xa, 0.f) + std::log1p(std::exp(-std::fabs(xa))));
    const float decay = std::exp(A[tv] * sp);
    Vec o(128);
    for (uint32_t i = 0; i < 128; ++i) {
      float *row = &st.S[(uint64_t(tv) * 128 + i) * 128];
      const float vi = u[4096 + tv * 128 + i];
      const float delta = (vi - decay * float(dot(row, &k[h * 128], 128))) * beta;
      for (uint32_t j = 0; j < 128; ++j) row[j] = row[j] * decay + k[h * 128 + j] * delta;
      o[i] = bf(float(dot(row, &q[h * 128], 128)));
    }
    const float inv = rmsInverse(o.data(), 128);
    for (uint32_t d = 0; d < 128; ++d) {
      const float n = bf(o[d] * inv * norm[d]);
      hOut[tv * 128 + d] = bf(n * sigmoid(P[8192 + tv * 128 + d]));
    }
  }
  Vec y = mv(b + "ssm_out.weight", hOut.data());
  roundAll(y);
  return y;
}

namespace {
  // RMS norm, weight, then NeoX RoPE on the first 64 dims (§3.2).
  void normRope(const float *src, const float *w, uint32_t pos, float base, float *out) {
    const float inv = rmsInverse(src, 256);
    float nrm[256];
    for (int d = 0; d < 256; ++d) nrm[d] = bf(src[d] * inv * w[d]);
    for (int i = 0; i < 32; ++i) {
      const float f = 1.0f / float(std::pow(double(base), double(float(i) / 32.0f)));
      const float ang = float(pos) * f, c = std::cos(ang), s = std::sin(ang);
      out[i] = bf(nrm[i] * c - nrm[i + 32] * s);
      out[i + 32] = bf(nrm[i + 32] * c + nrm[i] * s);
    }
    for (int d = 64; d < 256; ++d) out[d] = nrm[d];
  }

  // QSA indexer RMS norm (128 dim, unrounded before RoPE), NeoX RoPE on first 64 dims, then bf16 (§4).
  void qsaNormRope(const float *src, const float *w, uint32_t pos, float base, float *out) {
    const float inv = rmsInverse(src, 128);
    float nrm[128];
    for (int d = 0; d < 128; ++d) nrm[d] = src[d] * inv * w[d];
    for (int i = 0; i < 32; ++i) {
      const float f = 1.0f / float(std::pow(double(base), double(float(i) / 32.0f)));
      const float ang = float(pos) * f, c = std::cos(ang), s = std::sin(ang);
      out[i] = bf(nrm[i] * c - nrm[i + 32] * s);
      out[i + 32] = bf(nrm[i + 32] * c + nrm[i] * s);
    }
    for (int d = 64; d < 128; ++d) out[d] = bf(nrm[d]);
  }

// §5.1.
void quantize(const float *x, int8_t *codes, float &scale) {
  float mx = 0.f;
  for (int d = 0; d < 256; ++d) mx = std::max(mx, std::fabs(x[d]));
  for (int d = 0; d < 256; ++d)
    codes[d] = mx == 0.f ? 0 : int8_t(std::clamp(std::nearbyint(x[d] * 127.f / mx), -127.f, 127.f));
  scale = mx == 0.f ? 0.f : mx / 127.f;
}
} // namespace

// §3.
Vec Model::attention(uint32_t L, uint32_t pos, const float *x) {
  const std::string b = "blk." + std::to_string(L) + ".";
  KvState &c = kv[L];
  Vec Q = mv(b + "attn_q.weight", x), K = mv(b + "attn_k.weight", x), V = mv(b + "attn_v.weight", x);
  roundAll(Q);
  roundAll(K);
  roundAll(V);
  const Vec qn = all(b + "attn_q_norm.weight"), kn = all(b + "attn_k_norm.weight");
  const float base = m_.hasMeta("qwen4exp.rope.freq_base") ? float(m_.metaF("qwen4exp.rope.freq_base")) : 1e7f;
  if (c.ks.size() != uint64_t(pos) * 2) throw std::runtime_error("attention position out of order");
  c.k.resize((pos + 1) * 512);
  c.v.resize((pos + 1) * 512);
  c.ks.resize((pos + 1) * 2);
  c.vs.resize((pos + 1) * 2);
  for (uint32_t kh = 0; kh < 2; ++kh) {
    float kr[256];
    normRope(&K[kh * 256], kn.data(), pos, base, kr);
    quantize(kr, &c.k[(pos * 2 + kh) * 256], c.ks[pos * 2 + kh]);
    quantize(&V[kh * 256], &c.v[(pos * 2 + kh) * 256], c.vs[pos * 2 + kh]);
  }
  // QSA indexer bookkeeping (§4): project raw key, pool on completed blocks.
  if (c.qsaPending.size() != 3 * 128) c.qsaPending.assign(3 * 128, 0.f);
  Vec kRaw = mv(b + "indexer.k_proj.weight", x);
  roundAll(kRaw);
  const uint32_t slot = pos % 4;
  const uint32_t complete = (pos + 1) / 4;
  if (slot < 3) {
    std::copy(kRaw.begin(), kRaw.end(), c.qsaPending.begin() + slot * 128);
  } else {
    float kmean[128];
    for (int d = 0; d < 128; ++d) {
      const float sum = c.qsaPending[d] + c.qsaPending[128 + d] + c.qsaPending[256 + d] + kRaw[d];
      kmean[d] = sum * 0.25f;
    }
    const Vec ikn = all(b + "indexer.k_norm.weight");
    const uint32_t blkIdx = pos / 4;
    if (c.qsaIndex.size() < uint64_t(blkIdx + 1) * 128) c.qsaIndex.resize(uint64_t(blkIdx + 1) * 128, 0.f);
    qsaNormRope(kmean, ikn.data(), blkIdx * 4, base, &c.qsaIndex[uint64_t(blkIdx) * 128]);
    std::fill(c.qsaPending.begin(), c.qsaPending.end(), 0.f);
  }

  // QSA block selection when complete > 512 (pos >= 2051).
  std::vector<uint32_t> blocks;
  if (complete > 512) {
    const Vec iqRaw = mv(b + "indexer.q_proj.weight", x);
    const Vec iqn = all(b + "indexer.q_norm.weight");
    float qi[4][128];
    for (uint32_t ih = 0; ih < 4; ++ih) qsaNormRope(&iqRaw[ih * 128], iqn.data(), pos, base, qi[ih]);
    const float invSqrt128 = 1.0f / std::sqrt(128.0f);
    std::vector<std::pair<float, uint32_t>> scored(complete);
    for (uint32_t blk = 0; blk < complete; ++blk) {
      const float *kb = &c.qsaIndex[uint64_t(blk) * 128];
      float s = 0.f;
      for (uint32_t ih = 0; ih < 4; ++ih) {
        const float d = float(dot(qi[ih], kb, 128));
        if (d > 0.f) s += d;
      }
      scored[blk] = {s * invSqrt128, blk};
    }
    std::partial_sort(scored.begin(), scored.begin() + 512, scored.end(),
                      [](const auto &a, const auto &b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    blocks.reserve(513);
    for (uint32_t i = 0; i < 512; ++i) blocks.push_back(scored[i].second);
    std::sort(blocks.begin(), blocks.end());
    blocks.push_back(complete); // tail block
  }

  Vec g(4096);
  for (uint32_t qh = 0; qh < 16; ++qh) {
    const uint32_t kh = qh / 8;
    float q[256];
    normRope(&Q[qh * 512], qn.data(), pos, base, q);
    if (complete <= 512) {
      std::vector<double> sc(pos + 1);
      double mx = -INFINITY;
      for (uint32_t j = 0; j <= pos; ++j) {
        double d = 0;
        for (int i = 0; i < 256; ++i) d += double(q[i]) * c.k[(j * 2 + kh) * 256 + i];
        sc[j] = float(d * c.ks[j * 2 + kh] * 0.0625);
        mx = std::max(mx, sc[j]);
      }
      double den = 0, num[256] = {};
      for (uint32_t j = 0; j <= pos; ++j) {
        const float p = float(std::exp(sc[j] - mx));
        den += p;
        const float P = bf(p * c.vs[j * 2 + kh]);
        for (int i = 0; i < 256; ++i) num[i] += double(P) * c.v[(j * 2 + kh) * 256 + i];
      }
      for (int d = 0; d < 256; ++d) {
        const float a = bf(float(num[d] / den));
        g[qh * 256 + d] = bf(a * sigmoid(Q[qh * 512 + 256 + d]));
      }
    } else {
      std::vector<uint32_t> toks;
      toks.reserve(blocks.size() * 4);
      for (uint32_t blk : blocks)
        for (uint32_t t = 0; t < 4; ++t) {
          const uint32_t j = blk * 4 + t;
          if (j <= pos) toks.push_back(j);
        }
      std::vector<double> sc(toks.size());
      double mx = -INFINITY;
      for (size_t idx = 0; idx < toks.size(); ++idx) {
        const uint32_t j = toks[idx];
        double d = 0;
        for (int i = 0; i < 256; ++i) d += double(q[i]) * c.k[(j * 2 + kh) * 256 + i];
        sc[idx] = float(d * c.ks[j * 2 + kh] * 0.0625);
        mx = std::max(mx, sc[idx]);
      }
      double den = 0, num[256] = {};
      for (size_t idx = 0; idx < toks.size(); ++idx) {
        const uint32_t j = toks[idx];
        const float p = float(std::exp(sc[idx] - mx));
        den += p;
        const float P = bf(p * c.vs[j * 2 + kh]);
        for (int i = 0; i < 256; ++i) num[i] += double(P) * c.v[(j * 2 + kh) * 256 + i];
      }
      for (int d = 0; d < 256; ++d) {
        const float a = bf(float(num[d] / den));
        g[qh * 256 + d] = bf(a * sigmoid(Q[qh * 512 + 256 + d]));
      }
    }
  }
  Vec y = mv(b + "attn_output.weight", g.data());
  roundAll(y);
  return y;
}

// docs/spec/hc_ple_moe_head.md §5.
Vec Model::moe(uint32_t L, const float *x) const {
  const std::string b = "blk." + std::to_string(L) + ".";
  const Vec logit = mv(b + "ffn_gate_inp.weight", x);
  std::vector<uint32_t> order(256);
  for (uint32_t e = 0; e < 256; ++e) order[e] = e;
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t c) { return logit[a] > logit[c]; });
  if (pinnedRoutes)
    for (int r = 0; r < 8; ++r) order[r] = pinnedRoutes[L * 8 + r];
  for (int r = 0; r < 8; ++r) routes[L * 8 + r] = uint8_t(order[r]);
  float wt[9], sum = 0.f;
  for (int r = 0; r < 8; ++r) sum += (wt[r] = std::exp(logit[order[r]] - logit[order[0]]));
  for (int r = 0; r < 8; ++r) wt[r] /= sum;
  wt[8] = sigmoid(float(dot(x, all(b + "ffn_gate_inp_shexp.weight").data(), H)));
  Vec branch(H, 0.f);
  std::vector<double> acc(H, 0.0);
  for (int r = 0; r < 9; ++r) {
    const bool shared = r == 8;
    const uint64_t e = shared ? 0 : order[r];
    Vec gate = shared ? mv(b + "ffn_gate_shexp.weight", x) : mv(b + "ffn_gate_exps.weight", x, e * 512, 512);
    Vec up = shared ? mv(b + "ffn_up_shexp.weight", x) : mv(b + "ffn_up_exps.weight", x, e * 512, 512);
    Vec act(512);
    for (int n = 0; n < 512; ++n) act[n] = bf(bf(up[n]) * silu(bf(gate[n])));
    Vec out = shared ? mv(b + "ffn_down_shexp.weight", act.data()) : mv(b + "ffn_down_exps.weight", act.data(), e * 2048, 2048);
    for (uint32_t d = 0; d < H; ++d) acc[d] += double(wt[r]) * bf(out[d]);
  }
  for (uint32_t d = 0; d < H; ++d) branch[d] = bf(float(acc[d]));
  return branch;
}

// §3 of hc_ple_moe_head.md.
Vec Model::logits(float *streams, const float *branch, const float *wPrev) const {
  const Vec h = mix("output_hc", streams, branch, wPrev, nullptr);
  return mv("output.weight", h.data());
}

Vec Model::step(uint32_t token) {
  const uint32_t pos = uint32_t(tokens.size());
  const uint32_t back1 = pos >= 1 ? tokens[pos - 1] : kNone, back2 = pos >= 2 ? tokens[pos - 2] : kNone;
  Vec streams(W);
  embed(token, streams.data());
  Vec branch;
  float wMix[4], wFfn[4];
  for (uint32_t L = 0; L < kLayers; ++L) {
    if (L == 1) ple(streams.data(), token, back1, back2);
    const Vec x = mix("blk." + std::to_string(L) + ".hc_attn", streams.data(), L >= 2 ? branch.data() : nullptr, wFfn, wMix);
    if (L >= 20 && L <= 36 && L % 4 == 0) std::copy(x.begin(), x.end(), captures.begin() + (L - 20) / 4 * H);
    branch = (L + 1) % 4 == 0 ? attention(L, pos, x.data()) : gdn(L, x.data());
    const Vec y = mix("blk." + std::to_string(L) + ".hc_ffn", streams.data(), branch.data(), wMix, wFfn);
    branch = moe(L, y.data());
    if (L == 0)
      for (uint32_t s = 0; s < S; ++s)
        for (uint32_t d = 0; d < H; ++d) streams[s * H + d] += branch[d] * wFfn[s];
  }
  tokens.push_back(token);
  return logits(streams.data(), branch.data(), wFfn);
}

} // namespace q4e::ref
