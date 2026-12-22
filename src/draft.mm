#include "draft.hpp"

#include "dequant.hpp"
#include "encoder.hpp"
#include "layout_check.hpp"
#include "quant_tables.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q4e {

namespace {
constexpr uint32_t H = 2048, kKv = 256, kDyn = 512, kInter = 6144, kSel = 256, kQkv = H + 2 * kKv;
constexpr uint32_t kMask = 248077;
constexpr float kEps = 1e-6f;

inline uint16_t floatToBf16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return uint16_t(bits >> 16);
}

inline uint16_t floatToF16(float x) {
  __fp16 h = static_cast<__fp16>(x);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

// Quantize one row of K float weights into AF4G64 super-tile [N/32][K/64][1152 B]
// using pure affine 4-bit quantization with FP16 (scale, bias) metadata.
void packAf4TileRowF32(const float *src, uint32_t K, uint32_t col, uint8_t *base, uint32_t colTile) {
  const uint32_t numBg = K / 64u;
  for (uint32_t bg = 0; bg < numBg; ++bg) {
    const float *w = src + bg * 64u;
    float mn = w[0], mx = w[0];
    for (uint32_t i = 1; i < 64; ++i) {
      mn = std::min(mn, w[i]);
      mx = std::max(mx, w[i]);
    }
    const float step = std::max((mx - mn) / 15.0f, 1e-7f);
    const float invStep = 1.0f / step;
    uint8_t code[64];
    for (uint32_t i = 0; i < 64; ++i)
      code[i] = uint8_t(std::clamp(std::round((w[i] - mn) * invStep), 0.0f, 15.0f));

    uint8_t *tile = base + (uint64_t(colTile) * numBg + bg) * 1152u;
    const uint32_t meta = uint32_t(floatToF16(step)) | (uint32_t(floatToF16(mn)) << 16);
    std::memcpy(tile + col * 4u, &meta, 4);
    for (uint32_t h = 0; h < 2u; ++h) {
      for (uint32_t c = 0; c < 4u; ++c) {
        const uint32_t b0 = h * 32u + c * 4u;
        const uint32_t b1 = b0 + 16u;
        const uint32_t word = uint32_t(code[b0 + 0]) | (uint32_t(code[b0 + 2]) << 4) |
                              (uint32_t(code[b1 + 0]) << 8) | (uint32_t(code[b1 + 2]) << 12) |
                              (uint32_t(code[b0 + 1]) << 16) | (uint32_t(code[b0 + 3]) << 20) |
                              (uint32_t(code[b1 + 1]) << 24) | (uint32_t(code[b1 + 3]) << 28);
        std::memcpy(tile + 128u + ((h * 4u + c) * 32u + col) * 4u, &word, 4);
      }
    }
  }
}

// Quantize one row of K float weights into AF4G32 super-tile [N/32][K/32][640 B] (5.0 bpw).
void packAf4G32TileRowF32(const float *src, uint32_t K, uint32_t col, uint8_t *base, uint32_t colTile) {
  const uint32_t numBg = K / 32u;
  for (uint32_t bg = 0; bg < numBg; ++bg) {
    const float *w = src + bg * 32u;
    float mn = w[0], mx = w[0];
    for (uint32_t i = 1; i < 32; ++i) {
      mn = std::min(mn, w[i]);
      mx = std::max(mx, w[i]);
    }
    const float step = std::max((mx - mn) / 15.0f, 1e-7f);
    const float invStep = 1.0f / step;
    uint8_t code[32];
    for (uint32_t i = 0; i < 32; ++i)
      code[i] = uint8_t(std::clamp(std::round((w[i] - mn) * invStep), 0.0f, 15.0f));

    uint8_t *tile = base + (uint64_t(colTile) * numBg + bg) * 640u;
    const uint32_t meta = uint32_t(floatToF16(step)) | (uint32_t(floatToF16(mn)) << 16);
    std::memcpy(tile + col * 4u, &meta, 4);
    for (uint32_t c = 0; c < 4u; ++c) {
      const uint32_t b0 = c * 4u;
      const uint32_t b1 = b0 + 16u;
      const uint32_t word = uint32_t(code[b0 + 0]) | (uint32_t(code[b0 + 2]) << 4) |
                            (uint32_t(code[b1 + 0]) << 8) | (uint32_t(code[b1 + 2]) << 12) |
                            (uint32_t(code[b0 + 1]) << 16) | (uint32_t(code[b0 + 3]) << 20) |
                            (uint32_t(code[b1 + 1]) << 24) | (uint32_t(code[b1 + 3]) << 28);
      std::memcpy(tile + 128u + (c * 32u + col) * 4u, &word, 4);
    }
  }
}

void packAf4TileRow(const uint16_t *src, uint32_t K, uint32_t col, uint8_t *base, uint32_t colTile) {
  float tmp[10240];
  for (uint32_t i = 0; i < K; ++i) {
    const uint32_t bits = uint32_t(src[i]) << 16;
    std::memcpy(&tmp[i], &bits, 4);
  }
  packAf4TileRowF32(tmp, K, col, base, colTile);
}

inline BufView atBf16(BufView v, uint64_t elems) {
  return {v.buffer, v.offset + elems * 2, v.host ? v.host + elems * 2 : nullptr};
}

struct DraftM2dArgsHost {
  uint32_t K, N, batch, xStride, yStride;
};

void rms(Encoder &enc, BufView x, BufView w, BufView out, uint32_t rows, uint32_t width) {
  const RmsArgs a{width, kEps};
  enc.dispatch((width % 4 == 0) ? "draft_rms_rows_f4" : "rms_rows", {x, w, out}, MTLSizeMake(rows, 1, 1),
               MTLSizeMake(256, 1, 1), &a, sizeof a);
}

void rmsBf16(Encoder &enc, BufView x, BufView w, BufView out, uint32_t rows, uint32_t width) {
  const RmsArgs a{width, kEps};
  enc.dispatch("draft_bf16_rms", {x, w, out}, MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
}

void conv1RmsBf16(Encoder &enc, BufView in, BufView dyn, BufView base, BufView res, BufView w, BufView hOut,
                  BufView normed, uint32_t rows) {
  enc.dispatch("draft_bf16_conv1_rms", {in, dyn, base, res, w, hOut, normed}, MTLSizeMake(rows, 1, 1),
               MTLSizeMake(256, 1, 1), &rows, sizeof rows);
}

void convBf16(Encoder &enc, BufView in, BufView dyn, BufView base, BufView res, BufView out, uint32_t rows,
              uint32_t stage) {
  const DraftConvArgs a{rows, stage};
  enc.dispatchThreads("draft_bf16_conv", {in, dyn, base, res.buffer ? res : in, out}, MTLSizeMake(rows * 512u, 1, 1),
                      MTLSizeMake(256, 1, 1), &a, sizeof a);
}

void conv(Encoder &enc, BufView in, BufView dyn, BufView base, BufView res, BufView out, uint32_t rows,
          uint32_t stage) {
  const DraftConvArgs a{rows, stage};
  enc.dispatchThreads("draft_conv", {in, dyn, base, res.buffer ? res : in, out}, MTLSizeMake(rows * H, 1, 1),
                      MTLSizeMake(256, 1, 1), &a, sizeof a);
}

void conv1Rms(Encoder &enc, BufView in, BufView dyn, BufView base, BufView res, BufView w, BufView hOut, BufView normed,
              uint32_t rows) {
  enc.dispatch("draft_conv1_rms", {in, dyn, base, res, w, hOut, normed}, MTLSizeMake(rows, 1, 1),
               MTLSizeMake(256, 1, 1), &rows, sizeof rows);
}

void prepareQk(Encoder &enc, BufView q, BufView qw, BufView k, BufView kw, BufView invFreq, uint32_t rows,
               uint32_t position) {
  enc.dispatch("draft_qk_prepare", {q, qw, k, kw, invFreq}, MTLSizeMake(rows, 18, 1), MTLSizeMake(64, 1, 1),
               &position, sizeof position);
}

void prepare(Encoder &enc, BufView x, BufView w, BufView invFreq, uint32_t rows, uint32_t heads, uint32_t stride,
             uint32_t position) {
  const DraftHeadArgs a{rows, heads, stride, position};
  enc.dispatch("draft_head_prepare", {x, w, invFreq}, MTLSizeMake(rows, heads, 1), MTLSizeMake(64, 1, 1), &a,
               sizeof a);
}
} // namespace

// draft_m2d for 8 and 16 rows. Every 64-weight group holds the codes 0 and 15, so the
// packing's step is 1/16 and each weight, (code - 8) / 16, is exact.
void checkDraftKernels(Gpu &gpu) {
  constexpr uint32_t K = 512, N = 64;
  ProbeRng rng;
  std::vector<float> w(N * K);
  for (uint32_t i = 0; i < N * K; ++i) w[i] = float(i % 64 < 2 ? (i % 64) * 15 : rng.in(0, 15)) / 16.0f - 0.5f;
  const BufView tile = probeBuffer(gpu, uint64_t(N / 32) * (K / 64) * 1152);
  for (uint32_t n = 0; n < N; ++n) packAf4TileRowF32(&w[n * K], K, n & 31u, tile.host, n >> 5);
  Encoder enc(gpu);
  std::vector<KernelProbe> probes;
  for (const uint32_t rows : {8u, 16u}) {
    std::vector<float> x(rows * K);
    for (float &v : x) v = rng.eighth();
    KernelProbe p{rows <= 8 ? "draft_m2d_af4_sg8_r8" : "draft_m2d_af4_sg8_r16", probeBuffer(gpu, rows * N * 2), true,
                  std::vector<float>(rows * N), 1e-3};
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        double s = 0;
        for (uint32_t k = 0; k < K; ++k) s += double(x[r * K + k]) * w[n * K + k];
        p.expected[r * N + n] = roundBf16(float(s));
      }
    const DraftM2dArgsHost a{K, N, rows, K, N};
    enc.dispatch(p.kernel, {tile, bf16ProbeBuffer(gpu, x), p.out}, MTLSizeMake(N / 32, 1, 1), MTLSizeMake(256, 1, 1),
                 &a, sizeof a);
    probes.push_back(std::move(p));
  }
  requireProbes(enc, probes);
}

Weight DraftModel::bf16(const std::string &name, uint32_t N, uint32_t K) {
  const auto &e = weights_.tensor(name, {N, K});
  auto t = std::make_unique<Tensor>();
  t->name = name;
  t->dims = {K, N};
  t->type = GgmlType::BF16;
  t->bytes = e.bytes;
  t->data = e.data;
  Weight w;
  w.t = t.get();
  w.K = K;
  w.N = N;
  w.rowBytes = uint64_t(w.K) * 2;
  w.expertBytes = w.rowBytes * w.N;
  if (e.offset % 4 == 0) {
    w.view = {file_.buffer, e.offset, file_.host + e.offset};
  } else {
    w.view = gpu_.alloc(e.bytes, name.c_str());
    std::memcpy(w.view.host, e.data, e.bytes);
  }
  tensors_.push_back(std::move(t));
  return w;
}

BufView DraftModel::f32(const std::string &name, const std::vector<uint64_t> &shape) {
  const auto &e = weights_.tensor(name, shape);
  BufView out = gpu_.alloc(e.bytes * 2, name.c_str());
  auto *dst = reinterpret_cast<float *>(out.host);
  for (uint64_t i = 0; i < e.bytes / 2; ++i) {
    uint16_t b;
    std::memcpy(&b, e.data + 2 * i, 2);
    dst[i] = bf16ToFloat(b);
  }
  return out;
}

DraftModel::DraftModel(Gpu &gpu, const Safetensors &weights, const GgufModel &target, bool fourBit)
    : gpu_(gpu), weights_(weights), fourBit_(fourBit), embedding_(target.tensor("token_embd.weight")),
      file_(gpu.wrap(weights.base(), weights.size())) {
  checkDraftKernels(gpu);
  const auto loadAf4 = [&](const std::string &name, uint32_t N, uint32_t K) -> Af4Mat {
    const auto &e = weights.tensor(name, {N, K});
    Af4Mat w;
    w.K = K;
    w.N = N;
    w.tile = gpu.alloc(uint64_t(N / 32u) * (K / 64u) * 1152u, (name + ".af4").c_str());
    const auto *src = reinterpret_cast<const uint16_t *>(e.data);
    uint8_t *dst = w.tile.host;
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      packAf4TileRow(src + n * K, K, uint32_t(n & 31u), dst, uint32_t(n >> 5));
    });
    return w;
  };
  const auto loadAf4Fused3 = [&](const std::string &n0, const std::string &n1, const std::string &n2) -> Af4Mat {
    constexpr uint32_t K = H, N0 = H, N1 = kKv, N = N0 + 2 * kKv;
    const auto &e0 = weights.tensor(n0, {N0, K});
    const auto &e1 = weights.tensor(n1, {N1, K});
    const auto &e2 = weights.tensor(n2, {kKv, K});
    Af4Mat w;
    w.K = K;
    w.N = N;
    w.tile = gpu.alloc(uint64_t(N / 32u) * (K / 64u) * 1152u, (n0 + ".qkv.af4").c_str());
    const auto *s0 = reinterpret_cast<const uint16_t *>(e0.data);
    const auto *s1 = reinterpret_cast<const uint16_t *>(e1.data);
    const auto *s2 = reinterpret_cast<const uint16_t *>(e2.data);
    uint8_t *dst = w.tile.host;
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      const uint16_t *row = n < N0 ? (s0 + n * K) : (n < N0 + N1 ? (s1 + (n - N0) * K) : (s2 + (n - N0 - N1) * K));
      packAf4TileRow(row, K, uint32_t(n & 31u), dst, uint32_t(n >> 5));
    });
    return w;
  };

  if (fourBit_) {
    ringKAllBf16_ = gpu.alloc(uint64_t(kLayers) * kWindow * kKv * 2, "draft ring K all bf16");
    ringVAllBf16_ = gpu.alloc(uint64_t(kLayers) * kWindow * kKv * 2, "draft ring V all bf16");
    kNormAll_ = gpu.alloc(uint64_t(kLayers) * 128u * 4, "draft k norm all");
    af4CtxKvAll_.K = H;
    af4CtxKvAll_.N = kLayers * 2 * kKv;
    af4CtxKvAll_.tile = gpu.alloc(uint64_t(af4CtxKvAll_.N / 32u) * (H / 64u) * 1152u, "draft ctx kv all af4");
  }
  for (uint32_t L = 0; L < kLayers; ++L) {
    const std::string b = "layers." + std::to_string(L) + ".";
    Layer l;
    if (fourBit_) {
      Af4Layer ql;
      ql.attnDyn = loadAf4(b + "attention_conv.kernel_projection.weight", kDyn, H);
      ql.qkv = loadAf4Fused3(b + "self_attn.q_proj.weight", b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight");
      const uint64_t kvByteOff = uint64_t(H / 32u) * (H / 64u) * 1152u;
      const uint64_t kvBytes = uint64_t((2 * kKv) / 32u) * (H / 64u) * 1152u;
      std::memcpy(af4CtxKvAll_.tile.host + uint64_t(L) * kvBytes, ql.qkv.tile.host + kvByteOff, kvBytes);
      ql.o = loadAf4(b + "self_attn.o_proj.weight", H, H);
      ql.mlpDyn = loadAf4(b + "mlp_conv.kernel_projection.weight", kDyn, H);
      ql.gate = loadAf4(b + "mlp.gate_proj.weight", kInter, H);
      ql.up = loadAf4(b + "mlp.up_proj.weight", kInter, H);
      ql.down = loadAf4(b + "mlp.down_proj.weight", H, kInter);
      const uint64_t ringLayerBytes = uint64_t(kWindow) * kKv * 2;
      ql.ringKBf16 = {ringKAllBf16_.buffer, ringKAllBf16_.offset + uint64_t(L) * ringLayerBytes,
                      ringKAllBf16_.host + uint64_t(L) * ringLayerBytes};
      ql.ringVBf16 = {ringVAllBf16_.buffer, ringVAllBf16_.offset + uint64_t(L) * ringLayerBytes,
                      ringVAllBf16_.host + uint64_t(L) * ringLayerBytes};
      af4Layers_.push_back(ql);
    } else {
      l.attnDyn = bf16(b + "attention_conv.kernel_projection.weight", kDyn, H);
      l.q = bf16(b + "self_attn.q_proj.weight", H, H);
      l.k = bf16(b + "self_attn.k_proj.weight", kKv, H);
      l.v = bf16(b + "self_attn.v_proj.weight", kKv, H);
      l.o = bf16(b + "self_attn.o_proj.weight", H, H);
      l.mlpDyn = bf16(b + "mlp_conv.kernel_projection.weight", kDyn, H);
      l.gate = bf16(b + "mlp.gate_proj.weight", kInter, H);
      l.up = bf16(b + "mlp.up_proj.weight", kInter, H);
      l.down = bf16(b + "mlp.down_proj.weight", H, kInter);
      l.ringK = gpu.alloc(uint64_t(kWindow) * kKv * 4, "draft ring K");
      l.ringV = gpu.alloc(uint64_t(kWindow) * kKv * 4, "draft ring V");
    }
    l.inNorm = f32(b + "input_layernorm.weight", {H});
    l.postNorm = f32(b + "post_attention_layernorm.weight", {H});
    l.qNorm = f32(b + "self_attn.q_norm.weight", {128});
    l.kNorm = f32(b + "self_attn.k_norm.weight", {128});
    if (fourBit_) std::memcpy(kNormAll_.host + uint64_t(L) * 128u * 4, l.kNorm.host, 128u * 4);
    l.attnBase = f32(b + "attention_conv.base_kernel", {2, 2, H});
    l.mlpBase = f32(b + "mlp_conv.base_kernel", {2, 2, H});
    layers_.push_back(l);
  }
  if (fourBit_) {
    af4Fc_ = loadAf4("fc.weight", H, kCaptureWidth);
    af4Sel_ = loadAf4("candidate_selector.hidden_projection.weight", kSel, H);
  } else {
    fc_ = bf16("fc.weight", H, kCaptureWidth);
    selector_ = bf16("candidate_selector.hidden_projection.weight", kSel, H);
  }
  hiddenNorm_ = f32("hidden_norm.weight", {H});
  finalNorm_ = f32("norm.weight", {H});
  const auto codebook = [&](const std::string &name) -> BufView {
    const auto &e = weights.tensor(name, {target.tensor("output.weight").dims[1], kSel});
    if (e.offset % 4) throw std::runtime_error(name + " is not 4-byte aligned");
    return {file_.buffer, e.offset, file_.host + e.offset};
  };
  predecessors_ = codebook("candidate_selector.predecessor_codebook");
  successors_ = codebook("candidate_selector.successor_codebook");

  // The draft's narrow copy of output.weight (target's output.weight is untouched).
  const Tensor &out = target.tensor("output.weight");
  const uint64_t rb = out.rowBytes(), V = out.dims[1];
  if (V - kNarrowHigh + kNarrowLow != kNarrow) throw std::runtime_error("unexpected vocabulary size");
  if (fourBit_) {
    const uint32_t K = uint32_t(out.dims[0]);
    const uint32_t colTiles = kNarrow / 32u, numBg = K / 32u;
    headM2d_ = gpu.alloc(uint64_t(colTiles) * numBg * 640u, "draft head af4g32 m2d");
    uint8_t *dst = headM2d_.host;
    dispatch_apply(kNarrow, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      const uint32_t srcRow = n < kNarrowLow ? uint32_t(n) : uint32_t(kNarrowHigh + (n - kNarrowLow));
      float rowF32[H];
      dequantizeRow(out, srcRow, rowF32);
      packAf4G32TileRowF32(rowF32, K, uint32_t(n & 31u), dst, uint32_t(n >> 5));
    });
  } else {
    auto head = std::make_unique<Tensor>(out);
    head->dims = {out.dims[0], kNarrow};
    head->bytes = rb * kNarrow;
    head_.t = head.get();
    head_.view = gpu.alloc(head->bytes, "draft head");
    std::memcpy(head_.view.host, out.data, rb * kNarrowLow);
    std::memcpy(head_.view.host + rb * kNarrowLow, out.data + rb * kNarrowHigh, rb * (V - kNarrowHigh));
    head->data = head_.view.host;
    head_.K = uint32_t(out.dims[0]);
    head_.N = kNarrow;
    head_.rowBytes = rb;
    head_.expertBytes = rb * kNarrow;
    tensors_.push_back(std::move(head));
  }

  invFreq_ = gpu.alloc(64 * 4, "draft inv freq");
  for (uint32_t i = 0; i < 64; ++i)
    reinterpret_cast<float *>(invFreq_.host)[i] = float(1.0 / std::pow(1e7, double(i) / 64.0));
  mask_.resize(H);
  dequantizeRow(embedding_, kMask, mask_.data());
  maskBf16_.resize(H);
  for (uint32_t i = 0; i < H; ++i) maskBf16_[i] = floatToBf16(mask_[i]);

  const auto rowsF32 = [&](uint32_t n, uint32_t width, const char *label) {
    return gpu.alloc(uint64_t(n) * width * 4, label);
  };
  const auto rowsBf16 = [&](uint32_t n, uint32_t width, const char *label) {
    return gpu.alloc(uint64_t(n) * width * 2, label);
  };

  if (fourBit_) {
    // 16-row BF16 scratch buffers for matmul2d(16, 32, 16) (rows 8..15 stay zeroed).
    bCap_ = rowsBf16(kMaxContextRows, kCaptureWidth, "b cap");
    bCtxF_ = rowsBf16(kMaxContextRows, H, "b ctx f");
    bCtxH_ = rowsBf16(kMaxContextRows, H, "b ctx h");
    bCtxKvAll_ = rowsBf16(kMaxContextRows, kLayers * 2 * kKv, "b ctx kv all");
    bHIn_ = rowsBf16(16, H, "b h in");
    auto *bHInHost = reinterpret_cast<uint16_t *>(bHIn_.host);
    for (uint32_t r = 1; r < kRows; ++r) std::memcpy(bHInHost + r * H, maskBf16_.data(), H * 2);
    bH_ = rowsBf16(16, H, "b h");
    bH1_ = rowsBf16(16, H, "b h1");
    bX_ = rowsBf16(16, H, "b x");
    bDyn_ = rowsBf16(16, kDyn, "b dyn");
    bC_ = rowsBf16(16, H, "b c");
    bQkv_ = rowsBf16(16, kQkv, "b qkv");
    bA_ = rowsBf16(16, H, "b a");
    bO_ = rowsBf16(16, H, "b o");
    bAct_ = rowsBf16(16, kInter, "b act");
    bM_ = rowsBf16(16, H, "b m");
    bNormed_ = rowsBf16(17, H, "b normed");
    topkTmpI256_ = rowsF32(kProposals * 256, kCandidates, "draft topk tmp256 ids");
    topkTmpV256_ = rowsF32(kProposals * 256, kCandidates, "draft topk tmp256 vals");
    aheadState_ = gpu.alloc(256, "draft ahead state");
  } else {
    ctxF_ = rowsF32(kMaxContextRows, H, "ctx f");
    ctxH_ = rowsF32(kMaxContextRows, H, "ctx h");
    ctxK_ = rowsF32(kMaxContextRows, kKv, "ctx k");
    ctxV_ = rowsF32(kMaxContextRows, kKv, "ctx v");
    hIn_ = rowsF32(kRows, H, "h in");
    auto *hInHost = reinterpret_cast<float *>(hIn_.host);
    for (uint32_t r = 1; r < kRows; ++r) std::memcpy(hInHost + r * H, mask_.data(), H * 4);
    h_ = rowsF32(kRows, H, "h");
    h1_ = rowsF32(kRows, H, "h1");
    x_ = rowsF32(kRows, H, "x");
    dyn_ = rowsF32(kRows, kDyn, "dyn");
    c_ = rowsF32(kRows, H, "c");
    q_ = rowsF32(kRows, H, "q");
    k_ = rowsF32(kRows, kKv, "k");
    v_ = rowsF32(kRows, kKv, "v");
    a_ = rowsF32(kRows, H, "a");
    o_ = rowsF32(kRows, H, "o");
    gate_ = rowsF32(kRows, kInter, "gate");
    up_ = rowsF32(kRows, kInter, "up");
    act_ = rowsF32(kRows, kInter, "act");
    m_ = rowsF32(kRows, H, "m");
    normed_ = rowsF32(kProposals, H, "normed");
    topkTmpI_ = rowsF32(kProposals * 32, kCandidates, "draft topk tmp ids");
    topkTmpV_ = rowsF32(kProposals * 32, kCandidates, "draft topk tmp vals");
  }
  logits_ = rowsF32(kProposals, kNarrow, "draft logits");
  ids_ = rowsF32(kProposals, kCandidates, "draft ids");
  vals_ = rowsF32(kProposals, kCandidates, "draft vals");
  sel_ = rowsF32(kProposals, kSel, "selector");
  edges_ = rowsF32(kProposals, kCandidates * kCandidates, "edges");
}

void DraftModel::addContext(Encoder &enc, BufView captures, uint32_t rows) {
  if (!rows || rows > kMaxContextRows) throw std::runtime_error("draft context rows out of range");
  if (!fourBit_) {
    enc.matmul(fc_, captures, ctxF_, rows, kCaptureWidth, H, false);
    rms(enc, ctxF_, hiddenNorm_, ctxH_, rows, H);
    for (Layer &l : layers_) {
      enc.matmul(l.k, ctxH_, ctxK_, rows, H, kKv, false);
      enc.matmul(l.v, ctxH_, ctxV_, rows, H, kKv, false);
      prepare(enc, ctxK_, l.kNorm, invFreq_, rows, 2, kKv, length_);
      const DraftRingArgs a{rows, length_};
      enc.dispatchThreads("draft_ring_store", {ctxK_, ctxV_, l.ringK, l.ringV}, MTLSizeMake(rows * kKv, 1, 1),
                          MTLSizeMake(256, 1, 1), &a, sizeof a);
    }
    length_ += rows;
    return;
  }
  const uint32_t n4 = (rows * kCaptureWidth) >> 2;
  enc.dispatchThreads("draft_cap_to_bf16", {captures, bCap_}, MTLSizeMake(n4, 1, 1), MTLSizeMake(256, 1, 1), &n4,
                      sizeof n4);
  const auto matAf4 = [&](BufView w, uint32_t K, uint32_t N, BufView x, BufView y, uint32_t r, uint32_t xStr,
                          uint32_t yStr) {
    const DraftM2dArgsHost a{K, N, r, xStr, yStr};
    const char *k = r <= 8u ? "draft_m2d_af4_sg8_r8" : "draft_m2d_af4_sg8_r16";
    enc.dispatch(k, {w, x, y}, MTLSizeMake(N / 32u, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
  };
  matAf4(af4Fc_.tile, kCaptureWidth, H, bCap_, bCtxF_, rows, kCaptureWidth, H);
  rmsBf16(enc, bCtxF_, hiddenNorm_, bCtxH_, rows, H);
  matAf4(af4CtxKvAll_.tile, H, af4CtxKvAll_.N, bCtxH_, bCtxKvAll_, rows, H, af4CtxKvAll_.N);
  const DraftRingArgs ra{rows, length_};
  enc.dispatch("draft_bf16_ctx_kv_store_all5", {bCtxKvAll_, kNormAll_, invFreq_, ringKAllBf16_, ringVAllBf16_},
               MTLSizeMake(rows, kLayers * 2, 1), MTLSizeMake(64, 1, 1), &ra, sizeof ra);
  length_ += rows;
}

void DraftModel::propose(Encoder &enc, uint32_t anchor) {
  const uint32_t pos = length_, R = kRows, P = kProposals;
  if (!fourBit_) {
    auto *in = reinterpret_cast<float *>(hIn_.host);
    dequantizeRow(embedding_, anchor, in);
    for (uint32_t L = 0; L < kLayers; ++L) {
      const Layer &l = layers_[L];
      const BufView h = L ? h_ : hIn_;
      if (L == 0) rms(enc, h, l.inNorm, x_, R, H);
      enc.matmul(l.attnDyn, x_, dyn_, R, H, kDyn, false);
      conv(enc, x_, dyn_, l.attnBase, {}, c_, R, 0);
      enc.matmul(l.q, c_, q_, R, H, H, false);
      enc.matmul(l.k, c_, k_, R, H, kKv, false);
      enc.matmul(l.v, c_, v_, R, H, kKv, false);
      prepareQk(enc, q_, l.qNorm, k_, l.kNorm, invFreq_, R, pos);
      const DraftAttnArgs aa{pos, R};
      enc.dispatch("draft_attention_exp2", {q_, k_, v_, l.ringK, l.ringV, a_}, MTLSizeMake(R, 4, 1),
                   MTLSizeMake(256, 1, 1), &aa, sizeof aa);
      enc.matmul(l.o, a_, o_, R, H, H, false);
      conv1Rms(enc, o_, dyn_, l.attnBase, h, l.postNorm, h1_, x_, R);
      enc.matmul(l.mlpDyn, x_, dyn_, R, H, kDyn, false);
      conv(enc, x_, dyn_, l.mlpBase, {}, c_, R, 0);
      enc.matmul(l.gate, c_, gate_, R, H, kInter, false);
      enc.matmul(l.up, c_, up_, R, H, kInter, false);
      const uint32_t n = R * kInter;
      enc.dispatchThreads("silu_mul", {gate_, up_, act_}, MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1), &n, sizeof n);
      enc.matmul(l.down, act_, m_, R, kInter, H, false);
      if (L + 1 < kLayers)
        conv1Rms(enc, m_, dyn_, l.mlpBase, h1_, layers_[L + 1].inNorm, h_, x_, R);
      else
        conv(enc, m_, dyn_, l.mlpBase, h1_, h_, R, 1);
    }
    rms(enc, at(h_, H), finalNorm_, normed_, P, H);
    enc.matmul(head_, normed_, logits_, P, H, kNarrow, false);
    const TopkArgs ta{kNarrow, kNarrowLow, kNarrowHigh - kNarrowLow};
    enc.dispatch("draft_topk16_split_fast", {logits_, topkTmpI_, topkTmpV_}, MTLSizeMake(32, P, 1),
                 MTLSizeMake(256, 1, 1), &ta, sizeof ta);
    enc.dispatch("topk16_merge", {topkTmpI_, topkTmpV_, ids_, vals_}, MTLSizeMake(P, 1, 1), MTLSizeMake(32, 1, 1),
                 nullptr, 0);
    enc.matmul(selector_, normed_, sel_, P, H, kSel, false);
    enc.dispatchThreads("draft_edges", {ids_, sel_, predecessors_, successors_, edges_}, MTLSizeMake(16, 16, P),
                        MTLSizeMake(16, 16, 1), &anchor, sizeof anchor);
    return;
  }

  float embTmp[H];
  dequantizeRow(embedding_, anchor, embTmp);
  auto *bIn = reinterpret_cast<uint16_t *>(bHIn_.host);
  for (uint32_t i = 0; i < H; ++i) bIn[i] = floatToBf16(embTmp[i]);

  const auto matAf4 = [&](const Af4Mat &w, BufView x, BufView y, uint32_t r, uint32_t xStr, uint32_t yStr, uint32_t) {
    const DraftM2dArgsHost a{w.K, w.N, r, xStr, yStr};
    enc.dispatch("draft_m2d_af4_sg8_r8", {w.tile, x, y}, MTLSizeMake(w.N / 32u, 1, 1), MTLSizeMake(256, 1, 1), &a,
                 sizeof a);
  };

  for (uint32_t L = 0; L < kLayers; ++L) {
    const Layer &l = layers_[L];
    const Af4Layer &ql = af4Layers_[L];
    const BufView h = L ? bH_ : bHIn_;
    if (L == 0) rmsBf16(enc, h, l.inNorm, bX_, R, H);
    matAf4(ql.attnDyn, bX_, bDyn_, R, H, kDyn, 8u);
    convBf16(enc, bX_, bDyn_, l.attnBase, {}, bC_, R, 0);
    matAf4(ql.qkv, bC_, bQkv_, R, H, kQkv, 8u);
    enc.dispatch("draft_bf16_qk_prepare", {bQkv_, l.qNorm, l.kNorm, invFreq_}, MTLSizeMake(R, 18, 1),
                 MTLSizeMake(64, 1, 1), &pos, sizeof pos);
    const DraftAttnArgs aa{pos, R};
    enc.dispatch("draft_bf16_attention", {bQkv_, ql.ringKBf16, ql.ringVBf16, bA_}, MTLSizeMake(R, 4, 1),
                 MTLSizeMake(256, 1, 1), &aa, sizeof aa);
    matAf4(ql.o, bA_, bO_, R, H, H, 8u);
    conv1RmsBf16(enc, bO_, bDyn_, l.attnBase, h, l.postNorm, bH1_, bX_, R);
    matAf4(ql.mlpDyn, bX_, bDyn_, R, H, kDyn, 8u);
    convBf16(enc, bX_, bDyn_, l.mlpBase, {}, bC_, R, 0);
    {
      const DraftM2dArgsHost a{H, kInter, R, H, kInter};
      enc.dispatch("draft_m2d_af4_gate_up_silu_sg8_r8", {ql.gate.tile, ql.up.tile, bC_, bAct_},
                   MTLSizeMake(kInter / 32u, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
    }
    matAf4(ql.down, bAct_, bM_, R, kInter, H, 8u);
    if (L + 1 < kLayers)
      conv1RmsBf16(enc, bM_, bDyn_, l.mlpBase, bH1_, layers_[L + 1].inNorm, bH_, bX_, R);
    else
      conv1RmsBf16(enc, bM_, bDyn_, l.mlpBase, bH1_, finalNorm_, bH_, bNormed_, R);
  }

  const BufView normedProp = atBf16(bNormed_, H);
  {
    const DraftM2dArgsHost a{H, kNarrow, P, H, kNarrow};
    enc.dispatch("draft_m2d_af4g32_f32_sg8_r8", {headM2d_, normedProp, logits_}, MTLSizeMake(kNarrow / 32u, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
  }
  const TopkArgs ta{kNarrow, kNarrowLow, kNarrowHigh - kNarrowLow};
  enc.dispatch("draft_topk16_split256", {logits_, topkTmpI256_, topkTmpV256_}, MTLSizeMake(256, P, 1),
               MTLSizeMake(96, 1, 1), &ta, sizeof ta);
  enc.dispatch("draft_topk16_merge256", {topkTmpI256_, topkTmpV256_, ids_, vals_}, MTLSizeMake(P, 1, 1),
               MTLSizeMake(256, 1, 1), nullptr, 0);
  {
    const DraftM2dArgsHost a{H, kSel, P, H, kSel};
    enc.dispatch("draft_m2d_af4_f32_sg8_r8", {af4Sel_.tile, normedProp, sel_}, MTLSizeMake(kSel / 32u, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
  }
  enc.dispatchThreads("draft_edges", {ids_, sel_, predecessors_, successors_, edges_}, MTLSizeMake(16, 16, P),
                      MTLSizeMake(16, 16, 1), &anchor, sizeof anchor);
}

void DraftModel::proposeAhead(Encoder &enc, BufView argmax, BufView captures, BufView embeddingView,
                              const uint32_t *tokens, const int32_t *parents, uint32_t treeRows, uint32_t maxAccept) {
  if (!canRunAhead()) throw std::runtime_error("proposeAhead requires four-bit BF16 draft");
  if (!treeRows || treeRows > kMaxContextRows) throw std::runtime_error("proposeAhead treeRows out of range");

  struct DraftAheadTreeHost {
    uint32_t rows, oldPos, vocab, maxAccept;
    uint32_t tokens[16];
    int32_t parents[16];
  };
  DraftAheadTreeHost tree{};
  tree.rows = treeRows;
  tree.oldPos = length_;
  tree.vocab = Engine::kVocab;
  tree.maxAccept = (maxAccept > 0 && maxAccept < treeRows) ? maxAccept : treeRows;
  std::memcpy(tree.tokens, tokens, treeRows * sizeof(uint32_t));
  std::memcpy(tree.parents, parents, treeRows * sizeof(int32_t));

  // 1. Walk argmax vs verify tree and embed nextAnchor into bHIn_[0].
  enc.dispatch("draft_ahead_accept_embed", {argmax, embeddingView, aheadState_, bHIn_}, MTLSizeMake(1, 1, 1),
               MTLSizeMake(512, 1, 1), &tree, sizeof tree);

  // 2. Gather accepted capture rows into BF16 bCap_.
  enc.dispatchThreads("draft_ahead_gather_cap", {captures, aheadState_, bCap_},
                      MTLSizeMake(kCaptureWidth / 4u, treeRows, 1), MTLSizeMake(256, 1, 1));

  // 3. Dynamic-count context projection and ring K/V update.
  const char *ctxMatKernel = treeRows <= 8u ? "draft_m2d_af4_ahead_sg8_r8" : "draft_m2d_af4_ahead_sg8_r16";
  {
    const DraftM2dArgsHost a{kCaptureWidth, H, treeRows, kCaptureWidth, H};
    enc.dispatch(ctxMatKernel, {af4Fc_.tile, bCap_, bCtxF_, aheadState_}, MTLSizeMake(H / 32u, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
  }
  {
    const RmsArgs ra{H, kEps};
    enc.dispatch("draft_bf16_rms_ahead", {bCtxF_, hiddenNorm_, bCtxH_, aheadState_}, MTLSizeMake(treeRows, 1, 1),
                 MTLSizeMake(256, 1, 1), &ra, sizeof ra);
  }
  {
    const DraftM2dArgsHost a{H, af4CtxKvAll_.N, treeRows, H, af4CtxKvAll_.N};
    enc.dispatch(ctxMatKernel, {af4CtxKvAll_.tile, bCtxH_, bCtxKvAll_, aheadState_},
                 MTLSizeMake(af4CtxKvAll_.N / 32u, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.dispatch("draft_bf16_ctx_kv_store_all5_ahead",
                 {bCtxKvAll_, kNormAll_, invFreq_, ringKAllBf16_, ringVAllBf16_, aheadState_},
                 MTLSizeMake(treeRows, kLayers * 2, 1), MTLSizeMake(64, 1, 1));
  }

  // 4. Draft 5 transformer layers + head + topk16 + selector + edges (using aheadState_->nextPos / nextAnchor).
  const uint32_t R = kRows, P = kProposals;
  const auto matAf4 = [&](const Af4Mat &w, BufView x, BufView y, uint32_t r, uint32_t xStr, uint32_t yStr) {
    const DraftM2dArgsHost a{w.K, w.N, r, xStr, yStr};
    enc.dispatch("draft_m2d_af4_sg8_r8", {w.tile, x, y}, MTLSizeMake(w.N / 32u, 1, 1), MTLSizeMake(256, 1, 1), &a,
                 sizeof a);
  };
  for (uint32_t L = 0; L < kLayers; ++L) {
    const Layer &l = layers_[L];
    const Af4Layer &ql = af4Layers_[L];
    const BufView h = L ? bH_ : bHIn_;
    if (L == 0) rmsBf16(enc, h, l.inNorm, bX_, R, H);
    matAf4(ql.attnDyn, bX_, bDyn_, R, H, kDyn);
    convBf16(enc, bX_, bDyn_, l.attnBase, {}, bC_, R, 0);
    matAf4(ql.qkv, bC_, bQkv_, R, H, kQkv);
    enc.dispatch("draft_bf16_qk_prepare_ahead", {bQkv_, l.qNorm, l.kNorm, invFreq_, aheadState_}, MTLSizeMake(R, 18, 1),
                 MTLSizeMake(64, 1, 1));
    enc.dispatch("draft_bf16_attention_ahead", {bQkv_, ql.ringKBf16, ql.ringVBf16, bA_, aheadState_},
                 MTLSizeMake(R, 4, 1), MTLSizeMake(256, 1, 1));
    matAf4(ql.o, bA_, bO_, R, H, H);
    conv1RmsBf16(enc, bO_, bDyn_, l.attnBase, h, l.postNorm, bH1_, bX_, R);
    matAf4(ql.mlpDyn, bX_, bDyn_, R, H, kDyn);
    convBf16(enc, bX_, bDyn_, l.mlpBase, {}, bC_, R, 0);
    {
      const DraftM2dArgsHost a{H, kInter, R, H, kInter};
      enc.dispatch("draft_m2d_af4_gate_up_silu_sg8_r8", {ql.gate.tile, ql.up.tile, bC_, bAct_},
                   MTLSizeMake(kInter / 32u, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
    }
    matAf4(ql.down, bAct_, bM_, R, kInter, H);
    if (L + 1 < kLayers)
      conv1RmsBf16(enc, bM_, bDyn_, l.mlpBase, bH1_, layers_[L + 1].inNorm, bH_, bX_, R);
    else
      conv1RmsBf16(enc, bM_, bDyn_, l.mlpBase, bH1_, finalNorm_, bH_, bNormed_, R);
  }

  const BufView normedProp = atBf16(bNormed_, H);
  {
    const DraftM2dArgsHost a{H, kNarrow, P, H, kNarrow};
    enc.dispatch("draft_m2d_af4g32_f32_sg8_r8", {headM2d_, normedProp, logits_}, MTLSizeMake(kNarrow / 32u, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
  }
  const TopkArgs ta{kNarrow, kNarrowLow, kNarrowHigh - kNarrowLow};
  enc.dispatch("draft_topk16_split256", {logits_, topkTmpI256_, topkTmpV256_}, MTLSizeMake(256, P, 1),
               MTLSizeMake(96, 1, 1), &ta, sizeof ta);
  enc.dispatch("draft_topk16_merge256", {topkTmpI256_, topkTmpV256_, ids_, vals_}, MTLSizeMake(P, 1, 1),
               MTLSizeMake(256, 1, 1), nullptr, 0);
  {
    const DraftM2dArgsHost a{H, kSel, P, H, kSel};
    enc.dispatch("draft_m2d_af4_f32_sg8_r8", {af4Sel_.tile, normedProp, sel_}, MTLSizeMake(kSel / 32u, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
  }
  enc.dispatchThreads("draft_edges_ahead", {ids_, sel_, predecessors_, successors_, edges_, aheadState_},
                      MTLSizeMake(16, 16, P), MTLSizeMake(16, 16, 1));
}

void DraftModel::saveSnapshot(Snapshot &snap) const {
  std::vector<BufView> srcs;
  if (fourBit_) {
    srcs.push_back(ringKAllBf16_);
    srcs.push_back(ringVAllBf16_);
  } else {
    for (const Layer &l : layers_) {
      srcs.push_back(l.ringK);
      srcs.push_back(l.ringV);
    }
  }
  if (snap.rings.size() != srcs.size()) {
    snap.rings.clear();
    snap.rings.reserve(srcs.size());
    for (const BufView &src : srcs) {
      const uint64_t len = [(id<MTLBuffer>)src.buffer length] - src.offset;
      snap.rings.push_back(gpu_.allocScratch(len, "draft-snap"));
    }
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu_.queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (size_t i = 0; i < srcs.size(); ++i) {
      id<MTLBuffer> sb = (id<MTLBuffer>)srcs[i].buffer;
      id<MTLBuffer> db = (id<MTLBuffer>)snap.rings[i].buffer;
      const NSUInteger n = sb.length - srcs[i].offset;
      [blit copyFromBuffer:sb sourceOffset:srcs[i].offset toBuffer:db destinationOffset:snap.rings[i].offset size:n];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);
  }
  snap.length = length_;
}

void DraftModel::restoreSnapshot(const Snapshot &snap) {
  std::vector<BufView> dsts;
  if (fourBit_) {
    dsts.push_back(ringKAllBf16_);
    dsts.push_back(ringVAllBf16_);
  } else {
    for (Layer &l : layers_) {
      dsts.push_back(l.ringK);
      dsts.push_back(l.ringV);
    }
  }
  if (snap.rings.size() != dsts.size()) throw std::runtime_error("draft restoreSnapshot: size mismatch");
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu_.queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (size_t i = 0; i < dsts.size(); ++i) {
      id<MTLBuffer> sb = (id<MTLBuffer>)snap.rings[i].buffer;
      id<MTLBuffer> db = (id<MTLBuffer>)dsts[i].buffer;
      const NSUInteger n = db.length - dsts[i].offset;
      [blit copyFromBuffer:sb sourceOffset:snap.rings[i].offset toBuffer:db destinationOffset:dsts[i].offset size:n];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);
  }
  length_ = snap.length;
}

DraftModel::Lattice DraftModel::lattice() const {
  Lattice out;
  std::memcpy(out.ids, ids_.host, sizeof out.ids);
  std::memcpy(out.logits, vals_.host, sizeof out.logits);
  std::memcpy(out.edges, edges_.host, sizeof out.edges);
  return out;
}

} // namespace q4e
