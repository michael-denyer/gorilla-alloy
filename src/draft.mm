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
#include <numeric>
#include <stdexcept>
#include <utility>

namespace q4e {

namespace {
constexpr uint32_t H = 2048, kDyn = 512, kInter = 6144, kSel = 256;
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

inline BufView atBf16(BufView v, uint64_t elems, uint64_t count = 0) {
  return count ? v.slice(elems * 2, count * 2) : v.slice(elems * 2);
}

void rmsBf16(Encoder &enc, BufView x, BufView w, BufView out, uint32_t rows, uint32_t width) {
  const RmsArgs a{width, kEps};
  enc.dispatch("draft_bf16_rms", {x, w, out}, MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
}

void m2d(Encoder &enc, const char *kernel, std::initializer_list<BufView> buffers, uint32_t K, uint32_t N,
         uint32_t rows, uint32_t sg = 8) {
  const DraftM2dArgs a{K, N, rows, K, N};
  enc.dispatch(kernel, buffers, MTLSizeMake(N / 32u, 1, 1), MTLSizeMake(sg * 32u, 1, 1), &a, sizeof a);
}

void m2dAf4(Encoder &enc, bool f32, uint32_t sg, std::initializer_list<BufView> buffers, uint32_t K, uint32_t N,
            uint32_t rows) {
  const std::string kernel = std::string(f32 ? "draft_m2d_af4_f32_sg" : "draft_m2d_af4_sg") + std::to_string(sg) +
                             (rows <= 8u ? "_r8" : "_r16");
  m2d(enc, kernel.c_str(), buffers, K, N, rows, sg);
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
} // namespace

// draft_m2d for 8 and 16 rows (sg8/sg16 bf16 and sg16 f32). Every 64-weight group holds the codes 0 and 15, so the
// packing's step is 1/16 and each weight, (code - 8) / 16, is exact. K=2048 gives 32 weight groups so all 16
// simdgroups in sg16 do work.
void checkDraftKernels(Gpu &gpu) {
  constexpr uint32_t K = 2048, N = 64;
  ProbeRng rng;
  std::vector<float> w(N * K);
  for (uint32_t i = 0; i < N * K; ++i) w[i] = float(i % 64 < 2 ? (i % 64) * 15 : rng.in(0, 15)) / 16.0f - 0.5f;
  const BufView tile = probeBuffer(gpu, uint64_t(N / 32) * (K / 64) * 1152);
  for (uint32_t n = 0; n < N; ++n) packAf4TileRowF32(&w[n * K], K, n & 31u, tile.host, n >> 5);
  std::vector<float> x8(8 * K), x16(16 * K);
  for (float &v : x8) v = rng.eighth();
  for (float &v : x16) v = rng.eighth();
  const BufView bx8 = bf16ProbeBuffer(gpu, x8), bx16 = bf16ProbeBuffer(gpu, x16);
  auto ref = [&](const std::vector<float> &x, uint32_t rows, bool bf16) {
    std::vector<float> out(rows * N);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        double s = 0;
        for (uint32_t k = 0; k < K; ++k) s += double(x[r * K + k]) * w[n * K + k];
        out[r * N + n] = bf16 ? roundBf16(float(s)) : float(s);
      }
    return out;
  };
  Encoder enc(gpu);
  std::vector<KernelProbe> probes;
  struct Case {
    const char *name;
    uint32_t rows, sg;
    bool bf16;
  };
  for (const Case c : {Case{"draft_m2d_af4_sg8_r8", 8, 8, true}, Case{"draft_m2d_af4_sg16_r8", 8, 16, true},
                       Case{"draft_m2d_af4_f32_sg16_r8", 8, 16, false}, Case{"draft_m2d_af4_sg8_r16", 16, 8, true}}) {
    KernelProbe p{c.name, probeBuffer(gpu, uint64_t(c.rows) * N * (c.bf16 ? 2 : 4)), c.bf16,
                  ref(c.rows <= 8 ? x8 : x16, c.rows, c.bf16), 1e-3};
    m2dAf4(enc, !c.bf16, c.sg, {tile, c.rows <= 8 ? bx8 : bx16, p.out}, K, N, c.rows);
    probes.push_back(std::move(p));
  }
  requireProbes(enc, probes);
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

DraftModel::DraftModel(Gpu &gpu, const Safetensors &weights, const GgufModel &target, BufView embedding)
    : gpu_(gpu), weights_(weights), cfg_(loadDraftConfig(weights.path(), Engine::kLayers, Engine::kVocab)),
      embedding_(embedding) {
  checkDraftKernels(gpu);
  if (cfg_.headDim != 128u && cfg_.headDim != 256u)
    throw std::runtime_error("unsupported draft head_dim: " + std::to_string(cfg_.headDim));
  qDim_ = 16u * cfg_.headDim;
  kvDim_ = 2u * cfg_.headDim;
  qkvDim_ = qDim_ + 2u * kvDim_;
  const uint64_t ringBytes = uint64_t(kLayers) * kWindow * kvDim_ * 2u;

  const auto loadAf4 = [&](const std::string &name, uint32_t N, uint32_t K) -> Af4Mat {
    const auto &e = weights.tensor(name, {N, K});
    Af4Mat w;
    w.K = K;
    w.N = N;
    w.tile = gpu.allocScratch(uint64_t(N / 32u) * (K / 64u) * 1152u, (name + ".af4").c_str());
    const auto *src = reinterpret_cast<const uint16_t *>(e.data);
    uint8_t *dst = w.tile.host;
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      packAf4TileRow(src + n * K, K, uint32_t(n & 31u), dst, uint32_t(n >> 5));
    });
    return w;
  };
  const auto loadAf4Fused3 = [&](const std::string &n0, const std::string &n1, const std::string &n2) -> Af4Mat {
    const uint32_t K = H, N0 = qDim_, N1 = kvDim_, N = qkvDim_;
    const auto &e0 = weights.tensor(n0, {N0, K});
    const auto &e1 = weights.tensor(n1, {N1, K});
    const auto &e2 = weights.tensor(n2, {N1, K});
    Af4Mat w;
    w.K = K;
    w.N = N;
    w.tile = gpu.allocScratch(uint64_t(N / 32u) * (K / 64u) * 1152u, (n0 + ".qkv.af4").c_str());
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

  ringKAll_ = gpu.alloc(ringBytes, "draft ring K");
  ringVAll_ = gpu.alloc(ringBytes, "draft ring V");
  kNormAll_ = gpu.alloc(uint64_t(kLayers) * cfg_.headDim * 4u, "draft k norm all");
  af4CtxKvAll_.K = H;
  af4CtxKvAll_.N = kLayers * 2u * kvDim_;
  af4CtxKvAll_.tile = gpu.allocScratch(uint64_t(af4CtxKvAll_.N / 32u) * (H / 64u) * 1152u, "draft ctx kv all af4");
  for (uint32_t L = 0; L < kLayers; ++L) {
    const std::string b = "layers." + std::to_string(L) + ".";
    Layer l;
    l.attnDyn = loadAf4(b + "attention_conv.kernel_projection.weight", kDyn, H);
    l.qkv = loadAf4Fused3(b + "self_attn.q_proj.weight", b + "self_attn.k_proj.weight", b + "self_attn.v_proj.weight");
    const uint64_t kvByteOff = uint64_t(qDim_ / 32u) * (H / 64u) * 1152u;
    const uint64_t kvBytes = uint64_t((2u * kvDim_) / 32u) * (H / 64u) * 1152u;
    std::memcpy(af4CtxKvAll_.tile.host + uint64_t(L) * kvBytes, l.qkv.tile.host + kvByteOff, kvBytes);
    l.o = loadAf4(b + "self_attn.o_proj.weight", H, qDim_);
    l.mlpDyn = loadAf4(b + "mlp_conv.kernel_projection.weight", kDyn, H);
    l.gate = loadAf4(b + "mlp.gate_proj.weight", kInter, H);
    l.up = loadAf4(b + "mlp.up_proj.weight", kInter, H);
    l.down = loadAf4(b + "mlp.down_proj.weight", H, kInter);
    l.ringK = atBf16(ringKAll_, uint64_t(L) * kWindow * kvDim_, uint64_t(kWindow) * kvDim_);
    l.ringV = atBf16(ringVAll_, uint64_t(L) * kWindow * kvDim_, uint64_t(kWindow) * kvDim_);
    l.inNorm = f32(b + "input_layernorm.weight", {H});
    l.postNorm = f32(b + "post_attention_layernorm.weight", {H});
    l.qNorm = f32(b + "self_attn.q_norm.weight", {cfg_.headDim});
    l.kNorm = f32(b + "self_attn.k_norm.weight", {cfg_.headDim});
    std::memcpy(kNormAll_.host + uint64_t(L) * cfg_.headDim * 4u, l.kNorm.host, cfg_.headDim * 4u);
    l.attnBase = f32(b + "attention_conv.base_kernel", {2, 2, H});
    l.mlpBase = f32(b + "mlp_conv.base_kernel", {2, 2, H});
    layers_.push_back(l);
  }
  af4Fc_ = loadAf4("fc.weight", H, kCaptureWidth);
  af4Sel_ = loadAf4("candidate_selector.hidden_projection.weight", kSel, H);
  hiddenNorm_ = f32("hidden_norm.weight", {H});
  finalNorm_ = f32("norm.weight", {H});
  const auto codebook = [&](const std::string &name) -> BufView {
    const auto &e = weights.tensor(name, {target.tensor("output.weight").dims[1], kSel});
    if (e.offset % 4) throw std::runtime_error(name + " is not 4-byte aligned");
    return gpu.view(e.data, e.bytes, name.c_str());
  };
  predecessors_ = codebook("candidate_selector.predecessor_codebook");
  successors_ = codebook("candidate_selector.successor_codebook");

  // The draft's narrow copy of output.weight (target's output.weight is untouched).
  const Tensor &out = target.tensor("output.weight");
  if (out.dims[1] - kNarrowHigh + kNarrowLow != kNarrow) throw std::runtime_error("unexpected vocabulary size");
  const uint32_t K = uint32_t(out.dims[0]);
  const uint32_t colTiles = kNarrow / 32u, numBg = K / 32u;
  headM2d_ = gpu.allocScratch(uint64_t(colTiles) * numBg * 640u, "draft head af4g32 m2d");
  uint8_t *dst = headM2d_.host;
  dispatch_apply(kNarrow, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
    const uint32_t srcRow = n < kNarrowLow ? uint32_t(n) : uint32_t(kNarrowHigh + (n - kNarrowLow));
    float rowF32[H];
    dequantizeRow(out, srcRow, rowF32);
    packAf4G32TileRowF32(rowF32, K, uint32_t(n & 31u), dst, uint32_t(n >> 5));
  });

  const uint32_t halfDim = cfg_.headDim / 2u;
  invFreq_ = gpu.alloc(uint64_t(halfDim) * 4u, "draft inv freq");
  for (uint32_t i = 0; i < halfDim; ++i)
    reinterpret_cast<float *>(invFreq_.host)[i] = float(1.0 / std::pow(1e7, double(i) / double(halfDim)));

  const auto rowsF32 = [&](uint32_t n, uint32_t width, const char *label) {
    return gpu.alloc(uint64_t(n) * width * 4, label);
  };
  const auto rowsBf16 = [&](uint32_t n, uint32_t width, const char *label) {
    return gpu.alloc(uint64_t(n) * width * 2, label);
  };

  // 16-row BF16 scratch buffers for matmul2d(16, 32, 16) (rows 8..15 stay zeroed).
  bCap_ = rowsBf16(kMaxContextRows, kCaptureWidth, "b cap");
  bCtxF_ = rowsBf16(kMaxContextRows, H, "b ctx f");
  bCtxH_ = rowsBf16(kMaxContextRows, H, "b ctx h");
  bCtxKvAll_ = rowsBf16(kMaxContextRows, kLayers * 2u * kvDim_, "b ctx kv all");
  bHIn_ = rowsBf16(16, H, "b h in");
  float mask[H];
  dequantizeRow(target.tensor("token_embd.weight"), cfg_.maskTokenId, mask);
  for (uint32_t i = H; i < kRows * H; ++i) reinterpret_cast<uint16_t *>(bHIn_.host)[i] = floatToBf16(mask[i % H]);
  bH_ = rowsBf16(16, H, "b h");
  bH1_ = rowsBf16(16, H, "b h1");
  bX_ = rowsBf16(16, H, "b x");
  bDyn_ = rowsBf16(16, kDyn, "b dyn");
  bC_ = rowsBf16(16, H, "b c");
  bQkv_ = rowsBf16(16, qkvDim_, "b qkv");
  bA_ = rowsBf16(16, qDim_, "b a");
  bO_ = rowsBf16(16, H, "b o");
  bAct_ = rowsBf16(16, kInter, "b act");
  bM_ = rowsBf16(16, H, "b m");
  bNormed_ = rowsBf16(17, H, "b normed");
  topkTmpI256_ = rowsF32(kProposals * 256, kCandidates, "draft topk tmp256 ids");
  topkTmpV256_ = rowsF32(kProposals * 256, kCandidates, "draft topk tmp256 vals");
  if (cfg_.headDim == 256u && cfg_.nonCausalBlock)
    attnPart_ = gpu.allocScratch(uint64_t(kRows) * 16u * 10u * (2u + 256u) * 4u, "draft attn part");
  start_ = gpu.alloc(sizeof(DraftStart), "draft start");
  logits_ = rowsF32(kProposals, kNarrow, "draft logits");
  ids_ = rowsF32(kProposals, kCandidates, "draft ids");
  vals_ = rowsF32(kProposals, kCandidates, "draft vals");
  sel_ = rowsF32(kProposals, kSel, "selector");
  edges_ = rowsF32(kProposals, kCandidates * kCandidates, "edges");
}

void DraftModel::dispatchFrom(Encoder &enc, const DraftStart *known, const char *kernel,
                              std::initializer_list<BufView> buffers, MTLSize grid, MTLSize group) const {
  if (known)
    enc.dispatch(kernel, buffers, grid, group, known, sizeof *known);
  else
    enc.dispatch(kernel, buffers, grid, group, start_);
}

// Adds the start's captures to the context. `rows` is at least their number; the rows past them are computed and
// not stored.
void DraftModel::encodeContext(Encoder &enc, const DraftStart *known, BufView captures, uint32_t rows) const {
  const char *kernel = rows <= 8u ? "draft_m2d_af4_sg8_r8" : "draft_m2d_af4_sg8_r16";
  dispatchFrom(enc, known, "draft_gather", {captures, bCap_}, MTLSizeMake(kCaptureWidth / 4u / 256u, rows, 1),
               MTLSizeMake(256, 1, 1));
  m2d(enc, kernel, {af4Fc_.tile, bCap_, bCtxF_}, af4Fc_.K, af4Fc_.N, rows);
  rmsBf16(enc, bCtxF_, hiddenNorm_, bCtxH_, rows, H);
  m2d(enc, kernel, {af4CtxKvAll_.tile, bCtxH_, bCtxKvAll_}, af4CtxKvAll_.K, af4CtxKvAll_.N, rows);
  const char *kvKernel = cfg_.headDim == 256u ? "draft_bf16_ctx_kv_store_all5_d256" : "draft_bf16_ctx_kv_store_all5";
  dispatchFrom(enc, known, kvKernel, {bCtxKvAll_, kNormAll_, invFreq_, ringKAll_, ringVAll_},
               MTLSizeMake(rows, kLayers * 2, 1), MTLSizeMake(cfg_.headDim / 2u, 1, 1));
}

// The block's forward pass and the head, after the start's anchor.
void DraftModel::encodeProposal(Encoder &enc, const DraftStart *known) const {
  constexpr uint32_t R = kRows, P = kProposals;
  const bool d256 = cfg_.headDim == 256u;
  const char *qkKernel = d256 ? "draft_bf16_qk_prepare_d256" : "draft_bf16_qk_prepare";
  const char *attnKernel = d256 ? "draft_bf16_attention_d256"
                                : (cfg_.nonCausalBlock ? "draft_bf16_attention_d128_nc" : "draft_bf16_attention");
  const auto matAf4 = [&](const Af4Mat &w, BufView x, BufView y) {
    m2dAf4(enc, false, w.K >= 2048u ? 16u : 8u, {w.tile, x, y}, w.K, w.N, R);
  };

  dispatchFrom(enc, known, "draft_embed_anchor", {embedding_, bHIn_}, MTLSizeMake(2, 1, 1), MTLSizeMake(256, 1, 1));
  rmsBf16(enc, bHIn_, layers_[0].inNorm, bX_, R, H);
  for (uint32_t L = 0; L < kLayers; ++L) {
    const Layer &l = layers_[L];
    const bool last = L + 1 == kLayers;
    matAf4(l.attnDyn, bX_, bDyn_);
    convBf16(enc, bX_, bDyn_, l.attnBase, {}, bC_, R, 0);
    matAf4(l.qkv, bC_, bQkv_);
    dispatchFrom(enc, known, qkKernel, {bQkv_, l.qNorm, l.kNorm, invFreq_}, MTLSizeMake(R, 18, 1),
                 MTLSizeMake(cfg_.headDim / 2u, 1, 1));
    if (d256 && cfg_.nonCausalBlock) {
      if (length_ >= 256u) {
        dispatchFrom(enc, known, "draft_bf16_attention_d256_nc_m2d", {bQkv_, l.ringK, l.ringV, attnPart_},
                     MTLSizeMake(2, 4, 10), MTLSizeMake(256, 1, 1));
        enc.dispatch("draft_bf16_attention_d256_nc_combine_s10", {attnPart_, bA_}, MTLSizeMake(R, 16, 1),
                     MTLSizeMake(32, 1, 1));
      } else {
        dispatchFrom(enc, known, "draft_bf16_attention_d256_nc_tiled", {bQkv_, l.ringK, l.ringV, attnPart_},
                     MTLSizeMake(8, 5, 1), MTLSizeMake(256, 1, 1));
        enc.dispatch("draft_bf16_attention_d256_nc_combine", {attnPart_, bA_}, MTLSizeMake(R, 16, 1),
                     MTLSizeMake(32, 1, 1));
      }
    } else {
      dispatchFrom(enc, known, attnKernel, {bQkv_, l.ringK, l.ringV, bA_},
                   MTLSizeMake(R, 16u / (512u / cfg_.headDim), 1), MTLSizeMake(256, 1, 1));
    }
    matAf4(l.o, bA_, bO_);
    conv1RmsBf16(enc, bO_, bDyn_, l.attnBase, L ? bH_ : bHIn_, l.postNorm, bH1_, bX_, R);
    matAf4(l.mlpDyn, bX_, bDyn_);
    convBf16(enc, bX_, bDyn_, l.mlpBase, {}, bC_, R, 0);
    m2d(enc, "draft_m2d_af4_gate_up_silu_sg8_r8", {l.gate.tile, l.up.tile, bC_, bAct_}, H, kInter, R);
    matAf4(l.down, bAct_, bM_);
    conv1RmsBf16(enc, bM_, bDyn_, l.mlpBase, bH1_, last ? finalNorm_ : layers_[L + 1].inNorm, bH_,
                 last ? bNormed_ : bX_, R);
  }

  const BufView normedProp = atBf16(bNormed_, H); // block row 0 proposes nothing
  m2d(enc, "draft_m2d_af4g32_f32_sg8_r8", {headM2d_, normedProp, logits_}, H, kNarrow, P);
  const TopkArgs ta{kNarrow, kNarrowLow, kNarrowHigh - kNarrowLow};
  enc.dispatch("draft_topk16_split256", {logits_, topkTmpI256_, topkTmpV256_}, MTLSizeMake(256, P, 1),
               MTLSizeMake(96, 1, 1), &ta, sizeof ta);
  enc.dispatch("draft_topk16_merge256", {topkTmpI256_, topkTmpV256_, ids_, vals_}, MTLSizeMake(P, 1, 1),
               MTLSizeMake(256, 1, 1));
  m2dAf4(enc, true, 16u, {af4Sel_.tile, normedProp, sel_}, H, kSel, P);
  dispatchFrom(enc, known, "draft_edges", {ids_, sel_, predecessors_, successors_, edges_}, MTLSizeMake(4, 1, P),
               MTLSizeMake(4, 16, 1));
}

void DraftModel::submit(Encoder &enc) {
  const Encoder::AsyncTicket pass = enc.commitAsync();
  running_.buffers.insert(running_.buffers.end(), pass.buffers.begin(), pass.buffers.end());
}

DraftModel::~DraftModel() {
  try {
    std::exchange(running_, {}).wait();
  } catch (...) {
  }
}

void DraftModel::reset() {
  try {
    std::exchange(running_, {}).wait();
  } catch (...) {
  }
  ahead_ = false;
  length_ = 0;
}

void DraftModel::addContext(Encoder &enc, BufView captures, uint32_t rows, uint32_t following) {
  if (ahead_) throw std::runtime_error("DraftModel::addContext called with pending proposeAhead");
  const uint32_t skip = rows + following > kWindow ? std::min(rows, rows + following - kWindow) : 0u;
  length_ += skip;
  for (uint32_t r = skip; r < rows; r += kMaxContextRows) {
    DraftStart part{0, std::min(kMaxContextRows, rows - r), length_, {}};
    std::iota(part.path, part.path + part.rows, r);
    encodeContext(enc, &part, captures, part.rows);
    length_ += part.rows;
  }
}

void DraftModel::accept(const VerifyStep &step, const std::vector<uint32_t> &path) {
  if (path.empty() || path.size() > kMaxContextRows)
    throw std::runtime_error("DraftModel::accept: path length out of range");
  DraftStart start{0, uint32_t(path.size()), length_, {}};
  std::copy(path.begin(), path.end(), start.path);
  if (ahead_) {
    expected_ = start;
    expected_.anchor = reinterpret_cast<const uint32_t *>(step.argmax.host)[path.back()];
  } else {
    Encoder enc(gpu_);
    encodeContext(enc, &start, step.captures, start.rows);
    submit(enc);
  }
  length_ += start.rows;
}

DraftModel::Lattice DraftModel::propose(uint32_t anchor) {
  if (ahead_) {
    expected_.anchor = anchor;
  } else {
    const DraftStart start{anchor, 0, length_, {}};
    Encoder enc(gpu_);
    encodeProposal(enc, &start);
    submit(enc);
  }
  finish();
  Lattice out;
  std::memcpy(out.ids, ids_.host, sizeof out.ids);
  std::memcpy(out.logits, vals_.host, sizeof out.logits);
  std::memcpy(out.edges, edges_.host, sizeof out.edges);
  return out;
}

void DraftModel::proposeAhead(const VerifyStep &step, uint32_t most) {
  if (!step.rows || step.rows > kMaxContextRows) throw std::runtime_error("proposeAhead: verify rows out of range");
  DraftAcceptArgs tree{step.rows, most, length_, Engine::kVocab, {}, {}};
  std::copy_n(step.tokens, step.rows, tree.tokens);
  std::copy_n(step.parents, step.rows, tree.parents);
  Encoder enc(gpu_);
  enc.dispatch("draft_accept", {step.argmax, start_}, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), &tree, sizeof tree);
  encodeContext(enc, nullptr, step.captures, std::min(step.rows, most));
  encodeProposal(enc, nullptr);
  submit(enc);
  ahead_ = true;
  expected_ = {};
}

void DraftModel::finish() {
  const bool ahead = std::exchange(ahead_, false);
  std::exchange(running_, {}).wait();
  if (!ahead) return;
  const auto &found = *reinterpret_cast<const DraftStart *>(start_.host);
  if (found.anchor != expected_.anchor || found.rows != expected_.rows || found.position != expected_.position ||
      !std::equal(found.path, found.path + found.rows, expected_.path))
    throw std::runtime_error("the GPU and the CPU accepted different tokens");
}

void DraftModel::saveSnapshot(Snapshot &snap) const {
  if (snap.rings.empty()) snap.rings = gpu_.allocLike({ringKAll_, ringVAll_}, "draft-snap");
  gpu_.copy({ringKAll_, ringVAll_}, snap.rings);
  snap.length = length_;
}

void DraftModel::restoreSnapshot(const Snapshot &snap) {
  if (snap.rings.size() != 2) throw std::runtime_error("DraftModel::restoreSnapshot: expected 2 ring buffers");
  reset();
  gpu_.copy(snap.rings, {ringKAll_, ringVAll_});
  length_ = snap.length;
}

} // namespace q4e
