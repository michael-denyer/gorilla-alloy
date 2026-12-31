#include "prefill.hpp"

#include "encoder.hpp"
#include "layout_check.hpp"
#include "../kernels/prefill_args.h"
#include "types.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace q4e {

namespace {

MTLSize sz(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); }
uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct PlaneViews {
  BufView p0, p1, meta;
  uint32_t type = 0, K = 0, N = 0;
  explicit operator bool() const { return p0.buffer != nil; }
};

PlaneViews fromDense(const Weight &w) {
  if (!w.m2d) return {};
  BufView p0{w.m2d.buf.buffer, w.m2d.buf.offset, nullptr};
  BufView p1 = w.m2d.p1Off ? BufView{w.m2d.buf.buffer, w.m2d.buf.offset + w.m2d.p1Off, nullptr} : p0;
  BufView meta = w.m2d.metaOff ? BufView{w.m2d.buf.buffer, w.m2d.buf.offset + w.m2d.metaOff, nullptr} : p0;
  return {p0, p1, meta, uint32_t(w.t->type), w.K, w.N};
}

PlaneViews fromMoe(const MoeNativePlanes &m) {
  if (!m) return {};
  return {m.p0, m.p1, m.meta, m.type, m.K, m.N};
}

bool hasDenseType(uint32_t t) {
  return t == GGML_Q8_0 || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_IQ4_XS || t == GGML_BF16;
}

bool hasPairCombo(uint32_t t0, uint32_t t1) {
  return (t0 == 13 && t1 == 8) || (t0 == 23 && t1 == 8);
}

bool hasTripleCombo(uint32_t t0, uint32_t t1, uint32_t t2) {
  return (t0 == 13 && t1 == 14 && t2 == 8) || (t0 == 23 && t1 == 14 && t2 == 8) ||
         (t0 == 23 && t1 == 13 && t2 == 14) || (t0 == 23 && t1 == 14 && t2 == 14);
}

bool hasSharedGuCombo(uint32_t tg, uint32_t tu) {
  return (tg == 13 && tu == 13) || (tg == 13 && tu == 23) || (tg == 14 && tu == 13);
}

bool useSg2(uint32_t rows) {
  if (rows <= 64u || rows >= 256u) return false;
  const uint32_t rem = rows & 63u;
  return rem != 0u && rem <= 32u;
}

bool isStagedI8Type(uint32_t t) { return t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_IQ4_XS || t == GGML_Q8_0; }

struct I8ActViews {
  BufView codes, scales, terms;
};

void dispatchI8Quant(Encoder &enc, BufView xBf, const I8ActViews &act, uint32_t rows, uint32_t K, uint32_t xStride) {
  const uint32_t storageRows = ceilDiv(rows, 32u) * 32u;
  const PrefillI8QuantArgs qa{K, rows, xStride, storageRows};
  enc.dispatch("prefill_i8_quantize_tiles",
               {xBf, act.codes, act.scales, act.terms},
               sz(ceilDiv(K / 32u, 32u), ceilDiv(rows, 32u)), sz(256), &qa, sizeof qa);
}

void dispatchI8Dense(Encoder &enc, const PlaneViews &w, const I8ActViews &act, BufView yBf,
                     uint32_t rows, uint32_t yStride) {
  const uint32_t storageRows = ceilDiv(rows, 32u) * 32u;
  const PrefillI8DenseArgs da{w.K, w.N, rows, storageRows, yStride, 0};
  const std::string k = "prefill_dense_i8_" + std::to_string(w.type);
  enc.dispatch(k, {act.codes, act.scales, act.terms, w.p0, w.p1, w.meta, yBf},
               sz(w.N / 32u, ceilDiv(rows, 128u)), sz(128), &da, sizeof da);
}

void dispatchDense(Encoder &enc, const PlaneViews &w, BufView xBf, BufView yBf, uint32_t rows,
                   uint32_t xStride, uint32_t yStride, bool hcLow = false, const I8ActViews *act = nullptr,
                   bool preQuantized = false) {
  if (!w || !hasDenseType(w.type) || (w.K % 256u) != 0 || (w.N % 64u) != 0)
    throw std::runtime_error("prefill: unsupported dense weight format " + std::to_string(w.type));
  if (!hcLow && act && rows > 256u && isStagedI8Type(w.type) && w.K <= 4096u) {
    if (!preQuantized) dispatchI8Quant(enc, xBf, *act, rows, w.K, xStride);
    dispatchI8Dense(enc, w, *act, yBf, rows, yStride);
    return;
  }
  PrefillDenseArgs a{w.K, w.N, rows, xStride, yStride, 0};
  if (hcLow) {
    const std::string k = "prefill_hc_down_low_" + std::to_string(w.type);
    enc.dispatch(k, {w.p0, w.p1, w.meta, xBf, yBf}, sz(w.N / 64u, ceilDiv(rows, 64u)), sz(128), &a, sizeof a);
    return;
  }
  if (useSg2(rows)) {
    const std::string k = "prefill_dense_sg2_" + std::to_string(w.type);
    enc.dispatch(k, {w.p0, w.p1, w.meta, xBf, yBf}, sz(w.N / 32u, ceilDiv(rows, 32u)), sz(32), &a, sizeof a);
    return;
  }
  const std::string k = "prefill_dense_" + std::to_string(w.type);
  enc.dispatch(k, {w.p0, w.p1, w.meta, xBf, yBf}, sz(w.N / 64u, ceilDiv(rows, 64u)), sz(128), &a, sizeof a);
}

void dispatchPair(Encoder &enc, const PlaneViews &w0, BufView y0, uint32_t y0Stride,
                  const PlaneViews &w1, BufView y1, uint32_t y1Stride,
                  BufView xBf, uint32_t rows, uint32_t xStride, const I8ActViews *act = nullptr,
                  bool preQuantized = false) {
  if (act && rows > 256u && w0.K == w1.K && w0.K <= 4096u &&
      (isStagedI8Type(w0.type) || isStagedI8Type(w1.type))) {
    if (!preQuantized) dispatchI8Quant(enc, xBf, *act, rows, w0.K, xStride);
    if (isStagedI8Type(w0.type)) dispatchI8Dense(enc, w0, *act, y0, rows, y0Stride);
    else dispatchDense(enc, w0, xBf, y0, rows, xStride, y0Stride);
    if (isStagedI8Type(w1.type)) dispatchI8Dense(enc, w1, *act, y1, rows, y1Stride);
    else dispatchDense(enc, w1, xBf, y1, rows, xStride, y1Stride);
    return;
  }
  if (hasPairCombo(w0.type, w1.type) && w0.K == w1.K) {
    PrefillMultiDenseArgs a{};
    a.K = w0.K;
    a.rows = rows;
    a.xStride = xStride;
    a.N[0] = w0.N;
    a.N[1] = w1.N;
    a.yStride[0] = y0Stride;
    a.yStride[1] = y1Stride;
    if (useSg2(rows)) {
      const std::string k = "prefill_dense_pair_sg2_" + std::to_string(w0.type) + "_" + std::to_string(w1.type);
      enc.dispatch(k, {w0.p0, w0.p1, w0.meta, y0, w1.p0, w1.p1, w1.meta, y1, xBf},
                   sz((w0.N + w1.N) / 32u, ceilDiv(rows, 32u)), sz(32), &a, sizeof a);
      return;
    }
    const std::string k = "prefill_dense_pair_" + std::to_string(w0.type) + "_" + std::to_string(w1.type);
    enc.dispatch(k, {w0.p0, w0.p1, w0.meta, y0, w1.p0, w1.p1, w1.meta, y1, xBf},
                 sz((w0.N + w1.N) / 64u, ceilDiv(rows, 64u)), sz(128), &a, sizeof a);
    return;
  }
  dispatchDense(enc, w0, xBf, y0, rows, xStride, y0Stride);
  dispatchDense(enc, w1, xBf, y1, rows, xStride, y1Stride);
}

void dispatchTriple(Encoder &enc, const PlaneViews &w0, BufView y0, uint32_t y0Stride,
                    const PlaneViews &w1, BufView y1, uint32_t y1Stride,
                    const PlaneViews &w2, BufView y2, uint32_t y2Stride,
                    BufView xBf, uint32_t rows, uint32_t xStride, const I8ActViews *act = nullptr,
                    bool preQuantized = false) {
  if (act && rows > 256u && w0.K == w1.K && w0.K == w2.K && w0.K <= 4096u &&
      (isStagedI8Type(w0.type) || isStagedI8Type(w1.type) || isStagedI8Type(w2.type))) {
    if (!preQuantized) dispatchI8Quant(enc, xBf, *act, rows, w0.K, xStride);
    if (isStagedI8Type(w0.type)) dispatchI8Dense(enc, w0, *act, y0, rows, y0Stride);
    else dispatchDense(enc, w0, xBf, y0, rows, xStride, y0Stride);
    if (isStagedI8Type(w1.type)) dispatchI8Dense(enc, w1, *act, y1, rows, y1Stride);
    else dispatchDense(enc, w1, xBf, y1, rows, xStride, y1Stride);
    if (isStagedI8Type(w2.type)) dispatchI8Dense(enc, w2, *act, y2, rows, y2Stride);
    else dispatchDense(enc, w2, xBf, y2, rows, xStride, y2Stride);
    return;
  }
  if (hasTripleCombo(w0.type, w1.type, w2.type) && w0.K == w1.K && w0.K == w2.K) {
    PrefillMultiDenseArgs a{};
    a.K = w0.K;
    a.rows = rows;
    a.xStride = xStride;
    a.N[0] = w0.N;
    a.N[1] = w1.N;
    a.N[2] = w2.N;
    a.yStride[0] = y0Stride;
    a.yStride[1] = y1Stride;
    a.yStride[2] = y2Stride;
    if (useSg2(rows)) {
      const std::string k = "prefill_dense_triple_sg2_" + std::to_string(w0.type) + "_" +
                            std::to_string(w1.type) + "_" + std::to_string(w2.type);
      enc.dispatch(k, {w0.p0, w0.p1, w0.meta, y0, w1.p0, w1.p1, w1.meta, y1, w2.p0, w2.p1, w2.meta, y2, xBf},
                   sz((w0.N + w1.N + w2.N) / 32u, ceilDiv(rows, 32u)), sz(32), &a, sizeof a);
      return;
    }
    const std::string k = "prefill_dense_triple_" + std::to_string(w0.type) + "_" +
                          std::to_string(w1.type) + "_" + std::to_string(w2.type);
    enc.dispatch(k, {w0.p0, w0.p1, w0.meta, y0, w1.p0, w1.p1, w1.meta, y1, w2.p0, w2.p1, w2.meta, y2, xBf},
                 sz((w0.N + w1.N + w2.N) / 64u, ceilDiv(rows, 64u)), sz(128), &a, sizeof a);
    return;
  }
  dispatchDense(enc, w0, xBf, y0, rows, xStride, y0Stride);
  dispatchDense(enc, w1, xBf, y1, rows, xStride, y1Stride);
  dispatchDense(enc, w2, xBf, y2, rows, xStride, y2Stride);
}

} // namespace

bool Prefill::enabled(const Engine &eng) {
  if (eng.layers.size() != Engine::kLayers) return false;
  return eng.layers[0].routerBf16.buffer != nil;
}

Prefill::Prefill(Engine &eng) : eng_(eng) {
  Gpu &g = eng_.gpu();
  checkPrefillKernels(g);
  const uint64_t R = kMaxChunk;
  const uint64_t B = kMaxBlocks;
  auto bf = [&](uint64_t n, const char *label) { return g.allocScratch(n * 2ull, label); };
  auto f32 = [&](uint64_t n, const char *label) { return g.allocScratch(n * 4ull, label); };
  auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
  auto slice = [](BufView base, uint64_t off) {
    return BufView{base.buffer, base.offset + off, base.host ? base.host + off : nullptr};
  };

  // Persistent across stages inside a chunk.
  streams_ = bf(R * 8192, "pf-streams");
  xBf_ = bf(R * 2048, "pf-x-bf");
  branchBf_ = bf(R * 2048, "pf-branch-bf");
  w0_ = f32(R * 4, "pf-w0");
  w1_ = f32(R * 4, "pf-w1");
  captures_ = f32(R * 5 * 2048, "pf-captures");
  tileBuf_ = g.alloc(kPrefillTileBufWords * 4ull, "pf-exp-tiles");
  hcDone_ = g.alloc(256ull, "pf-hc-done");
  std::memset(hcDone_.host, 0, 256ull);

  // Staged INT8 activation buffer (sized for R rows x K=4096 max; ~9.5 MiB, bfloat4 terms, no units!).
  const uint64_t kI8MaxK = 4096ull;
  const uint64_t offI8Codes = 0ull;
  const uint64_t offI8Scales = align256(R * kI8MaxK);
  const uint64_t offI8Terms = offI8Scales + align256(R * (kI8MaxK / 32ull) * 4ull);
  const uint64_t i8Bytes = offI8Terms + align256(R * (kI8MaxK / 32ull) * 2ull);
  i8Act_ = g.allocScratch(i8Bytes, "pf-i8-act");
  i8Codes_ = slice(i8Act_, offI8Codes);
  i8Scales_ = slice(i8Act_, offI8Scales);
  i8Terms_ = slice(i8Act_, offI8Terms);

  const bool hasQsaAlloc = eng_.maxContext() > kQsaThreshold && eng_.maxQsaBlocks() > 0 && eng_.layers[3].qsaKProj.buffer;
  if (hasQsaAlloc) {
    qsaScoreStride_ = ceilDiv(eng_.maxQsaBlocks(), 64u) * 64u;
    qsaMaskWords_ = ceilDiv(eng_.maxQsaBlocks(), 32u);
    qsaMasks_ = g.alloc(R * uint64_t(qsaMaskWords_) * 4ull, "pf-qsa-masks");
  }

  // Not in the arena: the CPU fills it while the GPU may run layer 0.
  pleEntries_ = g.allocScratch(R * kPleBlocks * kPleBlockBytes, "pf-ple-entries");

  // Compute max size across 5 mutually-exclusive stage groups: hc, ple, gdn, attn+qsa, moe.
  uint64_t hcOff = 0;
  const uint64_t offNBf = hcOff; hcOff += align256(R * 8192 * 2ull);
  const uint64_t offNCodes = 0; // aliases offNBf (nCodes 16 MiB + nScales 2 MiB <= nBf 32 MiB!)
  const uint64_t offNScales = align256(R * 8192ull);
  const uint64_t offLowBf = hcOff; hcOff += align256(R * 256 * 2ull);
  const uint64_t offHcPart = hcOff; hcOff += align256(4ull * 1024 * 256 * 4ull);

  uint64_t pleOff = 0;
  const uint64_t offPleRows = pleOff; pleOff += align256(R * 2048 * 2ull);
  const uint64_t offPleK = pleOff; pleOff += align256(R * 8192 * 2ull);
  const uint64_t offPleV = pleOff; pleOff += align256(R * 2048 * 2ull);
  const uint64_t offPleCin = pleOff; pleOff += align256(R * 8192 * 4ull);
  const uint64_t offPleGated = pleOff; pleOff += align256(R * 8192 * 4ull);

  uint64_t gdnOff = 0;
  const uint64_t offP = gdnOff; gdnOff += align256(R * 12288 * 2ull);
  const uint64_t offBA = gdnOff; gdnOff += align256(R * 64 * 2ull);
  const uint64_t offGdnKq = gdnOff; gdnOff += align256(B * 16ull * 2ull * kGdnBlock * 128ull * 2ull);
  const uint64_t offVGdn = gdnOff; gdnOff += align256(R * 4096 * 2ull);
  const uint64_t offOGdn = gdnOff; gdnOff += align256(R * 4096 * 2ull);
  const uint64_t offHOutBf = gdnOff; gdnOff += align256(R * 4096 * 2ull);
  const uint64_t offGdnSol = gdnOff; gdnOff += align256(B * 32ull * kPrefillGdnSolBytes);

  uint64_t attnOff = 0;
  const uint64_t offQ = attnOff; attnOff += align256(R * 8192 * 2ull);
  const uint64_t offK = attnOff; attnOff += align256(R * 512 * 2ull);
  const uint64_t offV = attnOff; attnOff += align256(R * 512 * 2ull);
  const uint64_t offQOut = attnOff; attnOff += align256(2ull * (R + 6ull) * 8ull * 256ull * 2ull);
  const uint64_t offQCodes = attnOff; attnOff += align256(2ull * (R + 6ull) * 8ull * 256ull);
  const uint64_t offQScales = attnOff; attnOff += align256(2ull * (R + 6ull) * 8ull * 4ull);
  const uint64_t offGOutBf = attnOff; attnOff += align256(R * 4096 * 2ull);
  uint64_t offQsaQ = 0, offQsaK = 0, offQsaQBf = 0, offQsaScores = 0;
  uint64_t offQsaCodes = 0, offQsaScales = 0, offQsaLimits = 0;
  uint64_t offQsaUnionLists = 0, offQsaUnionCounts = 0;
  if (hasQsaAlloc) {
    offQsaQ = attnOff; attnOff += align256(R * 512 * 4ull);
    offQsaK = attnOff; attnOff += align256(R * 128 * 4ull);
    offQsaQBf = attnOff; attnOff += align256(R * 512 * 2ull);
    offQsaScores = attnOff; attnOff += align256(R * uint64_t(qsaScoreStride_) * 2ull);
    const uint64_t codeEntries = uint64_t(qsaScoreStride_) + R * kQsaHeads;
    offQsaCodes = attnOff; attnOff += align256(codeEntries * kQsaDim);
    offQsaScales = attnOff; attnOff += align256(codeEntries * 4ull);
    offQsaLimits = attnOff; attnOff += align256(32ull * 8ull);
    const uint64_t maxGrps = (R / 4ull) + 2ull;
    offQsaUnionLists = attnOff; attnOff += align256(maxGrps * kPrefillSparseListStride * 4ull);
    offQsaUnionCounts = attnOff; attnOff += align256(maxGrps * 4ull);
  }

  uint64_t moeOff = 0;
  const uint64_t offRouterLogits = moeOff; moeOff += align256(R * 256 * 4ull);
  const uint64_t offIds = moeOff; moeOff += align256(R * 8 * 4ull);
  const uint64_t offExpSlots = moeOff; moeOff += align256(R * 8 * 4ull);
  const uint64_t offExpSlotRows = moeOff; moeOff += align256(R * 8 * 4ull);
  const uint64_t offExpActBf = moeOff; moeOff += align256(R * 8 * 512 * 2ull);
  // Keep expOutBf/sharedOutBf/routeW/sharedGate strictly past nCodes+nScales (0..18 MiB) so
  // prefill_moe_combine_hc_norm_q8_codes can read them while writing nCodes/nScales race-free.
  moeOff = std::max(moeOff, offNScales + align256(R * (8192ull / 32ull) * 4ull));
  const uint64_t offExpOutBf = moeOff; moeOff += align256(R * 8 * 2048 * 2ull);
  const uint64_t offSharedActBf = moeOff; moeOff += align256(R * 512 * 2ull);
  const uint64_t offSharedOutBf = moeOff; moeOff += align256(R * 2048 * 2ull);
  const uint64_t offRouteW = moeOff; moeOff += align256(R * 8 * 4ull);
  const uint64_t offSharedGate = moeOff; moeOff += align256(R * 4ull);

  const uint64_t maxStageBytes = std::max({hcOff, pleOff, gdnOff, attnOff, moeOff});
  stageArena_ = g.allocScratch(maxStageBytes, "pf-stage-arena");

  nBf_ = slice(stageArena_, offNBf);
  nCodes_ = slice(stageArena_, offNCodes);
  nScales_ = slice(stageArena_, offNScales);
  lowBf_ = slice(stageArena_, offLowBf);
  hcPart_ = slice(stageArena_, offHcPart);

  pleRows_ = slice(stageArena_, offPleRows);
  pleK_ = slice(stageArena_, offPleK);
  pleV_ = slice(stageArena_, offPleV);
  pleCin_ = slice(stageArena_, offPleCin);
  pleGated_ = slice(stageArena_, offPleGated);

  P_ = slice(stageArena_, offP);
  BA_ = slice(stageArena_, offBA);
  gdnKq_ = slice(stageArena_, offGdnKq);
  vGdn_ = slice(stageArena_, offVGdn);
  oGdn_ = slice(stageArena_, offOGdn);
  hOutBf_ = slice(stageArena_, offHOutBf);
  gdnSol_ = slice(stageArena_, offGdnSol);

  Q_ = slice(stageArena_, offQ);
  K_ = slice(stageArena_, offK);
  V_ = slice(stageArena_, offV);
  qOut_ = slice(stageArena_, offQOut);
  qCodes_ = slice(stageArena_, offQCodes);
  qScales_ = slice(stageArena_, offQScales);
  gOutBf_ = slice(stageArena_, offGOutBf);
  if (hasQsaAlloc) {
    qsaQ_ = slice(stageArena_, offQsaQ);
    qsaK_ = slice(stageArena_, offQsaK);
    qsaQBf_ = slice(stageArena_, offQsaQBf);
    qsaScores_ = slice(stageArena_, offQsaScores);
    qsaCodes_ = slice(stageArena_, offQsaCodes);
    qsaScales_ = slice(stageArena_, offQsaScales);
    qsaLimits_ = slice(stageArena_, offQsaLimits);
    qsaUnionLists_ = slice(stageArena_, offQsaUnionLists);
    qsaUnionCounts_ = slice(stageArena_, offQsaUnionCounts);
  }

  routerLogits_ = slice(stageArena_, offRouterLogits);
  ids_ = slice(stageArena_, offIds);
  routeW_ = slice(stageArena_, offRouteW);
  sharedGate_ = slice(stageArena_, offSharedGate);
  expSlots_ = slice(stageArena_, offExpSlots);
  expSlotRows_ = slice(stageArena_, offExpSlotRows);
  expActBf_ = slice(stageArena_, offExpActBf);
  expOutBf_ = slice(stageArena_, offExpOutBf);
  sharedActBf_ = slice(stageArena_, offSharedActBf);
  sharedOutBf_ = slice(stageArena_, offSharedOutBf);
}

void Prefill::ensureTokens(uint32_t count) {
  if (count <= allTokensCap_) return;
  const uint32_t cap = std::max(count, std::max<uint32_t>(2048u, allTokensCap_ * 2u));
  allTokens_ = eng_.gpu().alloc(uint64_t(cap) * 4ull, "pf-tokens");
  allTokensCap_ = cap;
}

static bool useHcI8(const HyperWeights &h, uint32_t rows) {
  return h.inject.buffer && h.down.t->type == GgmlType::Q8_0 && h.up.t->type == GgmlType::Q8_0 &&
         rows > 1024u && h.down.N == 256u;
}

void Prefill::hcNorm(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew) {
  const PrefillHcArgs a{rows, combine ? 1u : 0u, h.inject.buffer != nil ? 1u : 0u, 0};
  if (useHcI8(h, rows)) {
    enc.dispatch("prefill_hc_norm_q8_codes",
                 {streams_, h.norm, h.inject, nCodes_, nScales_, wNew, branchBf_, wPrev},
                 sz(rows), sz(1024), &a, sizeof a);
    return;
  }
  const char *kern = (h.inject.buffer && h.down.t->type == GgmlType::Q8_0) ? "prefill_hc_norm_q8"
                                                                           : "prefill_hc_norm_f32";
  enc.dispatch(kern, {streams_, h.norm, h.inject.buffer ? h.inject : streams_, nBf_, wNew, branchBf_, wPrev},
               sz(rows), sz(1024), &a, sizeof a);
}

void Prefill::moeCombineHcNorm(Encoder &enc, const HyperWeights &h, uint32_t rows, BufView wPrev, BufView wNew) {
  enc.dispatch("prefill_moe_combine_hc_norm_q8_codes",
               {streams_, h.norm, h.inject, nCodes_, nScales_, wNew, wPrev,
                expOutBf_, routeW_, sharedOutBf_, sharedGate_},
               sz(rows), sz(1024), &rows, sizeof rows);
}

void Prefill::hcDownUp(Encoder &enc, const HyperWeights &h, uint32_t rows) {
  const PlaneViews dn = fromDense(h.down);
  PrefillDenseArgs da{dn.K, dn.N, rows, 8192u, 256u, 0};
  const bool hcI8 = useHcI8(h, rows);
  if (rows <= 112u) {
    const std::string dk = "prefill_hc_down_ksplit_" + std::to_string(dn.type);
    enc.dispatch(dk, {dn.p0, dn.p1, dn.meta, nBf_, lowBf_},
                 sz(dn.N / 32u, ceilDiv(rows, 16u)), sz(256), &da, sizeof da);
  } else if (rows <= 256u) {
    const std::string dk = "prefill_hc_down_ksplit_m2_" + std::to_string(dn.type);
    enc.dispatch(dk, {dn.p0, dn.p1, dn.meta, nBf_, lowBf_},
                 sz(dn.N / 32u, ceilDiv(rows, 32u)), sz(256), &da, sizeof da);
  } else if (rows <= 1024u && dn.N == 256u) {
    da.kSplit = 4u;
    const std::string dk = "prefill_hc_down_n256_ks_" + std::to_string(dn.type);
    enc.dispatch(dk, {dn.p0, dn.p1, dn.meta, nBf_, hcPart_, hcDone_, lowBf_},
                 sz(4u, ceilDiv(rows, 16u)), sz(256), &da, sizeof da);
  } else if (hcI8) {
    enc.dispatch("prefill_hc_down_low_i8_8", {dn.p0, dn.p1, dn.meta, nCodes_, nScales_, lowBf_},
                 sz(ceilDiv(dn.N, 128u), ceilDiv(rows, 32u)), sz(128), &da, sizeof da);
  } else {
    const std::string dk = "prefill_hc_down_low_" + std::to_string(dn.type);
    enc.dispatch(dk, {dn.p0, dn.p1, dn.meta, nBf_, lowBf_},
                 sz(dn.N / 64u, ceilDiv(rows, 64u)), sz(128), &da, sizeof da);
  }
  const PlaneViews up = fromDense(h.up);
  PrefillDenseArgs ua{up.K, up.N, rows, 256u, 2048u, 0};
  if (rows <= 128u) {
    const std::string uk = "prefill_hc_up_mix_sg1_" + std::to_string(up.type);
    enc.dispatch(uk, {up.p0, up.p1, up.meta, lowBf_, nBf_, xBf_},
                 sz(2048u / 32u, ceilDiv(rows, 16u)), sz(32), &ua, sizeof ua);
  } else if (hcI8) {
    enc.dispatch("prefill_hc_up_mix_sg2_i8_8",
                 {up.p0, up.p1, up.meta, lowBf_, nCodes_, nScales_, xBf_, i8Codes_, i8Scales_, i8Terms_},
                 sz(2048u / 32u, ceilDiv(rows, 32u)), sz(32), &ua, sizeof ua);
  } else {
    const std::string uk = "prefill_hc_up_mix_sg2_" + std::to_string(up.type);
    enc.dispatch(uk, {up.p0, up.p1, up.meta, lowBf_, nBf_, xBf_},
                 sz(2048u / 32u, ceilDiv(rows, 32u)), sz(32), &ua, sizeof ua);
  }
}

void Prefill::gdn(Encoder &enc, uint32_t L, uint32_t rows, uint32_t convInHalf) {
  const LayerWeights &w = eng_.layers[L];
  const LayerState &st = eng_.state[L];
  const I8ActViews act{i8Codes_, i8Scales_, i8Terms_};
  const bool xPreQ = useHcI8(w.mixerHyper, rows);
  dispatchPair(enc, fromDense(w.qkvGate), P_, 12288u, fromDense(w.betaAlpha), BA_, 64u, xBf_, rows, 2048u, &act, xPreQ);

  constexpr uint64_t kConvHalfBytes = 3ull * 8192 * 2;
  const BufView convIn{st.conv.buffer, st.conv.offset + uint64_t(convInHalf) * kConvHalfBytes, nullptr};
  const BufView convOut{st.conv.buffer, st.conv.offset + uint64_t(convInHalf ^ 1u) * kConvHalfBytes, nullptr};
  const uint32_t nBlocks = ceilDiv(rows, kGdnBlock);
  const PrefillGdnArgs ga{rows, nBlocks, 1u, 0};

  enc.dispatch("prefill_gdn_conv_prep_solve",
               {convIn, convOut, P_, BA_, w.ssmConv, w.ssmA, w.ssmDtBias, gdnKq_, vGdn_, gdnSol_},
               sz(16, nBlocks), sz(128), &ga, sizeof ga);
  enc.dispatch("prefill_gdn_scan_blocks",
               {st.S, gdnKq_, vGdn_, gdnSol_, oGdn_},
               sz(256), sz(32), &ga, sizeof ga);
  const PlaneViews ssmOutW = fromDense(w.ssmOut);
  if (rows > 256u && isStagedI8Type(ssmOutW.type) && ssmOutW.K <= 4096u) {
    enc.dispatch("prefill_gdn_norm_gate_i8", {oGdn_, P_, w.ssmNorm, i8Codes_, i8Scales_, i8Terms_},
                 sz(ceilDiv(rows, 32u), 32), sz(256), &rows, sizeof rows);
    dispatchDense(enc, ssmOutW, hOutBf_, branchBf_, rows, 4096u, 2048u, false, &act, true);
  } else {
    enc.dispatch("prefill_gdn_norm_gate", {oGdn_, P_, w.ssmNorm, hOutBf_}, sz(rows, 32), sz(32));
    dispatchDense(enc, ssmOutW, hOutBf_, branchBf_, rows, 4096u, 2048u, false, &act);
  }
}

void Prefill::attention(Encoder &enc, uint32_t L, uint32_t pos0, uint32_t rows, uint32_t qsaPendHalf) {
  const LayerWeights &w = eng_.layers[L];
  const LayerState &st = eng_.state[L];
  const I8ActViews act{i8Codes_, i8Scales_, i8Terms_};
  const bool xPreQ = useHcI8(w.mixerHyper, rows);
  dispatchTriple(enc, fromDense(w.q), Q_, 8192u, fromDense(w.k), K_, 512u, fromDense(w.v), V_, 512u,
                 xBf_, rows, 2048u, &act, xPreQ);

  const bool hasQsa = st.qsaIndex.buffer && w.qsaKProj.buffer && qsaK_.buffer;
  const uint32_t endPos = pos0 + rows; // exclusive
  const bool needSparse = hasQsa && (endPos > kQsaThreshold);
  const uint32_t sparse0 = needSparse ? (pos0 >= kQsaThreshold ? 0u : (kQsaThreshold - pos0)) : rows;
  const uint32_t denseRows = sparse0;

  if (hasQsa) {
    const uint32_t firstBlk = pos0 / kQsaBlock;
    const uint32_t maxComplete = endPos / kQsaBlock;
    const uint32_t nNewBlks = maxComplete > firstBlk ? (maxComplete - firstBlk) : 0u;
    constexpr uint64_t kQsaPendHalfBytes = uint64_t(kQsaPending) * kQsaDim * 2;
    const BufView qsaPendIn{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(qsaPendHalf) * kQsaPendHalfBytes,
                            nullptr};
    const PrefillQsaArgs qa{pos0, rows, firstBlk, nNewBlks, maxComplete, qsaScoreStride_, needSparse ? 1u : 0u,
                            qsaMaskWords_};
    if (rows <= 256u) {
      enc.dispatch("prefill_qsa_proj_qk_ksplit",
                   {w.qsaQProj, w.qsaKProj, xBf_, qsaQ_, qsaK_},
                   sz(needSparse ? 20u : 4u, ceilDiv(rows, 16u)), sz(256), &qa, sizeof qa);
    } else {
      enc.dispatch("prefill_qsa_proj_qk",
                   {w.qsaQProj, w.qsaKProj, xBf_, qsaQ_, qsaK_},
                   sz(needSparse ? 10u : 2u, ceilDiv(rows, 32u)), sz(128), &qa, sizeof qa);
    }
    if (nNewBlks > 0u) {
      enc.dispatch("prefill_qsa_pool_blocks",
                   {qsaPendIn, qsaK_, st.qsaIndex, w.qsaKNorm, eng_.invFreq},
                   sz(nNewBlks), sz(128), &qa, sizeof qa);
    }
    enc.dispatch("prefill_qsa_save_pending",
                 {qsaPendIn, qsaK_, st.qsaPending},
                 sz(1), sz(128), &qa, sizeof qa);
    if (needSparse) {
      enc.dispatch("prefill_qsa_q_norm",
                   {qsaQ_, qsaQBf_, w.qsaQNorm, eng_.invFreq},
                   sz(rows, 4u), sz(128), &qa, sizeof qa);
      enc.dispatch("prefill_qsa_code",
                   {qsaQBf_, st.qsaIndex, qsaCodes_, qsaScales_, qsaLimits_},
                   sz(32u), sz(256), &qa, sizeof qa);
      enc.dispatch("prefill_qsa_score_codes",
                   {qsaCodes_, qsaScales_, qsaLimits_, qsaScores_},
                   sz(ceilDiv(maxComplete, 128u), ceilDiv(rows, 64u)), sz(256), &qa, sizeof qa);
      enc.dispatch("prefill_qsa_select_codes",
                   {qsaScores_, qsaMasks_, qsaQBf_, st.qsaIndex, qsaScales_, qsaLimits_},
                   sz(rows), sz(256), &qa, sizeof qa);
    }
  }

  const uint32_t sparsePos0 = pos0 + sparse0;
  const uint32_t firstGrp = needSparse ? (sparsePos0 >> 2) : 0u;
  const uint32_t lastGrp = needSparse ? ((endPos - 1u) >> 2) : 0u;
  const uint32_t nGrps = needSparse ? (lastGrp - firstGrp + 1u) : 0u;
  const PrefillAttnArgs aa{pos0, rows, denseRows, sparse0, firstGrp, nGrps, endPos / kQsaBlock, qsaMaskWords_};
  enc.dispatch("prefill_attn_prepare_q8q",
               {Q_, K_, V_, w.qNorm, w.kNorm, eng_.invFreq, qOut_, qCodes_, qScales_,
                st.kCodes, st.kScales, st.vCodes, st.vScales},
               sz(rows, 18), sz(32), &aa, sizeof aa);
  if (denseRows > 0u) {
    enc.dispatch("prefill_attn_causal_q8q",
                 {qCodes_, qScales_, Q_, st.kCodes, st.kScales, st.vCodes, st.vScales, gOutBf_},
                 sz(ceilDiv(denseRows, 4u), 2), sz(256), &aa, sizeof aa);
  }
  if (needSparse) {
    enc.dispatch("prefill_attn_sparse_list",
                 {qsaMasks_, qsaUnionLists_, qsaUnionCounts_},
                 sz(nGrps), sz(256), &aa, sizeof aa);
    enc.dispatch("prefill_attn_sparse_q8q",
                 {qCodes_, qScales_, Q_, st.kCodes, st.kScales, st.vCodes, st.vScales,
                  qsaUnionLists_, qsaUnionCounts_, gOutBf_},
                 sz(nGrps, 2), sz(256), &aa, sizeof aa);
  }
  dispatchDense(enc, fromDense(w.o), gOutBf_, branchBf_, rows, 4096u, 2048u, false, &act);
}

void Prefill::moe(Encoder &enc, uint32_t L, uint32_t rows, bool skipCombine) {
  const LayerWeights &w = eng_.layers[L];
  // 1. Exact BF16 -> FP32 router.
  if (rows <= 256u) {
    enc.dispatch("prefill_moe_router_ksplit", {w.routerBf16, xBf_, routerLogits_},
                 sz(256u / 32u, ceilDiv(rows, 16u)), sz(256), &rows, sizeof rows);
  } else {
    enc.dispatch("prefill_moe_router", {w.routerBf16, xBf_, routerLogits_},
                 sz(256u / 64u, ceilDiv(rows, 64u)), sz(128), &rows, sizeof rows);
  }
  // 2. Top-8 softmax + shared sigmoid gate (1 SG/row, 8 rows/TG, zero barriers).
  enc.dispatch("prefill_moe_route", {routerLogits_, xBf_, w.sharedGate, ids_, routeW_, sharedGate_},
               sz(ceilDiv(rows, 8u)), sz(256), &rows, sizeof rows);
  // 3. Group slots by expert + build indirect dispatch tile table.
  enc.dispatch("prefill_moe_group", {ids_, expSlots_, expSlotRows_, tileBuf_}, sz(1), sz(256), &rows, sizeof rows);

  // 4. Routed experts gate+up+SiLU -> contiguous grouped expActBf_ (r16 <= 16 rows, then r32 > 16 rows).
  const std::string guSuffix = std::to_string(w.gateM2d.type) + "_" + std::to_string(w.upM2d.type);
  const bool hasR32 = (rows > kPrefillMoeForceR16MaxRows);
  enc.dispatchIndirect("prefill_moe_gu_silu_r16_" + guSuffix,
                       {w.gateM2d.p0, w.gateM2d.p1, w.gateM2d.meta,
                        w.upM2d.p0, w.upM2d.p1, w.upM2d.meta,
                        xBf_, expSlotRows_, tileBuf_, expActBf_},
                       tileBuf_, 0, sz(64));
  if (hasR32) {
    enc.dispatchIndirect("prefill_moe_gu_silu_" + guSuffix,
                         {w.gateM2d.p0, w.gateM2d.p1, w.gateM2d.meta,
                          w.upM2d.p0, w.upM2d.p1, w.upM2d.meta,
                          xBf_, expSlotRows_, tileBuf_, expActBf_},
                         tileBuf_, kPrefillTileR32Args * sizeof(uint32_t), sz(64));
  }

  // 5. Shared expert gate+up+SiLU + down (dense large-M GEMMs).
  const PlaneViews sg = fromMoe(w.gateSharedM2d);
  const PlaneViews su = fromMoe(w.upSharedM2d);
  const PlaneViews sd = fromMoe(w.downSharedM2d);
  if (useHcI8(w.ffnHyper, rows) && isStagedI8Type(sg.type) && isStagedI8Type(su.type) &&
      sg.K == 2048u && su.K == 2048u && sg.N == 512u && su.N == 512u) {
    // Reuse already-quantized xI8 from hc_up_mix (0 ms quantize!) and alias 2 MiB gate scratch inside expOutBf_.
    const I8ActViews act{i8Codes_, i8Scales_, i8Terms_};
    const uint32_t storageRows = ceilDiv(rows, 32u) * 32u;
    const PrefillI8DenseArgs da{2048u, 512u, rows, storageRows, 512u, 0};
    enc.dispatch("prefill_dense_i8_" + std::to_string(sg.type),
                 {act.codes, act.scales, act.terms, sg.p0, sg.p1, sg.meta, expOutBf_},
                 sz(512u / 32u, ceilDiv(rows, 128u)), sz(128), &da, sizeof da);
    enc.dispatch("prefill_dense_i8_" + std::to_string(su.type) + "_smul",
                 {act.codes, act.scales, act.terms, su.p0, su.p1, su.meta, expOutBf_, sharedActBf_},
                 sz(512u / 32u, ceilDiv(rows, 128u)), sz(128), &da, sizeof da);
  } else if (hasSharedGuCombo(sg.type, su.type)) {
    PrefillDenseArgs sa{sg.K, sg.N, rows, 2048u, 512u, 0};
    if (rows <= 160u) {
      const std::string shk = "prefill_shared_gu_silu_sep16_" + std::to_string(sg.type) + "_" + std::to_string(su.type);
      enc.dispatch(shk, {sg.p0, sg.p1, sg.meta, su.p0, su.p1, su.meta, xBf_, sharedActBf_},
                   sz(512u / 32u, ceilDiv(rows, 16u)), sz(64), &sa, sizeof sa);
    } else {
      const std::string shk = "prefill_shared_gu_silu_sep32_" + std::to_string(sg.type) + "_" + std::to_string(su.type);
      enc.dispatch(shk, {sg.p0, sg.p1, sg.meta, su.p0, su.p1, su.meta, xBf_, sharedActBf_},
                   sz(512u / 32u, ceilDiv(rows, 32u)), sz(64), &sa, sizeof sa);
    }
  } else {
    throw std::runtime_error("prefill: unsupported shared gate/up combo");
  }
  dispatchDense(enc, sd, sharedActBf_, sharedOutBf_, rows, 512u, 2048u);

  // 6. Routed experts down -> expOutBf_[slot] (Q8_0 when fused into next layer's hc_norm: -47% DRAM!).
  const std::string dnSuffix = std::to_string(w.downM2d.type);
  const std::string dnPrefix = skipCombine ? "prefill_moe_down_q8_" : "prefill_moe_down_";
  const std::string dnR16Prefix = skipCombine ? "prefill_moe_down_q8_r16_" : "prefill_moe_down_r16_";
  enc.dispatchIndirect(dnR16Prefix + dnSuffix,
                       {w.downM2d.p0, w.downM2d.p1, w.downM2d.meta,
                        expActBf_, expSlots_, tileBuf_, expOutBf_},
                       tileBuf_, kPrefillTileDownX * sizeof(uint32_t), sz(64));
  if (hasR32) {
    enc.dispatchIndirect(dnPrefix + dnSuffix,
                         {w.downM2d.p0, w.downM2d.p1, w.downM2d.meta,
                          expActBf_, expSlots_, tileBuf_, expOutBf_},
                         tileBuf_, (kPrefillTileR32Args + kPrefillTileDownX) * sizeof(uint32_t), sz(64));
  }

  // 7. Combine routed + shared -> branchBf_ (skipped when fused into next layer's hc_norm_q8_codes).
  if (!skipCombine)
    enc.dispatchThreads("prefill_moe_combine", {expOutBf_, routeW_, sharedOutBf_, sharedGate_, branchBf_},
                        sz(512u, rows), sz(256, 1));
}

void Prefill::ple(Encoder &enc, uint32_t pos0, uint32_t rows) {
  const LayerWeights &w = eng_.layers[1];
  const auto *tokens = reinterpret_cast<const uint32_t *>(allTokens_.host) + pos0;
  const auto back = [&](uint32_t r, uint32_t n) { return pos0 + r >= n ? tokens[int64_t(r) - n] : Engine::kPleNone; };
  constexpr uint32_t kBatch = 64;
  dispatch_apply(ceilDiv(rows, kBatch), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
    for (uint32_t r = uint32_t(b) * kBatch; r < std::min(rows, uint32_t(b + 1) * kBatch); ++r)
      eng_.pleLookUp(tokens[r], back(r, 1), back(r, 2), pleEntries_.host + uint64_t(r) * kPleBlocks * kPleBlockBytes);
  });
  enc.dispatchThreads("prefill_ple_decode", {pleEntries_, pleRows_}, sz(kPleBlocks, rows), sz(kPleBlocks, 1));
  const I8ActViews act{i8Codes_, i8Scales_, i8Terms_};
  dispatchPair(enc, fromDense(w.pleKey), pleK_, 8192u, fromDense(w.pleValue), pleV_, 2048u, pleRows_, rows, 2048u, &act);
  enc.dispatch("prefill_ple_gate",
               {streams_, pleK_, pleV_, w.pleKeyNorm, w.pleQueryNorm, w.pleConvNorm, pleCin_, pleGated_},
               sz(rows), sz(256));
  enc.dispatchThreads("prefill_ple_conv",
                      {streams_, pleCin_, pleGated_, w.pleTaps, eng_.s.pleHist},
                      sz(8192), sz(256), &rows, sizeof rows);
}

void Prefill::ingestChunk(Encoder &enc, uint32_t pos0, uint32_t rows, uint32_t convInHalf, uint32_t qsaPendHalf,
                          bool isFinal, bool wantCaptures, bool allRowsHead) {
  const uint32_t vocab = Engine::kVocab;
  const BufView tokChunk{allTokens_.buffer, allTokens_.offset + uint64_t(pos0) * 4ull, nullptr};
  enc.dispatchThreads("prefill_hc_init", {eng_.embedding, tokChunk, streams_}, sz(2048, rows), sz(256, 1),
                      &vocab, sizeof vocab);
  bool prevCombFused = false;
  for (uint32_t L = 0; L < Engine::kLayers; ++L) {
    if (L == 1) ple(enc, pos0, rows);
    const LayerWeights &w = eng_.layers[L];
    if (prevCombFused)
      moeCombineHcNorm(enc, w.mixerHyper, rows, w1_, w0_);
    else
      hcNorm(enc, w.mixerHyper, rows, L >= 2, w1_, w0_);
    prevCombFused = false;
    hcDownUp(enc, w.mixerHyper, rows);
    if (wantCaptures && L >= 20 && L <= 36 && (L % 4) == 0) {
      const uint32_t slot = (L - 20) / 4;
      enc.dispatchThreads("prefill_capture_rows", {xBf_, captures_}, sz(512, rows), sz(256, 1), &slot, sizeof slot);
    }
    if (w.attention)
      attention(enc, L, pos0, rows, qsaPendHalf);
    else
      gdn(enc, L, rows, convInHalf);
    if (L + 1u == Engine::kLayers && !allRowsHead) {
      if (isFinal) {
        const uint32_t lastRow = rows - 1u;
        enc.dispatchThreads("prefill_copy_last_row",
                            {streams_, branchBf_, w0_, eng_.s.streams, eng_.s.branch, eng_.s.w0},
                            sz(2048), sz(256), &lastRow, sizeof lastRow);
        eng_.mix(enc, w.ffnHyper, 1, true, eng_.s.w0, eng_.s.w1);
        eng_.moe(enc, L, 1);
      }
      break;
    }
    hcNorm(enc, w.ffnHyper, rows, true, w0_, w1_);
    hcDownUp(enc, w.ffnHyper, rows);
    const bool fuseCombHc = (L >= 1u && L + 1u < Engine::kLayers &&
                             useHcI8(eng_.layers[L + 1u].mixerHyper, rows));
    moe(enc, L, rows, fuseCombHc);
    prevCombFused = fuseCombHc;
    if (L == 0) enc.dispatchThreads("prefill_hc_combine", {streams_, branchBf_, w1_}, sz(2048, rows), sz(256, 1));
    if (L == 1 || L == 20) enc.flush();
  }
  if (allRowsHead) {
    hcNorm(enc, eng_.finalHyper, rows, true, w1_, w0_);
    hcDownUp(enc, eng_.finalHyper, rows);
  } else if (isFinal) {
    eng_.head(enc, 1);
  }
}

void Prefill::extract(const uint32_t *tokens, uint32_t count, uint32_t chunkSize,
                      const std::function<void(uint32_t pos0, uint32_t rows, const float *captures)> &onCaptures,
                      const std::function<void(uint32_t pos0, uint32_t rows, const uint16_t *logitsBf16)> &onLogits) {
  if (count == 0) throw std::runtime_error("prefill extract: empty sequence");
  if (eng_.position() != 0 || eng_.fold() != 0) throw std::runtime_error("prefill extract: requires reset engine");
  if (count > eng_.maxContext()) throw std::runtime_error("prefill extract: sequence exceeds max context");
  if (chunkSize == 0) chunkSize = kMaxChunk;
  chunkSize = std::max<uint32_t>(1u, std::min<uint32_t>(chunkSize, kMaxChunk));

  ensureTokens(count);
  std::memcpy(allTokens_.host, tokens, uint64_t(count) * sizeof(uint32_t));
  const PlaneViews outW = fromDense(eng_.output);
  if (!outW) throw std::runtime_error("prefill extract: output.weight has no DenseM2d view");

  constexpr uint32_t kHeadBatch = 64u;
  if (onLogits && !kdHeadBuf_.buffer)
    kdHeadBuf_ = eng_.gpu().alloc(uint64_t(kHeadBatch) * Engine::kVocab * 2ull, "pf-kd-head");
  const uint32_t nChunks = ceilDiv(count, chunkSize);
  std::memset(hcDone_.host, 0, 256ull);
  const uint32_t initHalf = eng_.parity() ^ 1u;
  uint32_t convInHalf = initHalf;
  uint32_t pos0 = 0;
  for (uint32_t c = 0; c < nChunks; ++c) {
    const uint32_t rows = std::min(chunkSize, count - pos0);
    {
      Encoder enc(eng_);
      ingestChunk(enc, pos0, rows, convInHalf, initHalf, false, bool(onCaptures), true);
      enc.finish();
    }
    if (onCaptures) onCaptures(pos0, rows, reinterpret_cast<const float *>(captures_.host));
    if (onLogits) {
      for (uint32_t r0 = 0; r0 < rows; r0 += kHeadBatch) {
        const uint32_t b = std::min(kHeadBatch, rows - r0);
        const BufView xSub{xBf_.buffer, xBf_.offset + uint64_t(r0) * 2048ull * 2ull, nullptr};
        Encoder enc(eng_);
        dispatchDense(enc, outW, xSub, kdHeadBuf_, b, 2048u, Engine::kVocab, false);
        enc.finish();
        onLogits(pos0 + r0, b, reinterpret_cast<const uint16_t *>(kdHeadBuf_.host));
      }
    }
    pos0 += rows;
    convInHalf ^= 1u;
  }
  eng_.setPrefillPosition(tokens, count, (nChunks & 1u) != 0);
}

std::optional<uint32_t> Prefill::ingest(const uint32_t *tokens, uint32_t count, uint32_t chunkSize,
                                        const CaptureCallback &onCaptures, uint32_t startPos,
                                        const std::function<bool()> &beforeChunk) {
  if (count == 0) throw std::runtime_error("prefill: empty prompt");
  if (startPos != eng_.position()) throw std::runtime_error("prefill: startPos != engine.position()");
  if (eng_.fold() != 0) throw std::runtime_error("prefill: expects fold() == 0");
  if (startPos >= count) throw std::runtime_error("prefill: startPos must be < count");
  if (count > eng_.maxContext()) throw std::runtime_error("prefill: prompt exceeds max context");
  if (chunkSize == 0) chunkSize = kMaxChunk;
  chunkSize = std::max<uint32_t>(1u, std::min<uint32_t>(chunkSize, kMaxChunk));

  ensureTokens(count);
  std::memcpy(allTokens_.host, tokens, uint64_t(count) * sizeof(uint32_t));

  const uint32_t rem = count - startPos;
  const uint32_t nChunks = ceilDiv(rem, chunkSize);
  std::memset(hcDone_.host, 0, 256ull);
  // Balance chunk sizes evenly (e.g. 1045 with maxChunk=1024 -> 576 + 469 instead of 1024 + 21)
  // and align cuts to multiples of 64 so no tiny tail wastes a weight read, dense 64x64 tiles stay
  // full, and 4-row sparse groups are never split across chunk boundaries.
  const uint32_t totalTiles = ceilDiv(rem, 64u);
  const bool align64 = (nChunks > 1u && (chunkSize % 64u) == 0u && totalTiles >= nChunks);
  const uint32_t baseChunk = align64 ? (totalTiles / nChunks) * 64u : (rem / nChunks);
  const uint32_t extra = align64 ? (totalTiles % nChunks) : (rem % nChunks);
  const uint32_t extraStep = align64 ? 64u : 1u;
  // Valid carried conv/qsaPending state always sits in half (eng_.parity() ^ 1u).
  const uint32_t initHalf = eng_.parity() ^ 1u;
  uint32_t convInHalf = initHalf;

  uint32_t pos0 = startPos;
  for (uint32_t c = 0; c < nChunks; ++c) {
    const bool isFinal = (c + 1u == nChunks);
    const uint32_t rows = isFinal ? (count - pos0) : (baseChunk + (c < extra ? extraStep : 0u));
    const bool needCaptures = bool(onCaptures) && (pos0 + rows + 2048u > count);
    if (beforeChunk && !beforeChunk()) return std::nullopt;
    Encoder enc(eng_);
    ingestChunk(enc, pos0, rows, convInHalf, initHalf, isFinal, needCaptures);
    if (onCaptures) onCaptures(enc, captures_, rows);
    enc.finish();
    pos0 += rows;
    convInHalf ^= 1u;
  }

  eng_.setPrefillPosition(tokens, count, (nChunks & 1u) != 0);
  return reinterpret_cast<const uint32_t *>(eng_.s.argmax.host)[0];
}

} // namespace q4e
