// One step of the target model over a tree of rows (docs/spec/hc_ple_moe_head.md §2.3).
#include "encoder.hpp"
#include "types.h"

#include <stdexcept>

namespace q4e {

namespace {
MTLSize size(NSUInteger x, NSUInteger y = 1) { return MTLSizeMake(x, y, 1); }

uint32_t denseM2dSplits(uint32_t K, uint32_t N) {
  const uint32_t colTiles = N / 32;
  const uint32_t groups = K / 32;
  uint32_t splits = 1;
  while (splits * 2 <= groups / 16 && colTiles * splits < 256) splits *= 2;
  return splits;
}

enum class XType { F32, BF16 };

void denseMatmul(Engine &eng, Encoder &enc, const Weight &w, BufView x, XType xType, BufView y, uint32_t rows,
                 uint32_t xStride, uint32_t yStride, bool round) {
  const uint32_t splits = denseM2dSplits(w.K, w.N);
  DenseM2dArgs a{};
  a.K = w.K;
  a.N = w.N;
  a.rows = rows;
  a.xStride = xStride;
  a.yStride = yStride;
  a.round = round;
  a.splits = splits;
  a.p1Off = w.m2d.p1Off;
  a.metaOff = w.m2d.metaOff;
  const std::string k = "dense_m2d_" + std::to_string(uint32_t(w.t->type)) +
                        (xType == XType::BF16 ? "_bf" : "_f32") + (rows <= 8 ? "_r8" : "_r16");
  enc.dispatch(k, {w.m2d.buf, x, y, eng.s.m2dPartials, eng.s.m2dCounters}, size(w.N / 32, splits), size(256), &a,
               sizeof a);
}

struct DenseOutput {
  const Weight &w;
  BufView y;
};

template <size_t Count>
void denseM2dMulti(Encoder &enc, const DenseOutput (&outs)[Count], BufView xBf, uint32_t rows) {
  static_assert(Count == 2 || Count == 3, "only pair and triple kernels exist");
  MultiM2dArgs a{};
  a.K = outs[0].w.K;
  a.rows = rows;
  a.xStride = outs[0].w.K;
  uint32_t tgs = 0;
  std::string k = Count == 2 ? "dense_m2d_pair" : "dense_m2d_triple";
  for (size_t idx = 0; idx < Count; ++idx) {
    const DenseOutput &o = outs[idx];
    a.N[idx] = o.w.N;
    a.yStride[idx] = o.w.N;
    a.round[idx] = 1;
    a.p1Off[idx] = o.w.m2d.p1Off;
    a.metaOff[idx] = o.w.m2d.metaOff;
    tgs += o.w.N / 32;
    k += "_" + std::to_string(uint32_t(o.w.t->type));
  }
  k += rows <= 8 ? "_bf_r8" : "_bf_r16";
  if constexpr (Count == 2)
    enc.dispatch(k, {outs[0].w.m2d.buf, outs[0].y, outs[1].w.m2d.buf, outs[1].y, xBf}, size(tgs), size(256), &a,
                 sizeof a);
  else
    enc.dispatch(k,
                 {outs[0].w.m2d.buf, outs[0].y, outs[1].w.m2d.buf, outs[1].y, outs[2].w.m2d.buf, outs[2].y, xBf},
                 size(tgs), size(256), &a, sizeof a);
}

// Whether the step before committed rows other than its first ones, so that their keys and values must move.
bool movesRows(const StepTree &t) {
  for (uint32_t d = 0; d < t.fold; ++d)
    if (t.folded[d] != d) return true;
  return false;
}
} // namespace

void Engine::reset() {
  history_.clear();
  pending_.clear();
  folded_.clear();
  position_ = fold_ = 0;
  open_ = false;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu_->queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    auto zeroBuf = [&](BufView v, NSUInteger len = 0) {
      if (!v.buffer) return;
      id<MTLBuffer> b = (id<MTLBuffer>)v.buffer;
      const NSUInteger n = len ? len : (b.length - v.offset);
      if (n > 0) [blit fillBuffer:b range:NSMakeRange(v.offset, n) value:0];
    };
    for (LayerState &st : state) {
      zeroBuf(st.S);
      zeroBuf(st.conv);
      zeroBuf(st.qsaPending);
    }
    zeroBuf(s.pleHist, 9 * 8192 * 4);
    zeroBuf(s.hcDone);
    zeroBuf(s.routeDone);
    zeroBuf(s.m2dCounters);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);
  }
}

void Engine::setPrefillPosition(const uint32_t *tokens, uint32_t count, bool flipParity) {
  if (open_) throw std::runtime_error("setPrefillPosition() with an open step");
  if (count > maxContext_)
    throw std::runtime_error("prefill count " + std::to_string(count) + " exceeds maxContext " +
                             std::to_string(maxContext_));
  history_.assign(tokens, tokens + count);
  pending_.clear();
  folded_.clear();
  position_ = count;
  fold_ = 0;
  if (flipParity) parity_ ^= 1;
  open_ = false;
}

void Engine::flushPending() {
  if (open_) throw std::runtime_error("flushPending() with an open step");
  if (fold_ == 0) return;
  StepTree t{};
  t.rows = 0;
  t.position = position_;
  t.fold = fold_;
  for (uint32_t d = 0; d < fold_; ++d) t.folded[d] = folded_[d];

  constexpr uint64_t kConvHalfBytes = 3ull * 8192 * 2;
  constexpr uint64_t kQsaPendHalfBytes = uint64_t(kQsaPending) * kQsaDim * 2;
  Encoder enc(*this);
  enc.dispatchThreads("ple_commit", {s.pleHist, s.pleCin}, size(8192), size(256), &t, sizeof t);
  for (uint32_t L = 0; L < kLayers; ++L) {
    const LayerWeights &w = layers[L];
    const LayerState &st = state[L];
    if (w.attention) {
      if (movesRows(t))
        enc.dispatchThreads("attn_commit", {st.kCodes, st.kScales, st.vCodes, st.vScales}, size(512), size(256), &t,
                            sizeof t);
      if (maxContext_ > kQsaThreshold) {
        const BufView qsaPendIn{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(parity_ ^ 1) * kQsaPendHalfBytes,
                                nullptr};
        const BufView qsaPendOut{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(parity_) * kQsaPendHalfBytes,
                                 nullptr};
        enc.dispatch("qsa_commit_dense",
                     {qsaPendIn, qsaPendOut, st.qsaKeyTape[parity_ ^ 1], st.qsaIndex, w.qsaKNorm, invFreq}, size(1),
                     size(kQsaDim), &t, sizeof t);
      }
    } else {
      const BufView convIn{st.conv.buffer, st.conv.offset + uint64_t(parity_ ^ 1) * kConvHalfBytes, nullptr};
      const BufView convOut{st.conv.buffer, st.conv.offset + uint64_t(parity_) * kConvHalfBytes, nullptr};
      enc.dispatch(t.fold > 8 ? "gdn_fused_r16" : "gdn_fused_r8",
                   {st.S, convIn, convOut, st.tape[parity_ ^ 1], st.tape[parity_], s.P, s.BA, w.ssmConv, w.ssmA,
                    w.ssmDtBias, w.ssmNorm, s.hOutBf16},
                   size(32), size(256), &t, sizeof t);
    }
  }
  enc.finish();
  parity_ ^= 1;
  fold_ = 0;
  folded_.clear();
}

void Engine::saveSnapshot(Snapshot &snap) {
  if (open_) throw std::runtime_error("saveSnapshot() with an open step");
  if (fold_ > 0) flushPending();
  if (snap.S.empty()) {
    for (const LayerState &st : state) {
      if (st.S.buffer) snap.S.push_back(gpu_->allocScratch([(id<MTLBuffer>)st.S.buffer length] - st.S.offset, "snap-S"));
      if (st.conv.buffer)
        snap.conv.push_back(gpu_->allocScratch([(id<MTLBuffer>)st.conv.buffer length] - st.conv.offset, "snap-conv"));
      if (st.qsaPending.buffer)
        snap.qsaPending.push_back(
            gpu_->allocScratch([(id<MTLBuffer>)st.qsaPending.buffer length] - st.qsaPending.offset, "snap-qsa-pend"));
    }
    snap.pleHist = gpu_->allocScratch(9 * 8192 * 4, "snap-ple-hist");
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu_->queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    auto copyBuf = [&](BufView src, BufView dst, NSUInteger len = 0) {
      id<MTLBuffer> sb = (id<MTLBuffer>)src.buffer;
      id<MTLBuffer> db = (id<MTLBuffer>)dst.buffer;
      const NSUInteger n = len ? len : (sb.length - src.offset);
      if (n > 0) [blit copyFromBuffer:sb sourceOffset:src.offset toBuffer:db destinationOffset:dst.offset size:n];
    };
    size_t iS = 0, iConv = 0, iQsa = 0;
    for (const LayerState &st : state) {
      if (st.S.buffer) copyBuf(st.S, snap.S[iS++]);
      if (st.conv.buffer) copyBuf(st.conv, snap.conv[iConv++]);
      if (st.qsaPending.buffer) copyBuf(st.qsaPending, snap.qsaPending[iQsa++]);
    }
    copyBuf(s.pleHist, snap.pleHist, 9 * 8192 * 4);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);
  }
  snap.tokens = history_;
  snap.parity = parity_;
}

void Engine::restoreSnapshot(const Snapshot &snap) {
  if (open_) throw std::runtime_error("restoreSnapshot() with an open step");
  if (!snap.valid()) throw std::runtime_error("restoreSnapshot() with empty snapshot");
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gpu_->queue() commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    auto copyBuf = [&](BufView src, BufView dst, NSUInteger len = 0) {
      id<MTLBuffer> sb = (id<MTLBuffer>)src.buffer;
      id<MTLBuffer> db = (id<MTLBuffer>)dst.buffer;
      const NSUInteger n = len ? len : (db.length - dst.offset);
      if (n > 0) [blit copyFromBuffer:sb sourceOffset:src.offset toBuffer:db destinationOffset:dst.offset size:n];
    };
    size_t iS = 0, iConv = 0, iQsa = 0;
    for (LayerState &st : state) {
      if (st.S.buffer) copyBuf(snap.S[iS++], st.S);
      if (st.conv.buffer) copyBuf(snap.conv[iConv++], st.conv);
      if (st.qsaPending.buffer) copyBuf(snap.qsaPending[iQsa++], st.qsaPending);
    }
    copyBuf(snap.pleHist, s.pleHist, 9 * 8192 * 4);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);
  }
  history_ = snap.tokens;
  pending_.clear();
  folded_.clear();
  position_ = uint32_t(snap.tokens.size());
  fold_ = 0;
  parity_ = snap.parity;
  open_ = false;
}

void Engine::begin(const uint32_t *tokens, uint32_t rows, const int32_t *parents) {
  if (open_) throw std::runtime_error("a step needs accept() after the previous one");
  if (rows == 0 || rows > kMaxRows) throw std::runtime_error("a step takes 1 to 16 rows");
  if (position_ + rows > maxContext_)
    throw std::runtime_error("context " + std::to_string(position_ + rows) + " exceeds maxContext " +
                             std::to_string(maxContext_));
  StepTree t{};
  t.rows = rows;
  t.position = position_;
  t.fold = fold_;
  for (uint32_t d = 0; d < fold_; ++d) t.folded[d] = folded_[d];
  for (uint32_t r = 0; r < rows; ++r) {
    const int32_t p = parents ? parents[r] : int32_t(r) - 1;
    if (r == 0 ? p != -1 : p < 0 || p >= int32_t(r))
      throw std::runtime_error("a step's row 0 is its root and every other row's parent comes before it");
    t.depth[r] = r == 0 ? 0 : t.depth[p] + 1;
    for (uint32_t d = 0; d < t.depth[r]; ++d) t.path[r][d] = t.path[p][d];
    t.path[r][t.depth[r]] = r;
  }
  auto *tok = reinterpret_cast<uint32_t *>(s.tokens.host);
  std::copy(tokens, tokens + rows, tok);
  step_ = t;
  pending_.assign(tokens, tokens + rows);
  open_ = true;
}

void Engine::encode(Encoder &enc, const uint32_t *tokens, uint32_t rows, const int32_t *parents) {
  begin(tokens, rows, parents);
  embed(enc, rows);
  auto canFuseHcQ8 = [](const HyperWeights &h) { return h.inject.buffer != nil && h.down.t->type == GgmlType::Q8_0; };
  bool prevFused = false;
  for (uint32_t L = 0; L < kLayers; ++L) {
    const bool skipComb = (L >= 1u) && canFuseHcQ8(L + 1u < kLayers ? layers[L + 1u].mixerHyper : finalHyper);
    layer(enc, L, rows, prevFused, skipComb);
    prevFused = skipComb;
    if (L == 1) enc.flush(); // the GPU runs two layers (about 1.4 ms) while the CPU encodes the other 38 (about 0.35 ms)
  }
  head(enc, rows, prevFused);
}

std::vector<uint32_t> Engine::forward(const uint32_t *tokens, uint32_t rows, const int32_t *parents) {
  Encoder enc(*this);
  encode(enc, tokens, rows, parents);
  gpuSeconds_ = enc.finish();
  encodeSeconds_ = enc.encodeSeconds();
  const auto *am = reinterpret_cast<const uint32_t *>(s.argmax.host);
  return {am, am + rows};
}

void Engine::accept(uint32_t count) {
  std::vector<uint32_t> path(count);
  for (uint32_t d = 0; d < count; ++d) path[d] = d;
  accept(path);
}

void Engine::accept(const std::vector<uint32_t> &path) {
  if (!open_) throw std::runtime_error("accept() without a step");
  const uint32_t n = uint32_t(path.size());
  if (n) {
    const uint32_t last = path.back();
    bool ok = n <= step_.rows && last < step_.rows && step_.depth[last] + 1 == n;
    for (uint32_t d = 0; ok && d < n; ++d) ok = step_.path[last][d] == path[d];
    if (!ok) throw std::runtime_error("accept() takes a path of the last step's rows from row 0");
  }
  for (uint32_t r : path) history_.push_back(pending_[r]);
  position_ += n;
  fold_ = n;
  folded_ = path;
  parity_ ^= 1;
  open_ = false;
}

void Engine::embed(Encoder &enc, uint32_t rows) {
  const uint32_t vocab = kVocab;
  enc.dispatchThreads("hc_init", {embedding, s.tokens, s.streams}, size(2048, rows), size(256), &vocab,
                      sizeof vocab);
}

void Engine::layer(Encoder &enc, uint32_t L, uint32_t rows, bool fusePrevMoe, bool skipMoeCombine) {
  if (L == 1) ple(enc, rows);
  blocks(enc, L, rows, fusePrevMoe, skipMoeCombine);
}

void Engine::blocks(Encoder &enc, uint32_t L, uint32_t rows, bool fusePrevMoe, bool skipMoeCombine) {
  const LayerWeights &w = layers[L];
  // Mixer mix: combines the previous FFN's branch (layer 0's was combined on its own).
  mix(enc, w.mixerHyper, rows, L >= 2, s.w1, s.w0, fusePrevMoe);
  if (L >= 20 && L <= 36 && L % 4 == 0) {
    const uint32_t slot = (L - 20) / 4;
    enc.dispatchThreads("capture_rows", {s.xBf16, s.captures}, size(2048, rows), size(256), &slot, sizeof slot);
  }
  if (w.attention)
    attention(enc, L, rows);
  else
    gdn(enc, L, rows);
  mix(enc, w.ffnHyper, rows, true, s.w0, s.w1);
  moe(enc, L, rows, skipMoeCombine);
  if (L == 0) enc.dispatchThreads("hc_combine", {s.streams, s.branch, s.w1}, size(2048, rows), size(256));
}

// Mix into s.xBf16; with combine, s.branch * wPrev is added into the streams first.
void Engine::mix(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew,
                 bool fuseMoeCombine) {
  if (fuseMoeCombine && h.inject.buffer && h.down.t->type == GgmlType::Q8_0) {
    enc.dispatch("moe_combine_hc_norm_q8_1bwl",
                 {s.streams, h.norm, h.inject, s.n, wNew, s.expOutBf16, s.routeWeights, wPrev, s.hcWPart, s.hcDone},
                 size(rows, 4), size(256));
  } else {
    const HcNormArgs a{combine, h.inject.buffer != nil};
    const char *hcKern = (h.inject.buffer && h.down.t->type == GgmlType::Q8_0) ? "hc_norm_q8_1bwl" : "hc_norm_f32_1bwl";
    enc.dispatch(hcKern, {s.streams, h.norm, h.inject.buffer ? h.inject : s.n, s.n, wNew, s.branch, wPrev, s.hcWPart, s.hcDone},
                 size(rows, 4), size(256), &a, sizeof a);
  }

  DenseM2dArgs da{};
  da.K = h.down.K;
  da.N = h.down.N;
  da.rows = rows;
  da.xStride = 8192;
  da.yStride = 256;
  da.splits = 4;
  da.p1Off = h.down.m2d.p1Off;
  da.metaOff = h.down.m2d.metaOff;
  const std::string dk =
      "dense_m2d_hc_down_low_" + std::to_string(uint32_t(h.down.t->type)) + (rows <= 8 ? "_r8" : "_r16");
  enc.dispatch(dk, {h.down.m2d.buf, s.n, s.lowBf16, s.m2dPartials, s.m2dCounters}, size(h.down.N / 32, da.splits),
               size(256), &da, sizeof da);

  DenseM2dArgs ua{};
  ua.K = h.up.K;
  ua.N = h.up.N;
  ua.rows = rows;
  ua.xStride = 256;
  ua.yStride = 2048;
  ua.splits = 1;
  ua.p1Off = h.up.m2d.p1Off;
  ua.metaOff = h.up.m2d.metaOff;
  const std::string uk =
      "dense_m2d_hc_up_mix_" + std::to_string(uint32_t(h.up.t->type)) + (rows <= 8 ? "_r8" : "_r16");
  enc.dispatch(uk, {h.up.m2d.buf, s.lowBf16, s.n, s.xBf16}, size(64), size(256), &ua, sizeof ua);
}

void Engine::gdn(Encoder &enc, uint32_t L, uint32_t rows) {
  const LayerWeights &w = layers[L];
  const LayerState &st = state[L];
  const BufView tape = st.tape[parity_], prev = st.tape[parity_ ^ 1];
  if (w.betaAlpha.t->type == GgmlType::Q8_0 &&
      (w.qkvGate.t->type == GgmlType::Q5_K || w.qkvGate.t->type == GgmlType::IQ4_XS)) {
    denseM2dMulti(enc, {{w.qkvGate, s.P}, {w.betaAlpha, s.BA}}, s.xBf16, rows);
  } else {
    denseMatmul(*this, enc, w.qkvGate, s.xBf16, XType::BF16, s.P, rows, 2048, 12288, true);
    denseMatmul(*this, enc, w.betaAlpha, s.xBf16, XType::BF16, s.BA, rows, 2048, 64, true);
  }
  constexpr uint64_t kConvHalfBytes = 3ull * 8192 * 2;
  const BufView convIn{st.conv.buffer, st.conv.offset + uint64_t(parity_ ^ 1) * kConvHalfBytes, nullptr};
  const BufView convOut{st.conv.buffer, st.conv.offset + uint64_t(parity_) * kConvHalfBytes, nullptr};
  const bool wide = rows > 8 || step_.fold > 8;
  enc.dispatch(wide ? "gdn_fused_r16" : "gdn_fused_r8",
               {st.S, convIn, convOut, prev, tape, s.P, s.BA, w.ssmConv, w.ssmA, w.ssmDtBias, w.ssmNorm, s.hOutBf16},
               size(32), size(256), &step_, sizeof step_);
  denseMatmul(*this, enc, w.ssmOut, s.hOutBf16, XType::BF16, s.branch, rows, 4096, 2048, true);
}

void Engine::attention(Encoder &enc, uint32_t L, uint32_t rows) {
  const LayerWeights &w = layers[L];
  const LayerState &st = state[L];
  if (movesRows(step_))
    enc.dispatchThreads("attn_commit", {st.kCodes, st.kScales, st.vCodes, st.vScales}, size(512), size(256), &step_,
                        sizeof step_);
  const GgmlType qt = w.q.t->type, kt = w.k.t->type, vt = w.v.t->type;
  const bool qkvCombo =
      (qt == GgmlType::Q5_K && kt == GgmlType::Q6_K && vt == GgmlType::Q8_0) ||
      (qt == GgmlType::IQ4_XS && kt == GgmlType::Q6_K && vt == GgmlType::Q8_0) ||
      (qt == GgmlType::IQ4_XS && kt == GgmlType::Q5_K && vt == GgmlType::Q6_K) ||
      (qt == GgmlType::IQ4_XS && kt == GgmlType::Q6_K && vt == GgmlType::Q6_K);
  if (qkvCombo) {
    denseM2dMulti(enc, {{w.q, s.Q}, {w.k, s.K}, {w.v, s.V}}, s.xBf16, rows);
  } else {
    denseMatmul(*this, enc, w.q, s.xBf16, XType::BF16, s.Q, rows, 2048, 8192, true);
    denseMatmul(*this, enc, w.k, s.xBf16, XType::BF16, s.K, rows, 2048, 512, true);
    denseMatmul(*this, enc, w.v, s.xBf16, XType::BF16, s.V, rows, 2048, 512, true);
  }
  enc.dispatch("attn_prepare",
               {s.Q, s.K, s.V, w.qNorm, w.kNorm, invFreq, s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales},
               size(rows, 18), size(32), &step_, sizeof step_);

  // QSA indexer bookkeeping (when maxContext_ can reach kQsaThreshold) and block selection (position >= 2051).
  uint32_t maxDepth = 0;
  for (uint32_t r = 0; r < rows; ++r) maxDepth = std::max(maxDepth, step_.depth[r]);
  const bool sparse = (step_.position + maxDepth) >= kQsaThreshold;
  const bool needQsa = maxContext_ > kQsaThreshold;
  constexpr uint64_t kQsaPendHalfBytes = uint64_t(kQsaPending) * kQsaDim * 2;
  const BufView qsaPendIn{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(parity_ ^ 1) * kQsaPendHalfBytes,
                          nullptr};
  const BufView qsaPendOut{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(parity_) * kQsaPendHalfBytes,
                           nullptr};
  const BufView qsaPrevTape = st.qsaKeyTape[parity_ ^ 1];
  const BufView qsaCurTape = st.qsaKeyTape[parity_];

  if (!sparse) {
    if (needQsa) {
      // Single-dispatch fused 8-way K-split N=32 matmul2d (tg 0..31) + previous-step commit (tg 32).
      enc.dispatch(rows <= 8 ? "qsa_proj_k_commit_s8_r8" : "qsa_proj_k_commit_s8_r16",
                   {w.qsaKProj, s.xBf16, s.attnPart, s.m2dCounters, qsaPendIn, qsaPendOut, qsaPrevTape,
                    qsaCurTape, st.qsaIndex, w.qsaKNorm, invFreq},
                   size(33), size(128), &step_, sizeof step_);
    }
    // The deepest row's last token is at most position + maxDepth (< 2051 -> <= 33 splits).
    const uint32_t splits = (step_.position + maxDepth) / kAttnSplit + 1;
    if (splits == 1) {
      enc.dispatch("attn_decode_gqa8_direct",
                   {s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales, s.Q, s.gOutBf16},
                   MTLSizeMake(rows, 2, 1), size(256), &step_, sizeof step_);
    } else {
      enc.dispatch("attn_decode_gqa8", {s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales, s.attnPart},
                   MTLSizeMake(rows, 2, splits), size(256), &step_, sizeof step_);
      enc.dispatch("attn_combine_f4", {s.attnPart, s.Q, s.gOutBf16}, size(rows, 16), size(32), &step_, sizeof step_);
    }
  } else {
    // 4-way K-split full N=32 matmul2d using s.attnPart as temp scratch, reduced in qsa_prep_commit_s4.
    enc.dispatch(rows <= 8 ? "qsa_proj_qk_m2d_s4_r8" : "qsa_proj_qk_m2d_s4_r16",
                 {w.qsaQProj, w.qsaKProj, s.xBf16, s.attnPart}, size(20, 4), size(256), &rows, sizeof rows);
    enc.dispatch(rows <= 8 ? "qsa_prep_commit_s4_r8" : "qsa_prep_commit_s4_r16",
                 {qsaPendIn, qsaPendOut, qsaPrevTape, qsaCurTape, s.attnPart, st.qsaIndex, s.qsaBlockKeys, s.qsaQBf,
                  w.qsaKNorm, w.qsaQNorm, invFreq},
                 size(1 + rows * kQsaHeads), size(kQsaDim), &step_, sizeof step_);
    QsaStepArgs sa{};
    sa.step = step_;
    sa.qa.maskWords = maxQsaMaskWords_;
    sa.qa.historyBlocks = step_.position / kQsaBlock;
    sa.qa.maxComplete = (step_.position + maxDepth + 1) / kQsaBlock;
    sa.qa.scoreStride = maxQsaBlocks_;
    // Constant across row counts so tree rows stay bit-identical to chain rows.
    sa.qa.blocksPerSplit = kQsaBlocksPerSplit;
    const uint32_t numHistTiles = (sa.qa.historyBlocks + 63) / 64;
    enc.dispatch(rows <= 8 ? "qsa_score_r8" : "qsa_score_r16",
                 {s.qsaQBf, st.qsaIndex, s.qsaBlockKeys, s.qsaScores}, size(numHistTiles + 1), size(256), &sa,
                 sizeof sa);
    enc.dispatch("qsa_select_compact", {s.qsaScores, s.qsaMask, s.qsaList, s.qsaCounts}, size(rows), size(256), &sa,
                 sizeof sa);
    const uint32_t maxSelected = std::min<uint32_t>(sa.qa.maxComplete, kQsaTopBlocks) + 1;
    const uint32_t qsaSplits = (maxSelected + sa.qa.blocksPerSplit - 1) / sa.qa.blocksPerSplit;
    enc.dispatch("attn_decode_qsa_m2d_b16",
                 {s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales, s.qsaList, s.qsaCounts, s.attnPart},
                 MTLSizeMake(rows, 2, qsaSplits), size(256), &sa, sizeof sa);
    enc.dispatch("attn_combine_qsa_f4", {s.attnPart, s.Q, s.qsaCounts, s.gOutBf16}, size(rows, 16), size(32),
                 &sa.qa, sizeof sa.qa);
  }
  denseMatmul(*this, enc, w.o, s.gOutBf16, XType::BF16, s.branch, rows, 4096, 2048, true);
}

// Slots row*9 + r: ranks 0..7 are routed experts, slot 8 the shared expert.
void Engine::moe(Encoder &enc, uint32_t L, uint32_t rows, bool skipCombine) {
  const LayerWeights &w = layers[L];
  const BufView ids = at(s.ids, uint64_t(L) * kMaxRows * 9);
  const BufView routerLogits = at(s.routerLogits, uint64_t(L) * kMaxRows * 256);
  enc.dispatch(rows <= 8 ? "moe_router_route_group_m2d_r8" : "moe_router_route_group_m2d_r16",
               {w.routerBf16, w.sharedGate, routerLogits, ids, s.routeWeights, s.xBf16, s.groups, s.routeDone},
               size(32), size(256), &rows, sizeof rows);
  enc.moeM2dChained(w.gateM2d, w.upM2d, w.downM2d, w.gateSharedM2d, w.upSharedM2d, w.downSharedM2d,
                    s.xBf16, s.expActBf16, s.expOutBf16, s.groups);
  if (!skipCombine)
    enc.dispatchThreads("moe_combine_bf16", {s.expOutBf16, s.routeWeights, s.branch}, size(512, rows), size(256));
}

void Engine::pleLookUp(uint32_t token, uint32_t back1, uint32_t back2, uint8_t *out) const {
  const bool cut1 = back1 == kPleNone || back1 == ple_.eos;
  const bool cut2 = cut1 || back2 == kPleNone || back2 == ple_.eos;
  const uint64_t h2 = (token * ple_.mult[0]) ^ ((cut1 ? ple_.eos : back1) * ple_.mult[1]);
  const uint64_t h3 = h2 ^ ((cut2 ? ple_.eos : back2) * ple_.mult[2]);
  constexpr uint32_t kHead = kPleBlocks / 16 * kPleBlockBytes;
  for (uint32_t g = 0; g < 16; ++g)
    std::memcpy(out + g * kHead, ple_.table + ((g < 8 ? h2 : h3) % ple_.vocab[g] + ple_.offset[g]) * kHead, kHead);
}

void Engine::ple(Encoder &enc, uint32_t rows) {
  const LayerWeights &w = layers[1];
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t depth = step_.depth[r];
    const auto back = [&](uint32_t n) {
      if (n <= depth) return pending_[step_.path[r][depth - n]];
      return n - depth <= history_.size() ? history_[history_.size() - (n - depth)] : kPleNone;
    };
    pleLookUp(pending_[r], back(1), back(2), s.pleEntries.host + r * kPleBlocks * kPleBlockBytes);
  }
  // Commits the previous step's accepted rows into the conv history first.
  enc.dispatchThreads("ple_commit", {s.pleHist, s.pleCin}, size(8192), size(256), &step_, sizeof step_);
  enc.dispatchThreads("ple_decode", {s.pleEntries, s.pleRows}, size(kPleBlocks, rows), size(kPleBlocks));
  denseMatmul(*this, enc, w.pleKey, s.pleRows, XType::F32, s.pleK, rows, 2048, 8192, true);
  denseMatmul(*this, enc, w.pleValue, s.pleRows, XType::F32, s.pleV, rows, 2048, 2048, true);
  enc.dispatch("ple_gate",
               {s.streams, s.pleK, s.pleV, w.pleKeyNorm, w.pleQueryNorm, w.pleConvNorm, s.pleCin, s.pleGated},
               size(rows), size(256));
  enc.dispatchThreads("ple_conv", {s.streams, s.pleCin, s.pleGated, w.pleTaps, s.pleHist}, size(8192, rows),
                      size(256), &step_, sizeof step_);
}

void Engine::head(Encoder &enc, uint32_t rows, bool fuseMoeCombine) {
  const uint32_t vocab = kVocab;
  mix(enc, finalHyper, rows, true, s.w1, s.w0, fuseMoeCombine);
  denseMatmul(*this, enc, output, s.xBf16, XType::BF16, s.logits, rows, 2048, kVocab, false);
  enc.dispatch("argmax_rows_v4", {s.logits, s.argmax}, size(rows), size(1024), &vocab, sizeof vocab);
}

} // namespace q4e
