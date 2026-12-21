// One step of the target model over a tree of rows (docs/spec/hc_ple_moe_head.md §2.3).
#include "encoder.hpp"
#include "types.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q4e {

namespace {
MTLSize size(NSUInteger x, NSUInteger y = 1) { return MTLSizeMake(x, y, 1); }

bool denseSupportedSplitType(uint32_t type) {
  return type == GGML_F32 || type == GGML_BF16 || type == GGML_Q8_0 || type == GGML_Q4_K || type == GGML_Q5_K ||
         type == GGML_Q6_K || type == GGML_IQ4_XS;
}

bool denseFusedEnabled() {
  static const bool noFuse = std::getenv("Q4E_NO_FUSE") && std::getenv("Q4E_NO_FUSE")[0] == '1';
  static const bool vecMatmul = std::getenv("Q4E_VECTOR_MATMUL") && std::getenv("Q4E_VECTOR_MATMUL")[0] == '1';
  return !noFuse && !vecMatmul;
}

bool denseTileEnabled() {
  static const bool noTile = std::getenv("Q4E_NO_TILE") && std::getenv("Q4E_NO_TILE")[0] == '1';
  return !noTile;
}

bool denseM2dEnabled() {
  static const bool noM2d = std::getenv("Q4E_NO_M2D") && std::getenv("Q4E_NO_M2D")[0] == '1';
  static const bool vecMatmul = std::getenv("Q4E_VECTOR_MATMUL") && std::getenv("Q4E_VECTOR_MATMUL")[0] == '1';
  return !noM2d && !vecMatmul;
}

bool denseM2dXbfReady() {
  static const bool noFuseMix = std::getenv("Q4E_NO_FUSE_MIX") && std::getenv("Q4E_NO_FUSE_MIX")[0] == '1';
  static const bool noSingle = std::getenv("Q4E_NO_SINGLE_SPLIT") && std::getenv("Q4E_NO_SINGLE_SPLIT")[0] == '1';
  return !noFuseMix && denseTileEnabled() && !noSingle;
}

uint32_t denseM2dSplits(uint32_t K, uint32_t N) {
  if (K == 8192 && N == 256) return 4;
  const uint32_t colTiles = N / 32;
  const uint32_t groups = K / 32;
  uint32_t splits = 1;
  while (splits * 2 <= groups / 16 && colTiles * splits < 256) splits *= 2;
  return splits;
}

void denseM2dSingle(Engine &eng, Encoder &enc, const Weight &w, BufView xBf, BufView xF32, bool useBf, BufView y,
                    uint32_t rows, uint32_t xStride, uint32_t yStride, uint32_t round, bool accumulate = false) {
  const uint32_t splits = denseM2dSplits(w.K, w.N);
  DenseM2dArgs a{};
  a.K = w.K;
  a.N = w.N;
  a.rows = rows;
  a.xStride = xStride;
  a.yStride = yStride;
  a.accumulate = accumulate;
  a.round = round;
  a.splits = splits;
  a.p1Off = w.m2d.p1Off;
  a.metaOff = w.m2d.metaOff;
  const std::string k =
      "dense_m2d_" + std::to_string(uint32_t(w.t->type)) + (useBf ? "_bf" : "_f32") + (rows <= 8 ? "_r8" : "_r16");
  enc.dispatch(k, {w.m2d.buf, useBf ? xBf : xF32, xF32, y, eng.s.m2dPartials, eng.s.m2dCounters},
               size(w.N / 32, splits), size(256), &a, sizeof a);
}

void denseM2dPair(Encoder &enc, const Weight &w0, BufView y0, uint32_t y0Stride, bool r0, const Weight &w1, BufView y1,
                  uint32_t y1Stride, bool r1, BufView xBf, BufView xF32, bool useBf, uint32_t rows, uint32_t xStride) {
  MultiM2dArgs a{};
  a.K = w0.K;
  a.rows = rows;
  a.xStride = xStride;
  a.N[0] = w0.N;
  a.N[1] = w1.N;
  a.yStride[0] = y0Stride;
  a.yStride[1] = y1Stride;
  a.round[0] = r0;
  a.round[1] = r1;
  a.p1Off[0] = w0.m2d.p1Off;
  a.p1Off[1] = w1.m2d.p1Off;
  a.metaOff[0] = w0.m2d.metaOff;
  a.metaOff[1] = w1.m2d.metaOff;
  const uint32_t tgs = w0.N / 32 + w1.N / 32;
  const std::string k = "dense_m2d_pair_" + std::to_string(uint32_t(w0.t->type)) + "_" +
                        std::to_string(uint32_t(w1.t->type)) + (useBf ? "_bf" : "_f32") + (rows <= 8 ? "_r8" : "_r16");
  enc.dispatch(k, {w0.m2d.buf, y0, w1.m2d.buf, y1, useBf ? xBf : xF32, xF32}, size(tgs), size(256), &a, sizeof a);
}

void denseM2dTriple(Encoder &enc, const Weight &w0, BufView y0, uint32_t y0Stride, bool r0, const Weight &w1,
                    BufView y1, uint32_t y1Stride, bool r1, const Weight &w2, BufView y2, uint32_t y2Stride, bool r2,
                    BufView xBf, BufView xF32, bool useBf, uint32_t rows, uint32_t xStride) {
  MultiM2dArgs a{};
  a.K = w0.K;
  a.rows = rows;
  a.xStride = xStride;
  a.N[0] = w0.N;
  a.N[1] = w1.N;
  a.N[2] = w2.N;
  a.yStride[0] = y0Stride;
  a.yStride[1] = y1Stride;
  a.yStride[2] = y2Stride;
  a.round[0] = r0;
  a.round[1] = r1;
  a.round[2] = r2;
  a.p1Off[0] = w0.m2d.p1Off;
  a.p1Off[1] = w1.m2d.p1Off;
  a.p1Off[2] = w2.m2d.p1Off;
  a.metaOff[0] = w0.m2d.metaOff;
  a.metaOff[1] = w1.m2d.metaOff;
  a.metaOff[2] = w2.m2d.metaOff;
  const uint32_t tgs = w0.N / 32 + w1.N / 32 + w2.N / 32;
  const std::string k = "dense_m2d_triple_" + std::to_string(uint32_t(w0.t->type)) + "_" +
                        std::to_string(uint32_t(w1.t->type)) + "_" + std::to_string(uint32_t(w2.t->type)) +
                        (useBf ? "_bf" : "_f32") + (rows <= 8 ? "_r8" : "_r16");
  enc.dispatch(k, {w0.m2d.buf, y0, w1.m2d.buf, y1, w2.m2d.buf, y2, useBf ? xBf : xF32, xF32}, size(tgs), size(256),
               &a, sizeof a);
}

void denseMatmulPair(Encoder &enc, const Weight &w0, BufView y0, uint32_t y0Stride, bool r0,
                     const Weight &w1, BufView y1, uint32_t y1Stride, bool r1,
                     BufView x, uint32_t rows, uint32_t xStride) {
  MultiMatmulArgs a{};
  a.K = w0.K;
  a.batch = rows;
  a.xStride = xStride;
  a.N[0] = w0.N;
  a.N[1] = w1.N;
  a.rowBytes[0] = w0.rowBytes;
  a.rowBytes[1] = w1.rowBytes;
  a.yStride[0] = y0Stride;
  a.yStride[1] = y1Stride;
  a.round[0] = r0;
  a.round[1] = r1;
  const uint32_t tgs = (w0.N + 31) / 32 + (w1.N + 7) / 8;
  const uint32_t t0 = uint32_t(w0.t->type), t1 = uint32_t(w1.t->type);
  const bool useTile = denseTileEnabled() && w0.tileView.buffer && w1.tileView.buffer && w0.K % 256 == 0;
  if (useTile) {
    const std::string k = "dense_tile_pair_" + std::to_string(t0) + "_" + std::to_string(t1) + (rows <= 8 ? "_1" : "_2");
    enc.dispatch(k, {w0.tileView, y0, w1.tileView, y1, x}, size(tgs), size(128), &a, sizeof a);
    return;
  }
  const uint32_t tgsRow = (w0.N + 31) / 32 + (w1.N + 31) / 32;
  const std::string k = "dense_mma_pair_" + std::to_string(t0) + "_" + std::to_string(t1) + (rows <= 8 ? "_1" : "_2");
  enc.dispatch(k, {w0.view, y0, w1.view, y1, x}, size(tgsRow), size(128), &a, sizeof a);
}

void denseMatmulTriple(Encoder &enc, const Weight &w0, BufView w0Buf, uint32_t t0, uint64_t rb0, BufView y0,
                       uint32_t y0Stride, bool r0, const Weight &w1, BufView y1, uint32_t y1Stride, bool r1,
                       const Weight &w2, BufView y2, uint32_t y2Stride, bool r2, BufView x, uint32_t rows,
                       uint32_t xStride, uint32_t mode) {
  const uint32_t t1 = uint32_t(w1.t->type), t2 = uint32_t(w2.t->type);
  MultiMatmulArgs a{};
  a.K = w0.K;
  a.batch = rows;
  a.xStride = xStride;
  a.N[0] = w0.N;
  a.N[1] = w1.N;
  a.N[2] = w2.N;
  a.rowBytes[0] = rb0;
  a.rowBytes[1] = w1.rowBytes;
  a.rowBytes[2] = w2.rowBytes;
  a.yStride[0] = y0Stride;
  a.yStride[1] = y1Stride;
  a.yStride[2] = y2Stride;
  a.round[0] = r0;
  a.round[1] = r1;
  a.round[2] = r2;
  const uint32_t tgs0 = mode == 0 ? (w0.N + 31) / 32 : (w0.N + 7) / 8;
  const uint32_t tgs = tgs0 + (w1.N + 7) / 8 + (w2.N + 7) / 8;
  const bool needTile0 = (t0 == 8 || t0 == 13 || t0 == 14 || t0 == 23);
  const bool needTile1 = (t1 == 8 || t1 == 13 || t1 == 14 || t1 == 23);
  const bool needTile2 = (t2 == 8 || t2 == 13 || t2 == 14 || t2 == 23);
  const std::string k = "dense_tile_triple_exact_" + std::to_string(t0) + "_" + std::to_string(t1) + "_" +
                        std::to_string(t2) + (rows <= 8 ? "_1_" : "_2_") + std::to_string(mode);
  enc.dispatch(k,
               {needTile0 ? w0.tileView : w0Buf, y0, needTile1 ? w1.tileView : w1.view, y1,
                needTile2 ? w2.tileView : w2.view, y2, x},
               size(tgs), size(128), &a, sizeof a);
}

void denseMatmul(Engine &eng, Encoder &enc, const Weight &w, BufView x, BufView y, uint32_t rows, uint32_t xStride,
                 uint32_t yStride, uint32_t round, bool accumulate = false, BufView bufOverride = {},
                 int typeOverride = -1, uint64_t rowBytesOverride = 0) {
  static const bool noSingle = std::getenv("Q4E_NO_SINGLE_SPLIT") && std::getenv("Q4E_NO_SINGLE_SPLIT")[0] == '1';
  static const bool noTile = std::getenv("Q4E_NO_TILE") && std::getenv("Q4E_NO_TILE")[0] == '1';
  static const bool vecMatmul = std::getenv("Q4E_VECTOR_MATMUL") && std::getenv("Q4E_VECTOR_MATMUL")[0] == '1';
  const uint32_t type = typeOverride >= 0 ? uint32_t(typeOverride) : uint32_t(w.t->type);
  if (denseM2dEnabled() && !bufOverride.buffer && w.m2d && rows <= 16) {
    BufView xBf{};
    if (denseM2dXbfReady() && x.buffer == eng.s.x.buffer && x.offset == eng.s.x.offset)
      xBf = eng.s.xBf16;
    else if (x.buffer == eng.s.hOut.buffer && x.offset == eng.s.hOut.offset)
      xBf = eng.s.hOutBf16;
    else if (x.buffer == eng.s.gOut.buffer && x.offset == eng.s.gOut.offset)
      xBf = eng.s.gOutBf16;
    denseM2dSingle(eng, enc, w, xBf, x, xBf.buffer != nil, y, rows, xStride, yStride, round, accumulate);
    return;
  }
  const BufView wBuf = bufOverride.buffer ? bufOverride : w.view;
  const uint64_t rowBytes = rowBytesOverride ? rowBytesOverride : w.rowBytes;
  const uint32_t simds = (w.N + 7) / 8, slices = w.K / 128;
  uint32_t splits = 1;
  while (splits * 2 <= slices && simds * splits * 2 <= 640) splits *= 2;
  if (!noTile && !noSingle && !vecMatmul && !bufOverride.buffer && w.tileView.buffer && rows <= 16 &&
      w.K % 128 == 0 && w.N % 8 == 0 &&
      (type == GGML_Q8_0 || ((type == GGML_Q5_K || type == GGML_Q6_K || type == GGML_IQ4_XS) && w.K % 256 == 0))) {
    MatmulArgs a{};
    a.K = w.K;
    a.N = w.N;
    a.rowBytes = rowBytes;
    a.batch = rows;
    a.xStride = xStride;
    a.yStride = yStride;
    a.accumulate = accumulate;
    a.round = round;
    if (splits == 1) {
      const std::string kernel = "dense_tile_mma_" + std::to_string(type) + (rows <= 8 ? "_1" : "_2");
      enc.dispatch(kernel, {w.tileView, x, y}, size((simds + 3) / 4), size(128), &a, sizeof a);
      return;
    }
    if (splits == 2 || splits == 4 || splits == 8 || splits == 16) {
      a.kSlices = (slices + splits - 1) / splits;
      const std::string kernel = "dense_tile_split_" + std::to_string(type) + (rows <= 8 ? "_1_" : "_2_") +
                                 std::to_string(splits);
      enc.dispatch(kernel, {w.tileView, x, y}, size(simds), size(32 * splits), &a, sizeof a);
      return;
    }
  }
  if (!noSingle && !vecMatmul && rows <= 16 && w.K % 128 == 0 && (splits == 2 || splits == 4 || splits == 8 || splits == 16) &&
      denseSupportedSplitType(type)) {
    MatmulArgs a{};
    a.K = w.K;
    a.N = w.N;
    a.rowBytes = rowBytes;
    a.batch = rows;
    a.xStride = xStride;
    a.yStride = yStride;
    a.accumulate = accumulate;
    a.round = round;
    a.kSlices = (slices + splits - 1) / splits;
    const std::string kernel = "dense_mma_split_" + std::to_string(type) + (rows <= 8 ? "_1_" : "_2_") +
                               std::to_string(splits);
    enc.dispatch(kernel, {wBuf, x, y}, size(simds), size(32 * splits), &a, sizeof a);
    return;
  }
  if (typeOverride >= 0 && !vecMatmul && rows <= 16 && w.K % 128 == 0) {
    MatmulArgs a{};
    a.K = w.K;
    a.N = w.N;
    a.rowBytes = rowBytes;
    a.batch = rows;
    a.xStride = xStride;
    a.yStride = yStride;
    a.accumulate = accumulate;
    a.round = round;
    const std::string kernel = "mma_" + std::to_string(type) + (rows <= 8 ? "_1" : "_2");
    if (splits == 1) {
      enc.dispatch(kernel, {wBuf, x, y}, size((simds + 3) / 4), size(128), &a, sizeof a);
      return;
    }
    BufView partials = eng.gpu().partials();
    MatmulArgs p = a;
    p.kSlices = (slices + splits - 1) / splits;
    p.partStride = uint64_t(16) * w.N;
    p.yStride = w.N;
    enc.dispatch(kernel, {wBuf, x, partials}, size((simds + 3) / 4, splits), size(128), &p, sizeof p);
    MatmulArgs r = a;
    r.splits = splits;
    r.partStride = p.partStride;
    enc.dispatchThreads("mma_reduce", {partials, y}, size(w.N, rows), size(64), &r, sizeof r);
    return;
  }
  enc.matmul(w, x, y, rows, xStride, yStride, round, accumulate);
}
} // namespace

void Engine::reset() {
  history_.clear();
  pending_.clear();
  folded_.clear();
  position_ = fold_ = 0;
  moved_ = false;
  open_ = false;
  if (!dirty_) return;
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
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
  }
  dirty_ = false;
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
  moved_ = false;
  open_ = false;
  dirty_ = true;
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
      if (moved_)
        enc.dispatchThreads("attn_commit", {st.kCodes, st.kScales, st.vCodes, st.vScales}, size(512), size(256), &t,
                            sizeof t);
      if (maxContext_ > kQsaThreshold) {
        const BufView qsaPendIn{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(parity_ ^ 1) * kQsaPendHalfBytes,
                                nullptr};
        const BufView qsaPendOut{st.qsaPending.buffer, st.qsaPending.offset + uint64_t(parity_) * kQsaPendHalfBytes,
                                 nullptr};
        enc.dispatch("qsa_commit_dense",
                     {qsaPendIn, qsaPendOut, st.qsaKeyTape[parity_ ^ 1], st.qsaKeyTape[parity_], s.qsaK, st.qsaIndex,
                      w.qsaKNorm, invFreq},
                     size(1), size(kQsaDim), &t, sizeof t);
      }
    } else {
      const BufView convIn{st.conv.buffer, st.conv.offset + uint64_t(parity_ ^ 1) * kConvHalfBytes, nullptr};
      const BufView convOut{st.conv.buffer, st.conv.offset + uint64_t(parity_) * kConvHalfBytes, nullptr};
      enc.dispatch(t.fold > 8 ? "gdn_fused_r16" : "gdn_fused_r8",
                   {st.S, convIn, convOut, st.tape[parity_ ^ 1], st.tape[parity_], s.P, s.BA, w.ssmConv, w.ssmA,
                    w.ssmDtBias, w.ssmNorm, s.hOut, s.hOutBf16},
                   size(32), size(256), &t, sizeof t);
    }
  }
  enc.finish();
  parity_ ^= 1;
  fold_ = 0;
  folded_.clear();
  moved_ = false;
  dirty_ = true;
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
  }
  history_ = snap.tokens;
  pending_.clear();
  folded_.clear();
  position_ = uint32_t(snap.tokens.size());
  fold_ = 0;
  parity_ = snap.parity;
  moved_ = false;
  open_ = false;
  dirty_ = true;
}

void Engine::begin(const uint32_t *tokens, uint32_t rows, const int32_t *parents) {
  if (open_) throw std::runtime_error("a step needs accept() after the previous one");
  if (rows == 0 || rows > kMaxRows) throw std::runtime_error("a step takes 1 to 16 rows");
  if (position_ + rows > maxContext_)
    throw std::runtime_error("context " + std::to_string(position_ + rows) + " exceeds maxContext " +
                             std::to_string(maxContext_));
  dirty_ = true;
  StepTree t{};
  t.rows = rows;
  t.position = position_;
  t.fold = fold_;
  moved_ = false;
  for (uint32_t d = 0; d < fold_; ++d) {
    t.folded[d] = folded_[d];
    moved_ = moved_ || folded_[d] != d;
  }
  for (uint32_t r = 0; r < rows; ++r) {
    const int32_t p = parents ? parents[r] : int32_t(r) - 1;
    if (r == 0 ? p != -1 : p < 0 || p >= int32_t(r))
      throw std::runtime_error("a step's row 0 is its root and every other row's parent comes before it");
    t.depth[r] = r == 0 ? 0 : t.depth[p] + 1;
    for (uint32_t d = 0; d < t.depth[r]; ++d) t.path[r][d] = t.path[p][d];
    t.path[r][t.depth[r]] = r;
  }
  auto *tok = reinterpret_cast<uint32_t *>(s.tokens.host);
  auto *before = reinterpret_cast<uint32_t *>(s.before.host);
  for (uint32_t r = 0; r < rows; ++r) {
    tok[r] = tokens[r];
    for (uint32_t back = 1; back <= 2; ++back) {
      const uint32_t d = t.depth[r];
      if (back <= d) {
        before[r * 2 + back - 1] = tokens[t.path[r][d - back]];
        continue;
      }
      const int64_t h = int64_t(history_.size()) - (back - d);
      before[r * 2 + back - 1] = h >= 0 ? history_[h] : kPleNone;
    }
  }
  step_ = t;
  pending_.assign(tokens, tokens + rows);
  open_ = true;
}

std::vector<uint32_t> Engine::forward(const uint32_t *tokens, uint32_t rows, const int32_t *parents) {
  begin(tokens, rows, parents);
  Encoder enc(*this);
  embed(enc, rows);
  for (uint32_t L = 0; L < kLayers; ++L) {
    layer(enc, L, rows);
    if (L == 1) enc.flush(); // the GPU runs two layers (about 1.4 ms) while the CPU encodes the other 38 (about 0.35 ms)
  }
  head(enc, rows);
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
  enc.dispatchThreads("hc_init", {embedding.view, s.tokens, s.streams}, size(2048, rows), size(256), &vocab,
                      sizeof vocab);
}

void Engine::layer(Encoder &enc, uint32_t L, uint32_t rows) {
  if (L == 1) {
    pleHash(enc, rows);
    pleFromIdx(enc, rows);
  }
  blocks(enc, L, rows);
}

void Engine::blocks(Encoder &enc, uint32_t L, uint32_t rows) {
  const LayerWeights &w = layers[L];
  // Mixer mix: combines the previous FFN's branch (layer 0's was combined on its own).
  mix(enc, w.mixerHyper, rows, L >= 2, s.w1, s.w0);
  if (L >= 20 && L <= 36 && L % 4 == 0) {
    const uint32_t slot = (L - 20) / 4;
    enc.dispatchThreads("capture_rows", {s.x, s.captures}, size(2048, rows), size(256), &slot, sizeof slot);
  }
  if (w.attention)
    attention(enc, L, rows);
  else
    gdn(enc, L, rows);
  mix(enc, w.ffnHyper, rows, true, s.w0, s.w1);
  moe(enc, L, rows);
  if (L == 0) enc.dispatchThreads("hc_combine", {s.streams, s.branch, s.w1}, size(2048, rows), size(256));
}

// Mix into s.x; with combine, s.branch * wPrev is added into the streams first.
void Engine::mix(Encoder &enc, const HyperWeights &h, uint32_t rows, bool combine, BufView wPrev, BufView wNew) {
  const HcNormArgs a{combine, h.inject.buffer != nil};
  const char *hcKern = (h.inject.buffer && h.down.t->type == GgmlType::Q8_0) ? "hc_norm_q8_1bwl" : "hc_norm_f32_1bwl";
  enc.dispatch(hcKern, {s.streams, h.norm, h.inject.buffer ? h.inject : s.n, s.n, wNew, s.branch, wPrev, s.nBf16},
               size(rows), size(1024), &a, sizeof a);
  static const bool noFuseLow = std::getenv("Q4E_NO_FUSE_LOW") && std::getenv("Q4E_NO_FUSE_LOW")[0] == '1';
  static const bool noSingle = std::getenv("Q4E_NO_SINGLE_SPLIT") && std::getenv("Q4E_NO_SINGLE_SPLIT")[0] == '1';
  static const bool noFuseMix = std::getenv("Q4E_NO_FUSE_MIX") && std::getenv("Q4E_NO_FUSE_MIX")[0] == '1';
  const uint32_t downType = uint32_t(h.down.t->type);
  const uint32_t upType = uint32_t(h.up.t->type);
  const bool m2dHcDown = denseM2dEnabled() && !noFuseLow && !noSingle && rows <= 16 && h.down.m2d &&
                         (downType == GGML_Q8_0 || downType == GGML_BF16) && h.down.K == 8192 && h.down.N == 256;
  if (m2dHcDown) {
    const uint32_t splits = denseM2dSplits(h.down.K, h.down.N);
    DenseM2dArgs da{};
    da.K = h.down.K;
    da.N = h.down.N;
    da.rows = rows;
    da.xStride = 8192;
    da.yStride = 256;
    da.splits = splits;
    da.p1Off = h.down.m2d.p1Off;
    da.metaOff = h.down.m2d.metaOff;
    const std::string dk = "dense_m2d_hc_down_low_" + std::to_string(downType) + (rows <= 8 ? "_r8" : "_r16");
    enc.dispatch(dk, {h.down.m2d.buf, s.n, s.low, s.lowBf16, s.m2dPartials, s.m2dCounters},
                 size(h.down.N / 32, splits), size(256), &da, sizeof da);
  } else if (!noFuseLow && !noSingle && rows <= 16 && h.down.K % 128 == 0) {
    denseMatmul(*this, enc, h.down, s.n, s.low, rows, 8192, 256, 2); // fuses hc_low
  } else {
    denseMatmul(*this, enc, h.down, s.n, s.low, rows, 8192, 256, 0);
    enc.dispatchThreads("hc_low", {s.low}, size(rows * 256), size(256));
  }
  if (m2dHcDown && !noFuseMix && h.up.m2d && h.up.K == 256 && h.up.N == 8192 &&
      (upType == GGML_Q8_0 || upType == GGML_BF16)) {
    DenseM2dArgs ua{};
    ua.K = h.up.K;
    ua.N = h.up.N;
    ua.rows = rows;
    ua.xStride = 256;
    ua.yStride = 2048;
    ua.splits = 1;
    ua.p1Off = h.up.m2d.p1Off;
    ua.metaOff = h.up.m2d.metaOff;
    const std::string uk = "dense_m2d_hc_up_mix_" + std::to_string(upType) + (rows <= 8 ? "_r8" : "_r16");
    enc.dispatch(uk, {h.up.m2d.buf, s.lowBf16, s.n, s.x, s.xBf16}, size(64), size(256), &ua, sizeof ua);
  } else if (!noFuseMix && denseTileEnabled() && !noSingle && rows <= 16 && h.up.K == 256 && h.up.N == 8192 &&
      ((upType == GGML_Q8_0 && h.up.tileView.buffer) || upType == GGML_BF16)) {
    MatmulArgs ma{};
    ma.K = h.up.K;
    ma.N = h.up.N;
    ma.rowBytes = h.up.rowBytes;
    ma.batch = rows;
    ma.xStride = 256;
    ma.yStride = 2048;
    ma.round = 1;
    const BufView wBuf = upType == GGML_Q8_0 ? h.up.tileView : h.up.view;
    const std::string k = "dense_tile_hc_up_mix_" + std::to_string(upType) + (rows <= 8 ? "_1" : "_2");
    enc.dispatch(k, {wBuf, s.low, s.n, s.x, s.xBf16}, size(256), size(128), &ma, sizeof ma);
  } else {
    denseMatmul(*this, enc, h.up, s.low, s.g, rows, 256, 8192, true);
    enc.dispatchThreads("hc_mix", {s.n, s.g, s.x}, size(2048, rows), size(256));
  }
}

void Engine::gdn(Encoder &enc, uint32_t L, uint32_t rows) {
  const LayerWeights &w = layers[L];
  const LayerState &st = state[L];
  const BufView tape = st.tape[parity_], prev = st.tape[parity_ ^ 1];
  if (denseM2dEnabled() && denseFusedEnabled() && rows <= 16 && w.qkvGate.m2d && w.betaAlpha.m2d &&
      w.qkvGate.K == 2048 && w.betaAlpha.K == 2048 && w.betaAlpha.t->type == GgmlType::Q8_0 &&
      (w.qkvGate.t->type == GgmlType::Q5_K || w.qkvGate.t->type == GgmlType::IQ4_XS)) {
    denseM2dPair(enc, w.qkvGate, s.P, 12288, true, w.betaAlpha, s.BA, 64, true, s.xBf16, s.x, denseM2dXbfReady(),
                 rows, 2048);
  } else if (denseFusedEnabled() && rows <= 16 && w.qkvGate.K == 2048 && w.betaAlpha.K == 2048 &&
      w.betaAlpha.t->type == GgmlType::Q8_0 &&
      (w.qkvGate.t->type == GgmlType::Q5_K || w.qkvGate.t->type == GgmlType::IQ4_XS)) {
    denseMatmulPair(enc, w.qkvGate, s.P, 12288, true, w.betaAlpha, s.BA, 64, true, s.x, rows, 2048);
  } else {
    denseMatmul(*this, enc, w.qkvGate, s.x, s.P, rows, 2048, 12288, true);
    denseMatmul(*this, enc, w.betaAlpha, s.x, s.BA, rows, 2048, 64, true);
  }
  constexpr uint64_t kConvHalfBytes = 3ull * 8192 * 2;
  const BufView convIn{st.conv.buffer, st.conv.offset + uint64_t(parity_ ^ 1) * kConvHalfBytes, nullptr};
  const BufView convOut{st.conv.buffer, st.conv.offset + uint64_t(parity_) * kConvHalfBytes, nullptr};
  const bool wide = rows > 8 || step_.fold > 8;
  enc.dispatch(wide ? "gdn_fused_r16" : "gdn_fused_r8",
               {st.S, convIn, convOut, prev, tape, s.P, s.BA, w.ssmConv, w.ssmA, w.ssmDtBias, w.ssmNorm, s.hOut,
                s.hOutBf16},
               size(32), size(256), &step_, sizeof step_);
  denseMatmul(*this, enc, w.ssmOut, s.hOut, s.branch, rows, 4096, 2048, true);
}

void Engine::attention(Encoder &enc, uint32_t L, uint32_t rows) {
  const LayerWeights &w = layers[L];
  const LayerState &st = state[L];
  if (moved_)
    enc.dispatchThreads("attn_commit", {st.kCodes, st.kScales, st.vCodes, st.vScales}, size(512), size(256), &step_,
                        sizeof step_);
  const uint32_t qt = uint32_t(w.q.t->type), kt = uint32_t(w.k.t->type), vt = uint32_t(w.v.t->type);
  const bool qkvCombo = (qt == 13 && kt == 14 && vt == 8) || (qt == 23 && kt == 14 && vt == 8) ||
                        (qt == 23 && kt == 13 && vt == 14) || (qt == 23 && kt == 14 && vt == 14);
  const bool qkvTileOk = ((qt != 8 && qt != 13 && qt != 14 && qt != 23) || w.q.tileView.buffer) &&
                         ((kt != 8 && kt != 13 && kt != 14 && kt != 23) || w.k.tileView.buffer) &&
                         ((vt != 8 && vt != 13 && vt != 14 && vt != 23) || w.v.tileView.buffer);
  if (denseM2dEnabled() && denseFusedEnabled() && rows <= 16 && qkvCombo && w.q.m2d && w.k.m2d && w.v.m2d &&
      w.q.K == 2048) {
    denseM2dTriple(enc, w.q, s.Q, 8192, true, w.k, s.K, 512, true, w.v, s.V, 512, true, s.xBf16, s.x,
                   denseM2dXbfReady(), rows, 2048);
  } else if (denseFusedEnabled() && denseTileEnabled() && rows <= 16 && qkvCombo && qkvTileOk && w.q.K == 2048) {
    denseMatmulTriple(enc, w.q, w.q.view, qt, w.q.rowBytes, s.Q, 8192, true, w.k, s.K, 512, true, w.v, s.V, 512, true,
                      s.x, rows, 2048, 0);
  } else {
    denseMatmul(*this, enc, w.q, s.x, s.Q, rows, 2048, 8192, true);
    denseMatmul(*this, enc, w.k, s.x, s.K, rows, 2048, 512, true);
    denseMatmul(*this, enc, w.v, s.x, s.V, rows, 2048, 512, true);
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
      static const bool useQsaM2d = !(std::getenv("Q4E_NO_QSA_M2D") && std::getenv("Q4E_NO_QSA_M2D")[0] == '1');
      if (useQsaM2d && denseM2dXbfReady()) {
        // Single-dispatch fused 8-way K-split N=32 matmul2d (tg 0..31) + previous-step commit (tg 32).
        enc.dispatch(rows <= 8 ? "qsa_proj_k_commit_s8_r8" : "qsa_proj_k_commit_s8_r16",
                     {w.qsaKProj.view, s.xBf16, s.attnPart, s.m2dCounters, qsaPendIn, qsaPendOut, qsaPrevTape,
                      qsaCurTape, st.qsaIndex, w.qsaKNorm, invFreq},
                     size(33), size(128), &step_, sizeof step_);
      } else {
        enc.dispatch(rows <= 8 ? "qsa_proj_k_r8" : "qsa_proj_k_r16", {w.qsaKProj.view, s.x, s.qsaK}, size(kQsaDim / 8),
                     size(256), &rows, sizeof rows);
        enc.dispatch("qsa_commit_dense",
                     {qsaPendIn, qsaPendOut, qsaPrevTape, qsaCurTape, s.qsaK, st.qsaIndex, w.qsaKNorm, invFreq}, size(1),
                     size(kQsaDim), &step_, sizeof step_);
      }
    }
    // The deepest row's last token is at most position + maxDepth (< 2051 -> <= 33 splits).
    const uint32_t splits = (step_.position + maxDepth) / kAttnSplit + 1;
    if (splits == 1) {
      enc.dispatch("attn_decode_gqa8_direct",
                   {s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales, s.Q, s.gOut, s.gOutBf16},
                   MTLSizeMake(rows, 2, 1), size(256), &step_, sizeof step_);
    } else {
      enc.dispatch("attn_decode_gqa8", {s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales, s.attnPart},
                   MTLSizeMake(rows, 2, splits), size(256), &step_, sizeof step_);
      enc.dispatch("attn_combine_f4", {s.attnPart, s.Q, s.gOut, s.gOutBf16}, size(rows, 16), size(32), &step_,
                   sizeof step_);
    }
  } else {
    static const bool useQsaM2d = !(std::getenv("Q4E_NO_QSA_M2D") && std::getenv("Q4E_NO_QSA_M2D")[0] == '1');
    static const bool useQsaBfVec = std::getenv("Q4E_QSA_BFVEC") && std::getenv("Q4E_QSA_BFVEC")[0] == '1';
    if (useQsaM2d && denseM2dXbfReady() && !useQsaBfVec) {
      // 4-way K-split full N=32 matmul2d using s.attnPart as temp scratch, reduced in qsa_prep_commit_s4.
      enc.dispatch(rows <= 8 ? "qsa_proj_qk_m2d_s4_r8" : "qsa_proj_qk_m2d_s4_r16",
                   {w.qsaQProj.view, w.qsaKProj.view, s.xBf16, s.attnPart}, size(20, 4), size(256), &rows,
                   sizeof rows);
      enc.dispatch(rows <= 8 ? "qsa_prep_commit_s4_r8" : "qsa_prep_commit_s4_r16",
                   {qsaPendIn, qsaPendOut, qsaPrevTape, qsaCurTape, s.attnPart, st.qsaIndex, s.qsaBlockKeys, s.qsaQBf,
                    w.qsaKNorm, w.qsaQNorm, invFreq},
                   size(1 + rows * kQsaHeads), size(kQsaDim), &step_, sizeof step_);
    } else {
      if (useQsaM2d && denseM2dXbfReady() && useQsaBfVec) {
        enc.dispatch(rows <= 8 ? "qsa_proj_qk_bf_r8" : "qsa_proj_qk_bf_r16",
                     {w.qsaQProj.view, w.qsaKProj.view, s.xBf16, s.qsaQ, s.qsaK},
                     size(kQsaHeads * kQsaDim / 8 + kQsaDim / 8), size(256), &rows, sizeof rows);
      } else {
        enc.dispatch(rows <= 8 ? "qsa_proj_qk_r8" : "qsa_proj_qk_r16",
                     {w.qsaQProj.view, w.qsaKProj.view, s.x, s.qsaQ, s.qsaK},
                     size(kQsaHeads * kQsaDim / 8 + kQsaDim / 8), size(256), &rows, sizeof rows);
      }
      enc.dispatch("qsa_prep_commit",
                   {qsaPendIn, qsaPendOut, qsaPrevTape, qsaCurTape, s.qsaK, s.qsaQ, st.qsaIndex, s.qsaBlockKeys,
                    s.qsaQBf, w.qsaKNorm, w.qsaQNorm, invFreq},
                   size(1 + rows * kQsaHeads), size(kQsaDim), &step_, sizeof step_);
    }
    static const uint32_t envBps = std::getenv("Q4E_QSA_BPS") ? uint32_t(std::atoi(std::getenv("Q4E_QSA_BPS"))) : 0;
    QsaStepArgs sa{};
    sa.step = step_;
    sa.qa.maxBlocks = maxQsaBlocks_;
    sa.qa.maskWords = maxQsaMaskWords_;
    sa.qa.historyBlocks = step_.position / kQsaBlock;
    sa.qa.maxComplete = (step_.position + maxDepth + 1) / kQsaBlock;
    sa.qa.scoreStride = maxQsaBlocks_;
    // Constant across row counts so tree rows stay bit-identical to chain rows.
    sa.qa.blocksPerSplit = envBps ? envBps : 64u;
    const uint32_t numHistTiles = (sa.qa.historyBlocks + 63) / 64;
    enc.dispatch(rows <= 8 ? "qsa_score_r8" : "qsa_score_r16",
                 {s.qsaQBf, st.qsaIndex, s.qsaBlockKeys, s.qsaScores}, size(numHistTiles + 1), size(256), &sa,
                 sizeof sa);
    enc.dispatch("qsa_select_compact", {s.qsaScores, s.qsaMask, s.qsaList, s.qsaCounts}, size(rows), size(256), &sa,
                 sizeof sa);
    const uint32_t maxSelected = std::min<uint32_t>(sa.qa.maxComplete, kQsaTopBlocks) + 1;
    const uint32_t qsaSplits = (maxSelected + sa.qa.blocksPerSplit - 1) / sa.qa.blocksPerSplit;
    const char *attnEnv = std::getenv("Q4E_QSA_ATTN");
    const bool useB8 = attnEnv && std::strcmp(attnEnv, "b8") == 0;
    const char *attnKern = !useQsaM2d ? "attn_decode_qsa_gqa8"
                           : useB8    ? "attn_decode_qsa_m2d"
                                      : "attn_decode_qsa_m2d_b16";
    enc.dispatch(attnKern,
                 {s.qOut, st.kCodes, st.kScales, st.vCodes, st.vScales, s.qsaList, s.qsaCounts, s.attnPart},
                 MTLSizeMake(rows, 2, qsaSplits), size(256), &sa, sizeof sa);
    enc.dispatch("attn_combine_qsa_f4", {s.attnPart, s.Q, s.qsaCounts, s.gOut, s.gOutBf16}, size(rows, 16), size(32),
                 &sa.qa, sizeof sa.qa);
  }
  denseMatmul(*this, enc, w.o, s.gOut, s.branch, rows, 4096, 2048, true);
}

// Slots row*9 + r: ranks 0..7 are routed experts, slot 8 the shared expert.
void Engine::moe(Encoder &enc, uint32_t L, uint32_t rows) {
  const LayerWeights &w = layers[L];
  const uint32_t slots = rows * 9;
  const BufView ids = at(s.ids, uint64_t(L) * kMaxRows * 9);
  const BufView routerLogits = at(s.routerLogits, uint64_t(L) * kMaxRows * 256);
  static const bool routerF32 = std::getenv("Q4E_ROUTER_F32") && std::getenv("Q4E_ROUTER_F32")[0] == '1';
  const bool useM2d = options_.groupExperts && w.gateM2d && w.upM2d && w.downM2d &&
                      w.gateSharedM2d && w.upSharedM2d && w.downSharedM2d;
  if (useM2d) {
    if (w.routerBf16.buffer && !routerF32 && w.router.K == 2048 && w.router.N == 256) {
      const std::string rk = rows <= 8 ? "moe_router_route_group_m2d_r8" : "moe_router_route_group_m2d_r16";
      enc.dispatch(rk,
                   {w.routerBf16, s.x, w.sharedGate, routerLogits, ids, s.routeWeights, s.xBf16, s.groups,
                    s.routeDone},
                   size(32), size(256), &rows, sizeof rows);
    } else {
      if (w.routerBf16.buffer && !routerF32) {
        denseMatmul(*this, enc, w.router, s.x, routerLogits, rows, 2048, 256, false, false, w.routerBf16, GGML_BF16,
                    uint64_t(w.router.K) * 2);
      } else {
        denseMatmul(*this, enc, w.router, s.x, routerLogits, rows, 2048, 256, false);
      }
      enc.dispatch("moe_route_group_m2d",
                   {routerLogits, s.x, w.sharedGate, ids, s.routeWeights, s.xBf16, s.groups, s.routeDone},
                   size(rows), size(256), &rows, sizeof rows);
    }
    enc.moeM2dChained(w.gateM2d, w.upM2d, w.downM2d, w.gateSharedM2d, w.upSharedM2d, w.downSharedM2d,
                      s.xBf16, s.expActBf16, s.expOutBf16, s.groups);
    enc.dispatchThreads("moe_combine_bf16", {s.expOutBf16, s.routeWeights, s.branch}, size(512, rows), size(256));
    return;
  }
  const uint32_t gt = uint32_t(w.gateShared.t->type), ut = uint32_t(w.upShared.t->type);
  const bool moeInCombo = (gt == 13 && ut == 13) || (gt == 13 && ut == 23) || (gt == 14 && ut == 13);
  const bool fuseMoeIn = denseFusedEnabled() && denseTileEnabled() && !routerF32 && w.routerBf16.buffer &&
                         rows <= 16 && moeInCombo && w.router.K == 2048 && w.gateShared.K == 2048 &&
                         w.upShared.K == 2048;
  if (fuseMoeIn) {
    denseMatmulTriple(enc, w.router, w.routerBf16, GGML_BF16, uint64_t(w.router.K) * 2, routerLogits, 256, false,
                      w.gateShared, at(s.expGate, 8 * 512), 9 * 512, true, w.upShared, at(s.expUp, 8 * 512), 9 * 512,
                      true, s.x, rows, 2048, 1);
  } else if (w.routerBf16.buffer && !routerF32) {
    denseMatmul(*this, enc, w.router, s.x, routerLogits, rows, 2048, 256, false, false, w.routerBf16, GGML_BF16,
                uint64_t(w.router.K) * 2);
  } else {
    denseMatmul(*this, enc, w.router, s.x, routerLogits, rows, 2048, 256, false);
  }
  const bool foldSw8 = fuseMoeIn && options_.groupExperts && (w.gateQ4 && w.upQ4);
  if (foldSw8) {
    enc.dispatch("moe_route_group_sw8",
                 {routerLogits, s.x, w.sharedGate, ids, s.routeWeights, s.expGate, s.expUp, s.expAct, s.groups,
                  s.routeDone},
                 size(rows), size(256), &rows, sizeof rows);
  } else {
    enc.dispatch("moe_route_fast", {routerLogits, s.x, w.sharedGate, ids, s.routeWeights}, size(rows), size(256));
  }
  if (options_.groupExperts) {
    if (!foldSw8) enc.dispatch("moe_group_fast", {ids, s.groups}, size(1), size(256), &rows, sizeof rows);
    if (w.gateQ4 && w.upQ4) {
      enc.fusedGateUpQ4(w.gateQ4, w.upQ4, s.x, s.expAct, s.groups, rows, 2048, 512, 9);
    } else {
      enc.matmulGrouped(w.gateExps, s.x, s.expGate, s.groups, rows, 2048, 512, false, 9);
      enc.matmulGrouped(w.upExps, s.x, s.expUp, s.groups, rows, 2048, 512, false, 9);
    }
  } else {
    enc.matmulExperts(w.gateExps, s.x, s.expGate, ids, slots, 2048, 512, false, 9);
    enc.matmulExperts(w.upExps, s.x, s.expUp, ids, slots, 2048, 512, false, 9);
  }
  if (!fuseMoeIn) {
    denseMatmul(*this, enc, w.gateShared, s.x, at(s.expGate, 8 * 512), rows, 2048, 9 * 512, true);
    denseMatmul(*this, enc, w.upShared, s.x, at(s.expUp, 8 * 512), rows, 2048, 9 * 512, true);
  }
  if (!foldSw8) {
    if (options_.groupExperts && w.gateQ4 && w.upQ4)
      enc.dispatchThreads("swiglu_slot8", {s.expGate, s.expUp, s.expAct}, size(512, rows), size(256));
    else
      enc.dispatchThreads("swiglu", {s.expGate, s.expUp, s.expAct}, size(slots * 512), size(256));
  }
  if (options_.groupExperts) {
    if (w.downQ4)
      enc.downQ4(w.downQ4, s.expAct, s.expOut, s.groups, rows, 512, 2048, true, 1);
    else
      enc.matmulGrouped(w.downExps, s.expAct, s.expOut, s.groups, rows, 512, 2048, true, 1);
  } else {
    enc.matmulExperts(w.downExps, s.expAct, s.expOut, ids, slots, 512, 2048, true, 1);
  }
  denseMatmul(*this, enc, w.downShared, at(s.expAct, 8 * 512), at(s.expOut, 8 * 2048), rows, 9 * 512, 9 * 2048, true);
  enc.dispatchThreads("moe_combine_f4", {s.expOut, s.routeWeights, s.branch}, size(512, rows), size(256));
}

// Commits the previous step's accepted rows into the conv history, then hashes this step's rows.
void Engine::pleHash(Encoder &enc, uint32_t rows) {
  enc.dispatchThreads("ple_commit", {s.pleHist, s.pleCin}, size(8192), size(256), &step_, sizeof step_);
  enc.dispatchThreads("ple_hash_par", {s.tokens, s.before, s.pleIdx}, size(16, rows), size(16, 1), &ple, sizeof ple);
}

void Engine::pleFromIdx(Encoder &enc, uint32_t rows) {
  const LayerWeights &w = layers[1];
  enc.dispatchThreads("ple_gather", {pleTable.view, s.pleIdx, s.pleRows}, size(64, rows), size(64));
  denseMatmul(*this, enc, w.pleKey, s.pleRows, s.pleK, rows, 2048, 8192, true);
  denseMatmul(*this, enc, w.pleValue, s.pleRows, s.pleV, rows, 2048, 2048, true);
  enc.dispatch("ple_gate",
               {s.streams, s.pleK, s.pleV, w.pleKeyNorm, w.pleQueryNorm, w.pleConvNorm, s.pleCin, s.pleGated},
               size(rows), size(256));
  enc.dispatchThreads("ple_conv", {s.streams, s.pleCin, s.pleGated, w.pleTaps, s.pleHist}, size(8192, rows),
                      size(256), &step_, sizeof step_);
}

void Engine::head(Encoder &enc, uint32_t rows) {
  const uint32_t vocab = kVocab;
  mix(enc, finalHyper, rows, true, s.w1, s.w0);
  denseMatmul(*this, enc, output, s.x, s.logits, rows, 2048, kVocab, false);
  enc.dispatch("argmax_rows_v4", {s.logits, s.argmax}, size(rows), size(1024), &vocab, sizeof vocab);
}

} // namespace q4e
