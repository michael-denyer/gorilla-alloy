#include "engine.hpp"

#include "dequant.hpp"
#include "dense_m2d_pack.hpp"
#include "hc_inject_pack.hpp"
#include "layout_check.hpp"
#include "model_shapes.hpp"
#include "repack_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <Foundation/Foundation.h>

namespace q4e {

namespace {

// A buffer that the engine makes from the model's weights, or finds in the cache file.
struct Repack {
  std::string key; // in the cache file
  PlaneShape shape;
  uint32_t type; // a cache file's entry has the same shape and type
  std::function<void(BufView)> attach;
  uint32_t parts;
  std::function<void(uint8_t *to, uint32_t part)> fill; // parts run at the same time
};

// Runs run(0) to run(n - 1) on all cores. Throws what one of them threw.
void parallelFor(size_t n, const std::function<void(size_t)> &run) {
  std::mutex mutex;
  std::exception_ptr failure;
  const auto guarded = [&](size_t i) {
    try {
      run(i);
    } catch (...) {
      const std::lock_guard lock(mutex);
      failure = std::current_exception();
    }
  };
  const auto *work = &guarded;
  dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { (*work)(i); });
  if (failure) std::rethrow_exception(failure);
}

void packHcInject(const Tensor &down, uint8_t *to) {
  if (down.type == GgmlType::Q8_0) return packHcInjectQ8(down.data + 256 * down.rowBytes(), down.rowBytes(), to);
  for (uint32_t j = 0; j < 4; ++j) dequantizeRow(down, 256 + j, reinterpret_cast<float *>(to) + j * 8192);
}

void packRouterBf16(const Weight &router, uint8_t *to) {
  const auto *src = reinterpret_cast<const uint32_t *>(router.t->data);
  for (uint64_t i = 0; i < uint64_t(router.K) * router.N; ++i) {
    if (src[i] & 0xFFFFu) throw std::runtime_error(router.t->name + ": F32 router values are not all bf16 values");
    reinterpret_cast<uint16_t *>(to)[i] = uint16_t(src[i] >> 16);
  }
}

} // namespace

Engine::~Engine() = default;

Engine::Engine(const std::string &gguf, const std::string &metallib, const EngineOptions &options)
    : model_(std::make_unique<GgufModel>(gguf)), repackCache_(std::make_unique<RepackCache>()),
      gpu_(std::make_unique<Gpu>(metallib)), options_(options) {
  requireModelShapes(*model_);
  checkDecodeKernels(*gpu_);
  if (options_.globals) {
    embedding = view(model_->tensor("token_embd.weight"));
    readAhead_ = std::jthread([&table = model_->tensor("per_layer_token_embd.weight")](std::stop_token stop) {
      constexpr uint64_t kChunk = 64ull << 20;
      const uint64_t pad = reinterpret_cast<uintptr_t>(table.data) % Gpu::kPage, end = pad + table.bytes;
      for (uint64_t at = 0; at < end && !stop.stop_requested(); at += kChunk) {
        const uint8_t *chunk = table.data - pad + at;
        const uint64_t bytes = std::min(kChunk, end - at);
        madvise(const_cast<uint8_t *>(chunk), bytes, MADV_WILLNEED);
        // Maps the pages too, which saves the first lookups a fault each.
        for (uint64_t i = 0; i < bytes; i += Gpu::kPage) (void)*static_cast<const volatile uint8_t *>(chunk + i);
      }
    });
    output = weight("output.weight");
    finalHyper = hyper("output_hc", false);
  }
  layers.resize(kLayers);
  std::vector<uint32_t> boundLayers;
  if (options_.allLayers) {
    boundLayers.reserve(kLayers);
    for (uint32_t L = 0; L < kLayers; ++L) {
      bindLayer(L);
      boundLayers.push_back(L);
    }
  } else {
    for (uint32_t L : options_.layers) {
      bindLayer(L);
      boundLayers.push_back(L);
    }
  }

  std::vector<Repack> repacks;
  const auto addDenseM2d = [&](Weight &w) {
    if (!w) return;
    const uint32_t type = uint32_t(w.t->type);
    if (!denseM2dSupported(type, w.K, w.N))
      throw std::runtime_error(w.t->name + ": no matmul2d layout for type " + typeName(w.t->type));
    const PlaneShape shape = denseM2dShape(type, w.K, w.N);
    const uint32_t tiles = w.N / 64, tilesPerPart = std::clamp((tiles + 7) / 8, 1u, 64u);
    repacks.push_back({w.t->name + ":m2d", shape, type,
                       [&w, shape](BufView buf) { w.m2d = {buf, shape.p1Off, shape.metaOff}; },
                       (tiles + tilesPerPart - 1) / tilesPerPart, [=, &w](uint8_t *to, uint32_t part) {
                         denseM2dPackTileRange(type, w.t->data, to, to + shape.p1Off, to + shape.metaOff, w.K,
                                               w.rowBytes, part * tilesPerPart,
                                               std::min(tiles, (part + 1) * tilesPerPart));
                       }});
  };
  const auto addHyperM2d = [&](HyperWeights &h) {
    for (Weight *w : {&h.down, &h.up}) {
      if (w->t->type != GgmlType::Q8_0 && w->t->type != GgmlType::BF16)
        throw std::runtime_error(w->t->name + ": no hyper-connection kernel for type " + typeName(w->t->type));
      addDenseM2d(*w);
    }
  };
  const auto addMoeM2d = [&](const Weight &w, MoeNativePlanes &out, bool isShared) {
    const Tensor &t = *w.t;
    if (!(isShared ? isMoeSharedType(t.type) : isMoeNativeType(t.type)))
      throw std::runtime_error(t.name + ": no matmul2d expert layout for type " + typeName(t.type));
    const PlaneShape shape = moeM2dShape(t);
    const uint32_t experts = isShared ? 1u : uint32_t(t.dims[2]), perPart = 64;
    repacks.push_back({t.name + ":moe_m2d", shape, uint32_t(t.type),
                       [&, shape](BufView buf) {
                         const auto plane = [&](uint64_t offset) {
                           return BufView{buf.buffer, buf.offset + offset, buf.host + offset};
                         };
                         out = {buf, moePlaneSpec(t.type).p1Bytes ? plane(shape.p1Off) : buf, plane(shape.metaOff),
                                uint32_t(t.type), w.K, w.N};
                       },
                       (experts + perPart - 1) / perPart, [=, &t](uint8_t *to, uint32_t part) {
                         repackMoeNativeRange(t, to, to + shape.p1Off, to + shape.metaOff, part * perPart,
                                              std::min(experts, (part + 1) * perPart));
                       }});
  };

  if (options_.globals) {
    addDenseM2d(output);
    if (output.t->type != GgmlType::Q6_K)
      throw std::runtime_error(output.t->name + ": type " + typeName(output.t->type) + ", not Q6_K");
    constexpr uint32_t kPart = 4096;
    repacks.push_back({"output.weight:errors", {uint64_t(output.N) * 4}, uint32_t(output.t->type),
                       [this](BufView buf) { outputErrors = buf; }, (output.N + kPart - 1) / kPart,
                       [this](uint8_t *to, uint32_t part) {
                         q6UpperErrorNorms(output.t->data, output.rowBytes, part * kPart,
                                           std::min(output.N, (part + 1) * kPart), reinterpret_cast<float *>(to));
                       }});
    addHyperM2d(finalHyper);
  }
  for (uint32_t L : boundLayers) {
    LayerWeights &w = layers[L];
    const std::string b = "blk." + std::to_string(L) + ".";
    for (auto [h, name] : {std::pair{&w.mixerHyper, "hc_attn.inject"}, std::pair{&w.ffnHyper, "hc_ffn.inject"}}) {
      const bool isQ8 = h->down.t->type == GgmlType::Q8_0;
      repacks.push_back({b + name, {isQ8 ? kHcInjectQ8Bytes : 4 * 8192 * 4}, isQ8,
                         [h = h](BufView buf) { h->inject = buf; }, 1,
                         [h = h](uint8_t *to, uint32_t) { packHcInject(*h->down.t, to); }});
    }
    if (w.router.t->type != GgmlType::F32)
      throw std::runtime_error(w.router.t->name + ": router of type " + typeName(w.router.t->type) + ", not F32");
    repacks.push_back({b + "router_bf16", {uint64_t(w.router.K) * w.router.N * 2}, 0,
                       [&w](BufView buf) { w.routerBf16 = buf; }, 1,
                       [&w](uint8_t *to, uint32_t) { packRouterBf16(w.router, to); }});

    addHyperM2d(w.mixerHyper);
    addHyperM2d(w.ffnHyper);
    for (Weight *pw : {&w.qkvGate, &w.betaAlpha, &w.ssmOut, &w.q, &w.k, &w.v, &w.o, &w.pleKey, &w.pleValue})
      addDenseM2d(*pw);
    addMoeM2d(w.gateExps, w.gateM2d, false);
    addMoeM2d(w.upExps, w.upM2d, false);
    addMoeM2d(w.downExps, w.downM2d, false);
    addMoeM2d(w.gateShared, w.gateSharedM2d, true);
    addMoeM2d(w.upShared, w.upSharedM2d, true);
    addMoeM2d(w.downShared, w.downSharedM2d, true);
  }

  // Only an engine with the whole model uses the repack cache.
  const std::string cacheDir =
      (options_.allLayers && options_.globals)
          ? RepackCache::resolveCacheDir(options_.useCache, options_.cacheDir)
          : std::string{};
  std::array<uint8_t, 32> fingerprint{};
  if (!cacheDir.empty()) {
    fingerprint = RepackCache::computeFingerprint(*model_);
    repackCachePath_ = RepackCache::cacheFilePath(cacheDir, fingerprint);

    if (repackCache_->openAndValidate(repackCachePath_, fingerprint)) {
      RepackCache::EntryMeta em;
      if (!std::all_of(repacks.begin(), repacks.end(), [&](const Repack &r) {
            return repackCache_->peek(r.key, em) && em.byteSize == r.shape.bytes && em.aux0 == r.shape.p1Off &&
                   em.aux1 == r.shape.metaOff && em.aux2 == r.type;
          })) {
        repackCache_->close();
      } else if (repackCache_->wrapIntoGpu(*gpu_)) {
        for (const Repack &r : repacks) {
          BufView buf;
          repackCache_->lookup(r.key, buf, em);
          r.attach(buf);
        }
        repackCacheHit_ = true;
      }
    }
    RepackCache::removeStale(cacheDir);
  }

  if (!repackCacheHit_) {
    std::vector<RepackCache::WriteItem> items;
    std::vector<std::function<void()>> jobs;
    for (const Repack &r : repacks) {
      const BufView buf = gpu_->alloc(r.shape.bytes, r.key.c_str());
      r.attach(buf);
      items.push_back({r.key, buf.host, r.shape.bytes, r.shape.p1Off, r.shape.metaOff, r.type});
      for (uint32_t part = 0; part < r.parts; ++part) jobs.push_back([&r, buf, part] { r.fill(buf.host, part); });
    }
    parallelFor(jobs.size(), [&](size_t i) { jobs[i](); });
    if (!cacheDir.empty()) RepackCache::saveAtomic(repackCachePath_, fingerprint, items);
  }

  const auto mult = model_->metaUs("qwen4exp.ple.layer_multipliers");
  const auto offs = model_->metaUs("qwen4exp.ple.head_offsets");
  const auto vocab = model_->metaUs("qwen4exp.ple.head_vocab_sizes");
  if (mult.size() != 3 || offs.size() != 16 || vocab.size() != 16) throw std::runtime_error("unexpected PLE hash metadata");
  ple_.table = model_->tensor("per_layer_token_embd.weight").data;
  for (int i = 0; i < 3; ++i) ple_.mult[i] = mult[i];
  for (int i = 0; i < 16; ++i) ple_.offset[i] = uint32_t(offs[i]), ple_.vocab[i] = uint32_t(vocab[i]);
  ple_.eos = model_->hasMeta("qwen4exp.ple.eos_token_id") ? uint32_t(model_->metaU("qwen4exp.ple.eos_token_id")) : 248044;

  const uint32_t ggufCtx = model_->hasMeta("qwen4exp.context_length")
                               ? uint32_t(model_->metaU("qwen4exp.context_length"))
                               : 1048576u;
  uint32_t reqCtx = options_.maxContext;
  if (!reqCtx) reqCtx = kDefaultMaxContext;
  if (reqCtx > ggufCtx)
    throw std::runtime_error("max-context " + std::to_string(reqCtx) + " exceeds model context_length " +
                             std::to_string(ggufCtx));
  maxContext_ = reqCtx;
  maxQsaBlocks_ = (maxContext_ + kQsaBlock - 1) / kQsaBlock;
  maxQsaMaskWords_ = (maxQsaBlocks_ + 31) / 32;
  // Estimate dynamic KV + QSA allocations (10 attention layers if allLayers, else bound count).
  uint32_t attnLayers = 0;
  if (options_.allLayers) {
    attnLayers = kLayers / 4;
  } else {
    for (uint32_t L : options_.layers)
      if ((L + 1) % 4 == 0) ++attnLayers;
  }
  const uint64_t kvQsaPerLayer = uint64_t(maxContext_) * 1040ull + uint64_t(maxQsaBlocks_) * 256ull;
  const uint64_t qsaScratch = uint64_t(kMaxRows) * (uint64_t(maxQsaBlocks_) * 4ull + uint64_t(maxQsaMaskWords_) * 4ull);
  const uint64_t needBytes = uint64_t(attnLayers) * kvQsaPerLayer + qsaScratch;
  const uint64_t physBytes = [[NSProcessInfo processInfo] physicalMemory];
  // Leave headroom for macOS, mmapped model (~20 GB), and repacks (~14 GB).
  if (needBytes > physBytes * 3 / 4)
    throw std::runtime_error("max-context " + std::to_string(maxContext_) + " needs ~" +
                             std::to_string(needBytes / (1024 * 1024)) + " MiB KV/QSA, exceeding available RAM");

  const uint32_t R = kMaxRows;
  auto f = [&](uint64_t n, const char *label) { return gpu_->alloc(n * 4, label); };
  s.tokens = f(R, "tokens");
  s.streams = f(R * 8192, "streams");
  static_assert(kMaxRows >= 16); // dense_m2d_hc_down_low loads kM = 8 (ROW8) or 16 (ROW16) rows directly
  s.n = gpu_->alloc(uint64_t(R) * 8192 * 2, "n");
  s.w0 = f(R * 4, "w0");
  s.w1 = f(R * 4, "w1");
  s.hcWPart = gpu_->alloc(uint64_t(R) * 4 * 16, "hc-w-part");
  s.hcDone = f(R, "hc-done");
  s.lowBf16 = gpu_->alloc(uint64_t(R) * 256 * 2, "low-bf16");
  s.xBf16 = gpu_->alloc(uint64_t(R) * kHidden * 2, "x-bf16");
  s.m2dPartials = gpu_->alloc(2u << 20, "m2d-partials");
  s.m2dCounters = gpu_->alloc(256u * 4u, "m2d-counters");
  s.branch = f(R * kHidden, "branch");
  s.routerLogits = f(uint64_t(kLayers) * R * 256, "router");
  s.ids = f(uint64_t(kLayers) * R * 9, "ids");
  s.routeWeights = f(R * 9, "route-w");
  static_assert(kGroupActive == 257 + kMaxRows * 9);
  s.groups = f(5120, "expert-groups");
  s.routeDone = f(1, "route-done");
  s.expActBf16 = gpu_->alloc(uint64_t(R) * 9 * 512 * 2, "exp-act-bf16");
  s.expOutBf16 = gpu_->alloc(uint64_t(R) * 9 * kHidden * 2, "exp-out-bf16");
  s.pleEntries = gpu_->alloc(R * kPleBlocks * kPleBlockBytes, "ple-entries");
  s.pleRows = f(R * 2048, "ple-rows");
  s.pleK = f(R * 8192, "ple-k");
  s.pleV = f(R * kHidden, "ple-v");
  s.pleCin = f(R * 8192, "ple-cin");
  s.pleGated = f(R * 8192, "ple-gated");
  s.captures = f(R * 5 * kHidden, "captures");
  s.pleHist = f(9 * 8192, "ple-hist");
  s.logits = f(uint64_t(R) * kVocab, "logits");
  s.argmax = f(R, "argmax");
  s.headNorms = f(R, "head-norms");
  s.headBounds = f(uint64_t(R) * (kVocab / 32) * 2, "head-bounds");
  s.headTiles = f(R + kVocab / 32, "head-tiles");
  s.headGroups = f(3, "head-groups");
  s.headScores = f(uint64_t(R + kVocab / 32) * R * 2, "head-scores");
  s.P = f(R * 12288, "gdn-p");
  s.BA = f(R * 64, "gdn-ba");
  s.hOutBf16 = gpu_->alloc(uint64_t(R) * 4096 * 2, "gdn-h-bf16");
  s.Q = f(R * 8192, "attn-q");
  s.K = f(R * 512, "attn-k");
  s.V = f(R * 512, "attn-v");
  s.qOut = f(R * 4096, "attn-qn");
  s.gOutBf16 = gpu_->alloc(uint64_t(R) * 4096 * 2, "attn-g-bf16");
  s.attnPart = f(uint64_t(R) * 16 * kAttnMaxSplits * kAttnPart, "attn-part");
  s.qsaQBf = gpu_->alloc(uint64_t(R) * kQsaHeads * kQsaDim * 2, "qsa-q-bf");
  s.qsaBlockKeys = gpu_->alloc(uint64_t(R) * kQsaDim * 2, "qsa-block-keys");
  s.qsaScores = f(uint64_t(R) * maxQsaBlocks_, "qsa-scores");
  s.qsaMask = gpu_->alloc(uint64_t(R) * maxQsaMaskWords_ * 4, "qsa-mask");
  s.qsaList = gpu_->alloc(uint64_t(R) * kQsaMaxSelected * 4, "qsa-list");
  s.qsaCounts = gpu_->alloc(uint64_t(R) * 4, "qsa-counts");

  state.resize(kLayers);
  for (uint32_t L = 0; L < kLayers; ++L) {
    LayerState &st = state[L];
    if ((L + 1) % 4 == 0) {
      const uint64_t kvCap = (uint64_t(maxContext_) + 3ull) & ~3ull;
      st.kCodes = gpu_->alloc(kvCap * 2 * 256, "k-codes");
      st.vCodes = gpu_->alloc(kvCap * 2 * 256, "v-codes");
      st.kScales = f(uint64_t(maxContext_) * 2, "k-scales");
      st.vScales = f(uint64_t(maxContext_) * 2, "v-scales");
      st.qsaIndex = gpu_->alloc(uint64_t(maxQsaBlocks_) * kQsaDim * 2, "qsa-index");
      st.qsaPending = gpu_->alloc(2ull * kQsaPending * kQsaDim * 2, "qsa-pending");
      st.qsaKeyTape[0] = gpu_->alloc(uint64_t(R) * kQsaDim * 2, "qsa-tape0");
      st.qsaKeyTape[1] = gpu_->alloc(uint64_t(R) * kQsaDim * 2, "qsa-tape1");
    } else {
      st.S = f(32 * 128 * 128, "gdn-state");
      st.conv = f(3 * 8192, "gdn-conv");
      st.tape[0] = gpu_->alloc(kGdnTapeBytes, "gdn-tape0");
      st.tape[1] = gpu_->alloc(kGdnTapeBytes, "gdn-tape1");
    }
  }

  // inv_freq[i] = 1 / f32(base^(i/32)), the power in double (docs/spec/gdn_attention.md §3.2).
  const double base = model_->hasMeta("qwen4exp.rope.freq_base") ? model_->metaF("qwen4exp.rope.freq_base") : 1e7;
  invFreq = f(32, "inv-freq");
  for (uint32_t i = 0; i < 32; ++i)
    reinterpret_cast<float *>(invFreq.host)[i] = 1.0f / float(std::pow(double(float(base)), double(float(i) / 32.0f)));
}

void Engine::bindLayer(uint32_t L) {
  LayerWeights &w = layers.at(L);
  const std::string b = "blk." + std::to_string(L) + ".";
  w.attention = (L + 1) % 4 == 0;
  w.mixerHyper = hyper(b + "hc_attn", true);
  w.ffnHyper = hyper(b + "hc_ffn", true);
  if (w.attention) {
    w.q = weight(b + "attn_q.weight");
    w.k = weight(b + "attn_k.weight");
    w.v = weight(b + "attn_v.weight");
    w.o = weight(b + "attn_output.weight");
    w.qNorm = f32(b + "attn_q_norm.weight");
    w.kNorm = f32(b + "attn_k_norm.weight");
    w.qsaQProj = view(model_->tensor(b + "indexer.q_proj.weight"));
    w.qsaKProj = view(model_->tensor(b + "indexer.k_proj.weight"));
    w.qsaQNorm = f32(b + "indexer.q_norm.weight");
    w.qsaKNorm = f32(b + "indexer.k_norm.weight");
  } else {
    w.qkvGate = weight(b + "attn_qkv_gate.weight");
    w.betaAlpha = weight(b + "ssm_beta_alpha.weight");
    w.ssmOut = weight(b + "ssm_out.weight");
    w.ssmA = f32(b + "ssm_a");
    w.ssmDtBias = f32(b + "ssm_dt.bias");
    w.ssmNorm = f32(b + "ssm_norm.weight");
    w.ssmConv = f32(b + "ssm_conv1d.weight");
  }
  w.router = weight(b + "ffn_gate_inp.weight");
  w.sharedGate = f32(b + "ffn_gate_inp_shexp.weight");
  w.gateExps = weight(b + "ffn_gate_exps.weight");
  w.upExps = weight(b + "ffn_up_exps.weight");
  w.downExps = weight(b + "ffn_down_exps.weight");
  w.gateShared = weight(b + "ffn_gate_shexp.weight");
  w.upShared = weight(b + "ffn_up_shexp.weight");
  w.downShared = weight(b + "ffn_down_shexp.weight");
  if (L == 1) {
    w.pleKey = weight(b + "ple_key.weight");
    w.pleValue = weight(b + "ple_value.weight");
    w.pleKeyNorm = f32(b + "ple_norm_key.weight");
    w.pleQueryNorm = f32(b + "ple_norm_query.weight");
    w.pleConvNorm = f32(b + "ple_norm_conv.weight");
    w.pleTaps = f32(b + "ple_conv1d.weight");
  }
}

BufView Engine::view(const Tensor &t) {
  if (t.bytes < (1u << 20)) {
    BufView out = gpu_->alloc(t.bytes, t.name.c_str());
    std::memcpy(out.host, t.data, t.bytes);
    return out;
  }
  const uint64_t pad = reinterpret_cast<uintptr_t>(t.data) % Gpu::kPage;
  const BufView pages = gpu_->wrap(const_cast<uint8_t *>(t.data) - pad, t.bytes + pad);
  return {pages.buffer, pad, pages.host + pad};
}

Weight Engine::weight(const std::string &name) {
  const Tensor &t = model_->tensor(name);
  Weight w;
  w.t = &t;
  w.K = uint32_t(t.dims[0]);
  w.N = uint32_t(t.dims.size() > 1 ? t.dims[1] : 1);
  w.rowBytes = t.rowBytes();
  w.expertBytes = w.rowBytes * w.N;
  return w;
}

BufView Engine::f32(const std::string &name) {
  const Tensor &t = model_->tensor(name);
  if (t.type == GgmlType::F32) return view(t);
  BufView out = gpu_->alloc(t.elements() * 4, name.c_str());
  dequantize(t.type, t.data, 0, t.elements(), reinterpret_cast<float *>(out.host));
  return out;
}

HyperWeights Engine::hyper(const std::string &stem, bool inject) {
  HyperWeights h;
  h.norm = f32(stem + "_norm.weight");
  h.up = weight(stem + "_up.weight");
  if (inject) {
    h.down = weight(stem + "_down_inject.weight");
    h.down.N = 256; // rows 256..259 are the injection rows (repacked in Engine::Engine)
  } else {
    h.down = weight(stem + "_down.weight");
  }
  return h;
}

} // namespace q4e
