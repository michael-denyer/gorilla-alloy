#include "engine.hpp"

#include "dequant.hpp"
#include "dense_m2d_pack.hpp"
#include "dense_repack.hpp"
#include "repack_cache.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <Foundation/Foundation.h>

namespace q4e {

namespace {

uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

struct InjectTarget {
  HyperWeights *h = nullptr;
  std::string key;
  uint64_t bytes = 0;
  bool isQ8 = false;
};

struct RouterTarget {
  LayerWeights *w = nullptr;
  std::string key;
};

struct TileTarget {
  Weight *w = nullptr;
  std::string key;
  uint64_t bytes = 0;
};

struct DenseM2dTarget {
  Weight *w = nullptr;
  std::string key;
  uint64_t bytes = 0;
  uint64_t p1Off = 0;
  uint64_t metaOff = 0;
  uint32_t type = 0;
};

struct MoeM2dTarget {
  const Tensor *t = nullptr;
  MoeNativePlanes *out = nullptr;
  std::string key;
  uint64_t bytes = 0;
  uint64_t p1Off = 0;
  uint64_t metaOff = 0;
  uint32_t type = 0;
  uint32_t K = 0;
  uint32_t N = 0;
  bool isShared = false;
};

struct ExpertQ4Target {
  const Tensor *t = nullptr;
  ExpertQ4 *out = nullptr;
  std::string key;
  uint64_t bytes = 0;
  uint64_t scOff = 0;
  uint64_t dOff = 0;
  uint32_t canonType = 0;
  uint32_t K = 0;
  uint32_t N = 0;
  bool is98 = false;
};

void computeDenseM2dShape(const Weight &w, uint64_t &bytes, uint64_t &p1Off, uint64_t &metaOff) {
  const DenseM2dLayout L = denseM2dLayout(uint32_t(w.t->type));
  const uint64_t G = w.K / 32;
  const uint64_t p0Bytes = uint64_t(w.N) * G * L.p0Bytes;
  const uint64_t p1Bytes = uint64_t(w.N) * G * L.p1Bytes;
  const uint64_t metaBytes = uint64_t(w.N) * (G / L.metaGroups) * L.metaBytes;
  p1Off = p1Bytes ? alignUp16(p0Bytes) : 0;
  metaOff = metaBytes ? alignUp16(p1Bytes ? (p1Off + p1Bytes) : p0Bytes) : 0;
  bytes = metaBytes ? (metaOff + metaBytes) : (p1Bytes ? (p1Off + p1Bytes) : p0Bytes);
}

void computeMoeM2dShape(const Tensor &t, bool isShared, uint64_t &bytes, uint64_t &p1Off, uint64_t &metaOff) {
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
  const uint32_t E = isShared ? 1u : uint32_t(t.dims[2]);
  const uint32_t G = K / 32, U = K / 256;
  const MoePlaneSpec sp = moePlaneSpec(t.type);
  const uint64_t p0Bytes = uint64_t(E) * N * G * sp.p0Bytes;
  const uint64_t p1Bytes = uint64_t(E) * N * G * sp.p1Bytes;
  const uint64_t metaBytes = uint64_t(E) * N * U * sp.metaBytes;
  p1Off = align256(p0Bytes);
  metaOff = align256(p1Off + p1Bytes);
  bytes = metaOff + metaBytes;
}

void computeExpertQ4Shape(const Tensor &t, uint64_t &bytes, uint64_t &scOff, uint64_t &dOff, uint32_t &canonType,
                          bool &is98) {
  const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]), E = uint32_t(t.dims[2]);
  const uint32_t blkPerRow = K / 256;
  is98 = (t.type == GgmlType::IQ2_S || t.type == GgmlType::IQ2_XS || t.type == GgmlType::IQ3_XXS);
  const bool isIQ2 = (t.type == GgmlType::IQ2_S || t.type == GgmlType::IQ2_XS);
  const uint64_t q4Bytes = uint64_t(E) * N * blkPerRow * (is98 ? 96ull : 128ull);
  const uint64_t scBytes = is98 ? 0ull : (uint64_t(E) * N * blkPerRow * 4ull);
  const uint64_t dBytes = uint64_t(E) * N * blkPerRow * 2ull;
  scOff = align256(q4Bytes);
  dOff = align256(scOff + scBytes);
  bytes = dOff + dBytes;
  canonType = isIQ2 ? 22u : uint32_t(t.type);
}

void buildHcInject(Gpu &gpu, HyperWeights &h) {
  const Tensor &t = *h.down.t;
  if (t.type == GgmlType::Q8_0) {
    // Lossless interleaved Q8_0: char4[2048][4] (32768 B) | half4[256] scales (2048 B) = 34816 B (-73% vs F32).
    h.inject = gpu.alloc(4 * 8192 + 4 * 256 * 2, "inject-q8");
    auto *qs = reinterpret_cast<uint8_t *>(h.inject.host);
    auto *sc = reinterpret_cast<uint16_t *>(h.inject.host + 4 * 8192);
    const uint64_t rb = t.rowBytes();
    for (uint32_t j = 0; j < 4; ++j) {
      const uint8_t *row = t.data + uint64_t(256 + j) * rb;
      for (uint32_t b = 0; b < 256; ++b) {
        const uint8_t *blk = row + uint64_t(b) * 34;
        std::memcpy(sc + b * 4 + j, blk, 2);
        for (uint32_t g = 0; g < 8; ++g) {
          std::memcpy(qs + ((b * 8 + g) * 4 + j) * 4, blk + 2 + g * 4, 4);
        }
      }
    }
  } else {
    h.inject = gpu.alloc(4 * 8192 * 4, "inject");
    for (uint32_t j = 0; j < 4; ++j)
      dequantizeRow(t, 256 + j, reinterpret_cast<float *>(h.inject.host) + j * 8192);
  }
}

void buildRouterBf16(Gpu &gpu, LayerWeights &w) {
  if (!w.router || w.router.t->type != GgmlType::F32) return;
  const uint64_t n = uint64_t(w.router.K) * w.router.N;
  const auto *src = reinterpret_cast<const uint32_t *>(w.router.t->data);
  for (uint64_t i = 0; i < n; ++i)
    if (src[i] & 0xFFFFu) return;
  w.routerBf16 = gpu.alloc(n * 2, "router-bf16");
  auto *dst = reinterpret_cast<uint16_t *>(w.routerBf16.host);
  for (uint64_t i = 0; i < n; ++i) dst[i] = uint16_t(src[i] >> 16);
}

} // namespace

Engine::~Engine() = default;

Engine::Engine(const std::string &gguf, const std::string &metallib, const EngineOptions &options)
    : model_(std::make_unique<GgufModel>(gguf)), repackCache_(std::make_unique<RepackCache>()),
      gpu_(std::make_unique<Gpu>(metallib)), options_(options) {
  if (!options_.copyWeights)
    for (auto &f : model_->files) files_.push_back(gpu_->wrap(f.base, f.size));

  if (options_.globals) {
    if (!options_.copyWeights) {
      embedding = weight("token_embd.weight");
      pleTable = weight("per_layer_token_embd.weight");
    }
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

  const bool noTile = (std::getenv("Q4E_NO_TILE") && std::getenv("Q4E_NO_TILE")[0] == '1');
  const bool noM2d = (std::getenv("Q4E_NO_M2D") && std::getenv("Q4E_NO_M2D")[0] == '1');
  const bool noQ4 = (std::getenv("Q4E_NO_Q4_EXPERTS") && std::getenv("Q4E_NO_Q4_EXPERTS")[0] == '1');
  const bool noM2dMoe = (std::getenv("Q4E_NO_M2D_MOE") && std::getenv("Q4E_NO_M2D_MOE")[0] == '1');
  const bool fuseSharedM2d = options_.groupExperts && !noQ4 && !noM2dMoe;

  // Collect all repack targets deterministically so cache hit and cache miss+save agree 100%.
  std::vector<InjectTarget> injectTargets;
  std::vector<RouterTarget> routerTargets;
  std::vector<TileTarget> tileTargets;
  std::vector<DenseM2dTarget> denseM2dTargets;
  std::vector<MoeM2dTarget> moeM2dTargets;
  std::vector<ExpertQ4Target> expertQ4Targets;

  auto addDenseM2d = [&](Weight &w) {
    if (!w || !denseM2dSupported(uint32_t(w.t->type), w.K, w.N)) return;
    uint64_t bytes = 0, p1Off = 0, metaOff = 0;
    computeDenseM2dShape(w, bytes, p1Off, metaOff);
    denseM2dTargets.push_back({&w, w.t->name + ":m2d", bytes, p1Off, metaOff, uint32_t(w.t->type)});
  };
  auto addTile = [&](Weight &w) {
    if (!w) return;
    const uint64_t bytes = denseRepackBytes(uint32_t(w.t->type), w.K, w.N);
    if (!bytes) return;
    tileTargets.push_back({&w, w.t->name + ":tile", bytes});
  };

  if (!noM2d && options_.globals) {
    addDenseM2d(output);
    addDenseM2d(finalHyper.down);
    addDenseM2d(finalHyper.up);
  }
  for (uint32_t L : boundLayers) {
    LayerWeights &w = layers[L];
    const std::string b = "blk." + std::to_string(L) + ".";
    for (auto [ph, tag] : {std::pair{&w.mixerHyper, "hc_attn.inject"}, std::pair{&w.ffnHyper, "hc_ffn.inject"}}) {
      const bool isQ8 = ph->down.t->type == GgmlType::Q8_0;
      const uint64_t bytes = isQ8 ? (4 * 8192 + 4 * 256 * 2) : (4 * 8192 * 4);
      injectTargets.push_back({ph, b + tag, bytes, isQ8});
    }
    routerTargets.push_back({&w, b + "router_bf16"});

    const bool skipSharedTile = options_.groupExperts && !noQ4 && !noM2dMoe &&
                                w.gateShared && isMoeSharedType(w.gateShared.t->type) &&
                                w.upShared && isMoeSharedType(w.upShared.t->type) &&
                                w.downShared && isMoeSharedType(w.downShared.t->type);
    if (!noTile) {
      if (!skipSharedTile) {
        addTile(w.gateShared);
        addTile(w.upShared);
      }
      if (noM2d) {
        for (Weight *pw : {&w.mixerHyper.down, &w.mixerHyper.up, &w.ffnHyper.down, &w.ffnHyper.up,
                           &w.qkvGate, &w.betaAlpha, &w.ssmOut, &w.q, &w.k, &w.v, &w.o})
          addTile(*pw);
        if (!skipSharedTile) addTile(w.downShared);
      }
    }
    if (!noM2d) {
      for (Weight *pw : {&w.mixerHyper.down, &w.mixerHyper.up, &w.ffnHyper.down, &w.ffnHyper.up,
                         &w.qkvGate, &w.betaAlpha, &w.ssmOut, &w.q, &w.k, &w.v, &w.o,
                         &w.pleKey, &w.pleValue})
        addDenseM2d(*pw);
      if (!fuseSharedM2d) addDenseM2d(w.downShared);
    }
    if (!noQ4 && !noM2dMoe) {
      for (auto [wt, out] : {std::pair{&w.gateExps, &w.gateM2d}, std::pair{&w.upExps, &w.upM2d},
                             std::pair{&w.downExps, &w.downM2d}}) {
        if (!*wt || !isMoeNativeType(wt->t->type) || wt->K % 256 != 0 || wt->N % 64 != 0) continue;
        uint64_t bytes = 0, p1Off = 0, metaOff = 0;
        computeMoeM2dShape(*wt->t, false, bytes, p1Off, metaOff);
        moeM2dTargets.push_back({wt->t, out, wt->t->name + ":moe_m2d", bytes, p1Off, metaOff,
                                 uint32_t(wt->t->type), wt->K, wt->N, false});
      }
      if (fuseSharedM2d) {
        for (auto [wt, out] : {std::pair{&w.gateShared, &w.gateSharedM2d}, std::pair{&w.upShared, &w.upSharedM2d},
                               std::pair{&w.downShared, &w.downSharedM2d}}) {
          if (!*wt || !isMoeSharedType(wt->t->type) || wt->K % 256 != 0 || wt->N % 64 != 0) continue;
          uint64_t bytes = 0, p1Off = 0, metaOff = 0;
          computeMoeM2dShape(*wt->t, true, bytes, p1Off, metaOff);
          moeM2dTargets.push_back({wt->t, out, wt->t->name + ":moe_m2d", bytes, p1Off, metaOff,
                                   uint32_t(wt->t->type), wt->K, wt->N, true});
        }
      }
    } else if (!noQ4) {
      for (auto [wt, out] : {std::pair{&w.gateExps, &w.gateQ4}, std::pair{&w.upExps, &w.upQ4},
                             std::pair{&w.downExps, &w.downQ4}}) {
        if (!*wt || !isRepackableExpertType(wt->t->type) || wt->K % 256 != 0) continue;
        uint64_t bytes = 0, scOff = 0, dOff = 0;
        uint32_t canonType = 0;
        bool is98 = false;
        computeExpertQ4Shape(*wt->t, bytes, scOff, dOff, canonType, is98);
        expertQ4Targets.push_back({wt->t, out, wt->t->name + ":expert_q4", bytes, scOff, dOff,
                                   canonType, wt->K, wt->N, is98});
      }
    }
  }

  // Persistent repack cache applies to full-model non-copy runs.
  const std::string cacheDir =
      (options_.allLayers && options_.globals && !options_.copyWeights)
          ? RepackCache::resolveCacheDir(options_.useCache, options_.cacheDir)
          : std::string{};
  RepackCache::ModeFlags modeFlags{!noM2d, !noQ4, !noM2dMoe, fuseSharedM2d, !noTile, options_.groupExperts};
  std::array<uint8_t, 32> fingerprint{};
  if (!cacheDir.empty()) {
    fingerprint = RepackCache::computeFingerprint(*model_, modeFlags);
    repackCachePath_ = RepackCache::cacheFilePath(cacheDir, fingerprint);

    if (repackCache_->openAndValidate(repackCachePath_, fingerprint, modeFlags.pack())) {
      bool allValid = true;
      RepackCache::EntryMeta em{};
      for (const auto &it : injectTargets)
        if (!repackCache_->peek(it.key, em) || em.byteSize != it.bytes || em.aux2 != uint32_t(it.isQ8))
          allValid = false;
      for (const auto &rt : routerTargets) {
        const uint64_t expected = rt.w->router ? uint64_t(rt.w->router.K) * rt.w->router.N * 2 : 0;
        if (!repackCache_->peek(rt.key, em) || (em.byteSize != 0 && em.byteSize != expected))
          allValid = false;
      }
      for (const auto &tt : tileTargets)
        if (!repackCache_->peek(tt.key, em) || em.byteSize != tt.bytes || em.aux2 != uint32_t(tt.w->t->type))
          allValid = false;
      for (const auto &dt : denseM2dTargets)
        if (!repackCache_->peek(dt.key, em) || em.byteSize != dt.bytes || em.aux0 != dt.p1Off ||
            em.aux1 != dt.metaOff || em.aux2 != dt.type)
          allValid = false;
      for (const auto &mt : moeM2dTargets)
        if (!repackCache_->peek(mt.key, em) || em.byteSize != mt.bytes || em.aux0 != mt.p1Off ||
            em.aux1 != mt.metaOff || em.aux2 != mt.type)
          allValid = false;
      for (const auto &qt : expertQ4Targets)
        if (!repackCache_->peek(qt.key, em) || em.byteSize != qt.bytes || em.aux0 != qt.scOff ||
            em.aux1 != qt.dOff || em.aux2 != qt.canonType)
          allValid = false;

      if (allValid && repackCache_->wrapIntoGpu(*gpu_)) {
        BufView bv{};
        for (const auto &it : injectTargets) {
          repackCache_->lookup(it.key, bv, em);
          it.h->inject = bv;
        }
        for (const auto &rt : routerTargets) {
          repackCache_->lookup(rt.key, bv, em);
          if (em.byteSize > 0) rt.w->routerBf16 = bv;
        }
        for (const auto &tt : tileTargets) {
          repackCache_->lookup(tt.key, bv, em);
          tt.w->tileView = bv;
        }
        for (const auto &dt : denseM2dTargets) {
          repackCache_->lookup(dt.key, bv, em);
          dt.w->m2d = {bv, dt.p1Off, dt.metaOff};
        }
        for (const auto &mt : moeM2dTargets) {
          repackCache_->lookup(mt.key, bv, em);
          const MoePlaneSpec sp = moePlaneSpec(mt.t->type);
          mt.out->p0 = bv;
          mt.out->p1 = sp.p1Bytes ? BufView{bv.buffer, bv.offset + mt.p1Off, bv.host + mt.p1Off} : bv;
          mt.out->meta = BufView{bv.buffer, bv.offset + mt.metaOff, bv.host + mt.metaOff};
          mt.out->type = mt.type;
          mt.out->K = mt.K;
          mt.out->N = mt.N;
        }
        for (const auto &qt : expertQ4Targets) {
          repackCache_->lookup(qt.key, bv, em);
          qt.out->q4 = bv;
          qt.out->sc = qt.is98 ? BufView{} : BufView{bv.buffer, bv.offset + qt.scOff, bv.host + qt.scOff};
          qt.out->d = BufView{bv.buffer, bv.offset + qt.dOff, bv.host + qt.dOff};
          qt.out->type = qt.canonType;
          qt.out->K = qt.K;
          qt.out->N = qt.N;
        }
        repackCacheHit_ = true;
        repackCacheBytes_ = repackCache_->fileSize();
      } else if (!allValid) {
        repackCache_->close();
      }
    }
  }

  if (!repackCacheHit_) {
    for (const auto &it : injectTargets) buildHcInject(*gpu_, *it.h);
    for (const auto &rt : routerTargets) buildRouterBf16(*gpu_, *rt.w);
    for (const auto &tt : tileTargets) tt.w->tileView = denseRepackWeight(*gpu_, *tt.w);

    if (!denseM2dTargets.empty()) {
      std::vector<DenseM2dJob> m2dJobs;
      for (const auto &dt : denseM2dTargets) enqueueDenseM2dJobs(*gpu_, *dt.w, m2dJobs);
      runDenseM2dJobsParallel(m2dJobs);
    }

    if (!moeM2dTargets.empty()) {
      std::vector<MoeNativeRepackJob> jobs;
      for (const auto &mt : moeM2dTargets) {
        *mt.out = allocMoeNativePlanes(*gpu_, *mt.t);
        if (mt.isShared) {
          jobs.push_back({mt.t, mt.out, 0, 1});
        } else {
          const uint32_t E = uint32_t(mt.t->dims[2]);
          for (uint32_t e0 = 0; e0 < E; e0 += 64)
            jobs.push_back({mt.t, mt.out, e0, std::min(E, e0 + 64)});
        }
      }
      repackMoeNativeJobsParallel(jobs);
    } else if (!expertQ4Targets.empty()) {
      std::vector<RepackJob> jobs;
      for (const auto &qt : expertQ4Targets) {
        *qt.out = allocExpertQ4(*gpu_, *qt.t);
        const uint32_t E = uint32_t(qt.t->dims[2]);
        for (uint32_t e0 = 0; e0 < E; e0 += 64)
          jobs.push_back({qt.t, qt.out, e0, std::min(E, e0 + 64)});
      }
      repackExpertJobsParallel(jobs);
    }

    if (!cacheDir.empty()) {
      std::vector<RepackCache::WriteItem> items;
      items.reserve(injectTargets.size() + routerTargets.size() + tileTargets.size() + denseM2dTargets.size() +
                    moeM2dTargets.size() + expertQ4Targets.size());
      for (const auto &it : injectTargets)
        items.push_back({it.key, it.h->inject.host, it.bytes, 0, 0, uint32_t(it.isQ8), 0});
      for (const auto &rt : routerTargets) {
        const uint64_t bytes = rt.w->routerBf16.buffer ? uint64_t(rt.w->router.K) * rt.w->router.N * 2 : 0;
        items.push_back({rt.key, bytes ? rt.w->routerBf16.host : nullptr, bytes, 0, 0, 0, 0});
      }
      for (const auto &tt : tileTargets)
        items.push_back({tt.key, tt.w->tileView.host, tt.bytes, 0, 0, uint32_t(tt.w->t->type), 0});
      for (const auto &dt : denseM2dTargets)
        items.push_back({dt.key, dt.w->m2d.buf.host, dt.bytes, dt.p1Off, dt.metaOff, dt.type, 0});
      for (const auto &mt : moeM2dTargets)
        items.push_back({mt.key, mt.out->p0.host, mt.bytes, mt.p1Off, mt.metaOff, mt.type, 0});
      for (const auto &qt : expertQ4Targets)
        items.push_back({qt.key, qt.out->q4.host, qt.bytes, qt.scOff, qt.dOff, qt.canonType, 0});
      RepackCache::saveAtomic(repackCachePath_, fingerprint, modeFlags.pack(), items, &repackCacheBytes_);
    }
  }

  const auto mult = model_->metaUs("qwen4exp.ple.layer_multipliers");
  const auto offs = model_->metaUs("qwen4exp.ple.head_offsets");
  const auto vocab = model_->metaUs("qwen4exp.ple.head_vocab_sizes");
  if (mult.size() != 3 || offs.size() != 16 || vocab.size() != 16) throw std::runtime_error("unexpected PLE hash metadata");
  for (int i = 0; i < 3; ++i) ple.mult[i] = mult[i];
  for (int i = 0; i < 16; ++i) ple.offset[i] = uint32_t(offs[i]), ple.vocab[i] = uint32_t(vocab[i]);
  ple.eos = model_->hasMeta("qwen4exp.ple.eos_token_id") ? uint32_t(model_->metaU("qwen4exp.ple.eos_token_id")) : 248044;

  const uint32_t ggufCtx = model_->hasMeta("qwen4exp.context_length")
                               ? uint32_t(model_->metaU("qwen4exp.context_length"))
                               : 1048576u;
  uint32_t reqCtx = options_.maxContext ? options_.maxContext : kDefaultMaxContext;
  if (const char *envCtx = std::getenv("Q4E_MAX_CONTEXT"); envCtx && envCtx[0]) {
    const unsigned long parsed = std::strtoul(envCtx, nullptr, 10);
    if (parsed > 0) reqCtx = uint32_t(parsed);
  }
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
  s.before = f(2 * R, "before");
  s.streams = f(R * 8192, "streams");
  s.n = f(R * 8192, "n");
  s.nBf16 = gpu_->alloc(uint64_t(R) * 8192 * 2, "n-bf16");
  s.w0 = f(R * 4, "w0");
  s.w1 = f(R * 4, "w1");
  s.low = f(R * 256, "low");
  s.lowBf16 = gpu_->alloc(uint64_t(R) * 256 * 2, "low-bf16");
  s.g = f(R * 8192, "g");
  s.x = f(R * kHidden, "x");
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
  s.expGate = f(R * 9 * 512, "exp-gate");
  s.expUp = f(R * 9 * 512, "exp-up");
  s.expAct = f(R * 9 * 512, "exp-act");
  s.expOut = f(R * 9 * kHidden, "exp-out");
  s.expActBf16 = gpu_->alloc(uint64_t(R) * 9 * 512 * 2, "exp-act-bf16");
  s.expOutBf16 = gpu_->alloc(uint64_t(R) * 9 * kHidden * 2, "exp-out-bf16");
  s.pleIdx = f(R * 16, "ple-idx");
  s.pleRows = f(R * 2048, "ple-rows");
  s.pleK = f(R * 8192, "ple-k");
  s.pleV = f(R * kHidden, "ple-v");
  s.pleCin = f(R * 8192, "ple-cin");
  s.pleGated = f(R * 8192, "ple-gated");
  s.captures = f(R * 5 * kHidden, "captures");
  s.pleHist = f(9 * 8192, "ple-hist");
  s.logits = f(uint64_t(R) * kVocab, "logits");
  s.argmax = f(R, "argmax");
  s.P = f(R * 12288, "gdn-p");
  s.BA = f(R * 64, "gdn-ba");
  s.u = f(R * 8192, "gdn-u");
  s.q = f(R * 2048, "gdn-q");
  s.o = f(R * 4096, "gdn-o");
  s.hOut = f(R * 4096, "gdn-h");
  s.hOutBf16 = gpu_->alloc(uint64_t(R) * 4096 * 2, "gdn-h-bf16");
  s.Q = f(R * 8192, "attn-q");
  s.K = f(R * 512, "attn-k");
  s.V = f(R * 512, "attn-v");
  s.qOut = f(R * 4096, "attn-qn");
  s.gOut = f(R * 4096, "attn-g");
  s.gOutBf16 = gpu_->alloc(uint64_t(R) * 4096 * 2, "attn-g-bf16");
  s.attnPart = f(uint64_t(R) * 16 * kAttnMaxSplits * kAttnPart, "attn-part");
  s.qsaQ = f(uint64_t(R) * kQsaHeads * kQsaDim, "qsa-q");
  s.qsaK = f(uint64_t(R) * kQsaDim, "qsa-k");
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
      st.kCodes = gpu_->alloc(uint64_t(maxContext_) * 2 * 256, "k-codes");
      st.vCodes = gpu_->alloc(uint64_t(maxContext_) * 2 * 256, "v-codes");
      st.kScales = f(uint64_t(maxContext_) * 2, "k-scales");
      st.vScales = f(uint64_t(maxContext_) * 2, "v-scales");
      st.qsaIndex = gpu_->alloc(uint64_t(maxQsaBlocks_) * kQsaDim * 2, "qsa-index");
      st.qsaPending = gpu_->alloc(2ull * kQsaPending * kQsaDim * 2, "qsa-pending");
      st.qsaKeyTape[0] = gpu_->alloc(uint64_t(R) * kQsaDim * 2, "qsa-tape0");
      st.qsaKeyTape[1] = gpu_->alloc(uint64_t(R) * kQsaDim * 2, "qsa-tape1");
    } else {
      st.S = f(32 * 128 * 128, "gdn-state");
      st.conv = f(3 * 8192, "gdn-conv");
      st.tape[0] = f(uint64_t(R) * kGdnTapeStride, "gdn-tape0");
      st.tape[1] = f(uint64_t(R) * kGdnTapeStride, "gdn-tape1");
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
    w.qsaQProj = weight(b + "indexer.q_proj.weight");
    w.qsaKProj = weight(b + "indexer.k_proj.weight");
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
  if (options_.copyWeights) {
    BufView out = gpu_->alloc(t.bytes, t.name.c_str());
    std::memcpy(out.host, t.data, t.bytes);
    return out;
  }
  const BufView &file = files_[t.file];
  return {file.buffer, t.offset, file.host + t.offset};
}

Weight Engine::weight(const std::string &name) {
  const Tensor &t = model_->tensor(name);
  Weight w;
  w.t = &t;
  w.view = view(t);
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
