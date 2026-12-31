#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "../kernels/prefill_args.h"

static uint16_t f2bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return uint16_t((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return uint16_t(u >> 16);
}
static float bf162f(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}
static float rbf(float x) { return bf162f(f2bf16(x)); }

static id<MTLComputePipelineState> loadPipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
  NSError *err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) {
    std::fprintf(stderr, "Missing kernel: %s\n", name);
    std::exit(2);
  }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    std::fprintf(stderr, "Pipeline error %s: %s\n", name, err.localizedDescription.UTF8String);
    std::exit(2);
  }
  return pso;
}

static id<MTLBuffer> mkBuf(id<MTLDevice> dev, size_t bytes, const void *src = nullptr) {
  size_t sz = std::max<size_t>(bytes, 16);
  id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (src && bytes) std::memcpy(b.contents, src, bytes);
  else std::memset(b.contents, 0, sz);
  return b;
}

static uint32_t qsaScoreKey(float s) {
  if (s > 0.f) {
    uint32_t u;
    std::memcpy(&u, &s, 4);
    return u;
  }
  return 0u;
}

static int testQsaSelect(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
  auto pso = loadPipe(dev, lib, "prefill_qsa_select");
  int fails = 0;

  struct Case {
    const char *name;
    uint32_t complete;
    int kind;
  };
  const Case cases[] = {
    {"all_zeros_513", 513, 0},
    {"all_zeros_1921", 1921, 0},
    {"all_zeros_5000", 5000, 0},
    {"all_zeros_8192", 8192, 0},
    {"all_zeros_10000_gt32k", 10000, 0},
    {"all_equal_pos_2500", 2500, 1},
    {"all_equal_pos_8192", 8192, 1},
    {"same_top12_1920_fast", 4000, 2},
    {"same_top12_1921_fallback", 4000, 3},
    {"same_top12_2500_shuffled", 4000, 4},
    {"500_gt_plus_1500_eq_fast", 4000, 5},
    {"500_gt_plus_2000_eq_fallback", 4000, 6},
    {"neg_nan_inf_subnorm_zeros", 4000, 7},
    {"exact_512_top_bin_all", 4000, 8},
    {"complete_512_early_ret", 512, 9},
    {"random_5664", 5664, 10},
    {"all_neg_2500", 2500, 11},
    {"many_tiny_inf_nan_10000", 10000, 12},
  };

  std::mt19937 rng(12345);
  for (const auto &tc : cases) {
    const uint32_t complete = tc.complete;
    const uint32_t pos0 = complete * 4u - 1u;
    const uint32_t maskWords = (complete + 31u) / 32u;
    const uint32_t stride = ((complete + 63u) / 64u) * 64u;
    std::vector<float> scores(stride, -999.0f);

    if (tc.kind == 0) {
      std::fill_n(scores.begin(), complete, 0.0f);
    } else if (tc.kind == 1) {
      std::fill_n(scores.begin(), complete, 1.25f);
    } else if (tc.kind == 2 || tc.kind == 3) {
      const uint32_t cnt = tc.kind == 2 ? 1920u : 1921u;
      std::fill_n(scores.begin(), complete, 0.1f);
      // base 1.0f = 0x3F800000; varying bottom 19 bits keeps top 12 bits identical!
      std::vector<uint32_t> idxs(complete);
      for (uint32_t i = 0; i < complete; ++i) idxs[i] = i;
      std::shuffle(idxs.begin(), idxs.end(), rng);
      for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t bits = 0x3F800000u | (i * 17u + 3u);
        float v;
        std::memcpy(&v, &bits, 4);
        scores[idxs[i]] = v;
      }
    } else if (tc.kind == 4) {
      std::fill_n(scores.begin(), complete, 0.0f);
      std::vector<uint32_t> idxs(complete);
      for (uint32_t i = 0; i < complete; ++i) idxs[i] = i;
      std::shuffle(idxs.begin(), idxs.end(), rng);
      for (uint32_t i = 0; i < 2500; ++i) {
        uint32_t bits = 0x40000000u | (rng() & 0x7FFFFu);
        float v;
        std::memcpy(&v, &bits, 4);
        scores[idxs[i]] = v;
      }
    } else if (tc.kind == 5 || tc.kind == 6) {
      const uint32_t eqCnt = tc.kind == 5 ? 1500u : 2000u;
      std::fill_n(scores.begin(), complete, 0.01f);
      std::vector<uint32_t> idxs(complete);
      for (uint32_t i = 0; i < complete; ++i) idxs[i] = i;
      std::shuffle(idxs.begin(), idxs.end(), rng);
      for (uint32_t i = 0; i < 500; ++i) scores[idxs[i]] = 10.0f + float(i) * 0.01f;
      for (uint32_t i = 0; i < eqCnt; ++i) scores[idxs[500 + i]] = 5.0f;
    } else if (tc.kind == 7) {
      for (uint32_t i = 0; i < complete; ++i) {
        uint32_t m = i % 10;
        if (m == 0) scores[i] = -10.0f - float(i);
        else if (m == 1) scores[i] = -0.0f;
        else if (m == 2) scores[i] = 0.0f;
        else if (m == 3) scores[i] = NAN;
        else if (m == 4) scores[i] = INFINITY;
        else if (m == 5) scores[i] = -INFINITY;
        else if (m == 6) scores[i] = 1e-40f; // subnormal
        else if (m == 7) scores[i] = 1e-42f;
        else scores[i] = float(rng() & 0xFF) * 0.001f;
      }
    } else if (tc.kind == 8) {
      std::fill_n(scores.begin(), complete, 0.5f);
      for (uint32_t i = 0; i < 512; ++i) scores[i * 7u] = 100.0f + float(i % 4) * 1e-5f;
    } else if (tc.kind == 9) {
      for (uint32_t i = 0; i < complete; ++i) scores[i] = float(i);
    } else if (tc.kind == 10) {
      std::uniform_real_distribution<float> dist(-2.0f, 5.0f);
      for (uint32_t i = 0; i < complete; ++i) scores[i] = dist(rng);
    } else if (tc.kind == 11) {
      for (uint32_t i = 0; i < complete; ++i) scores[i] = -1.0f - float(i) * 0.01f;
    } else if (tc.kind == 12) {
      for (uint32_t i = 0; i < complete; ++i) {
        uint32_t m = i % 13;
        if (m == 0) scores[i] = INFINITY;
        else if (m == 1) scores[i] = NAN;
        else if (m == 2) scores[i] = -0.0f;
        else if (m == 3) scores[i] = 0.0f;
        else if (m == 4) scores[i] = 1e-45f;
        else scores[i] = 0.0f;
      }
    }

    // Reference: exact top-512 by qsaScoreKey desc, block idx asc.
    std::vector<uint32_t> expected(maskWords, 0u);
    if (complete > 512u) {
      std::vector<uint32_t> ord(complete);
      for (uint32_t i = 0; i < complete; ++i) ord[i] = i;
      std::partial_sort(ord.begin(), ord.begin() + 512, ord.end(), [&](uint32_t a, uint32_t b) {
        uint32_t ka = qsaScoreKey(scores[a]), kb = qsaScoreKey(scores[b]);
        return ka != kb ? ka > kb : a < b;
      });
      for (uint32_t i = 0; i < 512; ++i) expected[ord[i] >> 5] |= 1u << (ord[i] & 31u);
    }

    // Fill output with poison 0xDEADBEEF to detect untouched words/bits!
    std::vector<uint32_t> initMask(maskWords, tc.kind == 9 ? 0xA5A5A5A5u : 0xDEADBEEFu);
    id<MTLBuffer> bScores = mkBuf(dev, scores.size() * 4, scores.data());
    id<MTLBuffer> bMask = mkBuf(dev, maskWords * 4, initMask.data());
    PrefillQsaArgs args{pos0, 1u, 0u, 0u, complete, stride, 1u, maskWords};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bScores offset:0 atIndex:0];
    [enc setBuffer:bMask offset:0 atIndex:1];
    [enc setBytes:&args length:sizeof args atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint32_t *got = reinterpret_cast<const uint32_t *>(bMask.contents);
    if (tc.kind == 9) {
      bool ok = true;
      for (uint32_t w = 0; w < maskWords; ++w) ok &= (got[w] == 0xA5A5A5A5u);
      if (!ok) { std::printf("[FAIL] qsa_select %s: modified on complete<=512\n", tc.name); ++fails; }
      else std::printf("[PASS] qsa_select %s\n", tc.name);
      continue;
    }
    int pop = 0;
    int mismatch = 0;
    int firstW = -1;
    for (uint32_t w = 0; w < maskWords; ++w) {
      pop += __builtin_popcount(got[w]);
      if (got[w] != expected[w]) {
        if (firstW < 0) firstW = int(w);
        ++mismatch;
      }
    }
    if (mismatch || pop != 512) {
      std::printf("[FAIL] qsa_select %s: pop=%d (exp 512) mismatches=%d firstW=%d got=0x%08x exp=0x%08x\n",
                  tc.name, pop, mismatch, firstW, firstW >= 0 ? got[firstW] : 0u, firstW >= 0 ? expected[firstW] : 0u);
      ++fails;
    } else {
      std::printf("[PASS] qsa_select %s (pop=512)\n", tc.name);
    }
  }
  return fails;
}

static int testSparseList(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
  auto pso = loadPipe(dev, lib, "prefill_attn_sparse_list");
  int fails = 0;

  struct Case {
    const char *name;
    uint32_t pos0;
    uint32_t rows;
    uint32_t sparse0;
    uint32_t maxBlocks;
    bool disjoint;
    bool row3SelectsOpen;
  };
  const Case cases[] = {
    {"pos2049_s0_r1", 2049, 1, 0, 1024, false, false},
    {"pos2050_s0_r2", 2050, 2, 0, 1024, false, false},
    {"pos2051_s0_r3", 2051, 3, 0, 1024, false, false},
    {"pos2051_s0_r3_r3sel", 2051, 3, 0, 1024, false, true},
    {"pos2051_s0_r7", 2051, 7, 0, 1024, false, false},
    {"pos2046_s2_r8", 2046, 8, 2, 1024, false, false},
    {"worst_disjoint_2049", 8192, 4, 0, 2100, true, true},
    {"gt32k_9000_blocks", 35996, 4, 0, 9001, false, false},
    {"gt32k_9000_r3sel", 35996, 4, 0, 9001, false, true},
  };

  for (const auto &tc : cases) {
    const uint32_t endPos = tc.pos0 + tc.rows;
    const uint32_t sparsePos0 = tc.pos0 + tc.sparse0;
    const uint32_t firstGrp = sparsePos0 >> 2;
    const uint32_t lastGrp = (endPos - 1u) >> 2;
    const uint32_t nGrps = lastGrp - firstGrp + 1u;
    const uint32_t maxComplete = endPos / 4u;
    const uint32_t maskWords = (tc.maxBlocks + 31u) / 32u;

    std::vector<uint32_t> masks(size_t(tc.rows) * maskWords, 0u);
    std::mt19937 rng(42 + tc.pos0);
    for (uint32_t r = tc.sparse0; r < tc.rows; ++r) {
      uint32_t pos = tc.pos0 + r;
      uint32_t comp = (pos + 1u) / 4u;
      if (tc.disjoint) {
        uint32_t base = r * 512u;
        for (uint32_t k = 0; k < 512u && base + k < comp; ++k) {
          uint32_t blk = base + k;
          masks[size_t(r) * maskWords + (blk >> 5)] |= 1u << (blk & 31u);
        }
      } else {
        uint32_t added = 0;
        for (uint32_t tries = 0; added < 512u && tries < 20000; ++tries) {
          uint32_t blk = rng() % comp;
          uint32_t &w = masks[size_t(r) * maskWords + (blk >> 5)];
          if (!((w >> (blk & 31u)) & 1u)) { w |= 1u << (blk & 31u); ++added; }
        }
      }
      if ((pos & 3u) == 3u) {
        uint32_t g = pos >> 2;
        uint32_t &w = masks[size_t(r) * maskWords + (g >> 5)];
        if (tc.row3SelectsOpen) w |= 1u << (g & 31u);
        else w &= ~(1u << (g & 31u));
      }
    }

    // Build expected lists
    std::vector<std::vector<uint32_t>> expLists(nGrps);
    for (uint32_t gi = 0; gi < nGrps; ++gi) {
      uint32_t g = firstGrp + gi;
      uint32_t totalBlks = std::max(maxComplete, g + 1u);
      for (uint32_t blk = 0; blk < totalBlks; ++blk) {
        uint32_t m = 0;
        for (uint32_t lr = 0; lr < 4u; ++lr) {
          uint32_t pos = g * 4u + lr;
          if (pos < sparsePos0 || pos >= endPos) continue;
          uint32_t r = pos - tc.pos0;
          uint32_t comp = (pos + 1u) / 4u;
          bool in = false;
          if (blk < comp) in = ((masks[size_t(r) * maskWords + (blk >> 5)] >> (blk & 31u)) & 1u) != 0;
          if (lr < 3u && blk == g) in = true;
          if (in) m |= (1u << lr);
        }
        if (m) expLists[gi].push_back((blk << 4) | m);
      }
    }

    id<MTLBuffer> bMasks = mkBuf(dev, masks.size() * 4, masks.data());
    id<MTLBuffer> bLists = mkBuf(dev, size_t(nGrps) * kPrefillSparseListStride * 4);
    id<MTLBuffer> bCounts = mkBuf(dev, size_t(nGrps) * 4);
    PrefillAttnArgs args{tc.pos0, tc.rows, tc.sparse0, tc.sparse0, firstGrp, nGrps, maxComplete, maskWords};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bMasks offset:0 atIndex:0];
    [enc setBuffer:bLists offset:0 atIndex:1];
    [enc setBuffer:bCounts offset:0 atIndex:2];
    [enc setBytes:&args length:sizeof args atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nGrps, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint32_t *gotCounts = reinterpret_cast<const uint32_t *>(bCounts.contents);
    const uint32_t *gotLists = reinterpret_cast<const uint32_t *>(bLists.contents);
    bool ok = true;
    for (uint32_t gi = 0; gi < nGrps; ++gi) {
      if (gotCounts[gi] != expLists[gi].size()) {
        std::printf("[FAIL] sparse_list %s gi=%u: count=%u exp=%zu\n", tc.name, gi, gotCounts[gi], expLists[gi].size());
        ok = false; break;
      }
      for (size_t i = 0; i < expLists[gi].size(); ++i) {
        if (gotLists[size_t(gi) * kPrefillSparseListStride + i] != expLists[gi][i]) {
          std::printf("[FAIL] sparse_list %s gi=%u i=%zu: got=0x%x exp=0x%x\n",
                      tc.name, gi, i, gotLists[size_t(gi) * kPrefillSparseListStride + i], expLists[gi][i]);
          ok = false; break;
        }
      }
      if (!ok) break;
    }
    if (ok) std::printf("[PASS] sparse_list %s (nGrps=%u, cnt0=%u)\n", tc.name, nGrps, gotCounts[0]);
    else ++fails;
  }
  return fails;
}

static int testSparseAttn(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
  auto pso = loadPipe(dev, lib, "prefill_attn_sparse");
  int fails = 0;

  struct Case {
    const char *name;
    uint32_t pos0;
    uint32_t rows;
    uint32_t sparse0;
    uint32_t nEntries;
    int kind;
  };
  const Case cases[] = {
    {"normal_end_64", 2048, 4, 0, 64, 0},
    {"end_0_empty", 2048, 4, 0, 0, 0},
    {"end_16_half_stage", 2048, 4, 0, 16, 0},
    {"end_17_cross_stage", 2048, 4, 0, 17, 0},
    {"end_33_multi_step", 2048, 4, 0, 33, 0},
    {"raise_score_jump_step1", 2048, 4, 0, 64, 1},
    {"raise_vscale_jump_step1", 2048, 4, 0, 64, 2},
    {"raise_vscale_zero_then_huge", 2048, 4, 0, 64, 3},
    {"row0_hidden_in_step0_visible_step2", 2048, 4, 0, 96, 4},
    {"pos2051_partial_rows3_s0", 2051, 3, 0, 35, 0},
    {"pos2050_partial_rows7_s2", 2050, 7, 2, 35, 0},
    {"tiny_vscale_sub_2m40", 2048, 4, 0, 32, 5},
    {"poison_past_endPos", 2050, 1, 0, 10, 6},
    {"raise_single_tok_spike_in_block", 2048, 4, 0, 64, 7},
    {"raise_step0_extreme_256", 2048, 4, 0, 64, 8},
    {"nan_padded_q_rows_pos2051_r1", 2051, 1, 0, 32, 9},
    {"nan_padded_q_rows_pos2050_r3", 2050, 3, 2, 32, 9},
  };

  constexpr uint32_t D = 256, QH = 16, KVH = 2, GQA = 8;
  std::mt19937 rng(777);

  for (const auto &tc : cases) {
    const uint32_t endPos = tc.pos0 + tc.rows;
    const uint32_t sparsePos0 = tc.pos0 + tc.sparse0;
    const uint32_t firstGrp = sparsePos0 >> 2;
    const uint32_t lastGrp = (endPos - 1u) >> 2;
    const uint32_t nGrps = lastGrp - firstGrp + 1u;
    const uint32_t T = ((endPos + 15u) / 4u) * 4u; // aligned KV size for test buffer

    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> idist(-127, 127);

    std::vector<int8_t> kc(size_t(T) * KVH * D), vc(size_t(T) * KVH * D);
    std::vector<float> ks(size_t(T) * KVH), vs(size_t(T) * KVH);
    for (size_t i = 0; i < kc.size(); ++i) kc[i] = int8_t(idist(rng));
    for (size_t i = 0; i < vc.size(); ++i) vc[i] = int8_t(idist(rng));
    for (size_t i = 0; i < ks.size(); ++i) ks[i] = 0.01f + 0.03f * std::fabs(ud(rng));
    for (size_t i = 0; i < vs.size(); ++i) vs[i] = 0.01f + 0.03f * std::fabs(ud(rng));

    std::vector<uint16_t> qPad(size_t(KVH) * (tc.rows + 6) * 8 * D, tc.kind == 9 ? 0x7FC0u : 0u); // NaN poison in padding!
    if (tc.kind == 9) {
      // Mix qNaN, sNaN, +INF, -INF in padding rows to simulate dirty stageArena_!
      for (size_t i = 0; i < qPad.size(); ++i)
        qPad[i] = (i % 4 == 0) ? 0x7FC0u : ((i % 4 == 1) ? 0x7F81u : ((i % 4 == 2) ? 0x7F80u : 0xFF80u));
    }
    std::vector<uint16_t> qRaw(size_t(tc.rows) * QH * 2 * D, 0);
    for (uint32_t r = 0; r < tc.rows; ++r) {
      for (uint32_t h = 0; h < QH; ++h) {
        uint32_t kh = h / GQA, qg = h & 7u;
        for (uint32_t d = 0; d < D; ++d) {
          float qv = ud(rng) * 0.5f;
          qPad[(size_t(kh) * (tc.rows + 6) + (r + 3)) * 8 * D + qg * D + d] = f2bf16(qv);
          qRaw[(size_t(r) * QH + h) * 2 * D + D + d] = f2bf16(ud(rng)); // gate
        }
      }
    }

    // Build union list for each group
    std::vector<uint32_t> lists(size_t(nGrps) * kPrefillSparseListStride, 0u);
    std::vector<uint32_t> counts(nGrps, tc.nEntries);
    for (uint32_t gi = 0; gi < nGrps; ++gi) {
      uint32_t g = firstGrp + gi;
      uint32_t *L = &lists[size_t(gi) * kPrefillSparseListStride];
      for (uint32_t i = 0; i < tc.nEntries; ++i) {
        uint32_t blk = (i * 5u + 1u) % (std::max(1u, g));
        if (i == tc.nEntries - 1u && tc.nEntries > 0u) blk = g;
        // ensure strictly ascending for simplicity
        blk = (i + 1u < tc.nEntries) ? (i * 4u) : g;
        uint32_t m = 0xFu;
        if (tc.kind == 4 && i < 64u) m = 0xEu; // row 0 NOT visible in steps 0 & 1!
        L[i] = (blk << 4) | m;
      }
    }

    if (tc.kind == 1) {
      // Force huge score jump in step 1 (entry 32 -> blk = 128)
      uint32_t blk = 128u;
      for (uint32_t t = blk * 4u; t < blk * 4u + 4u; ++t) {
        for (uint32_t kh = 0; kh < KVH; ++kh) ks[size_t(t) * KVH + kh] = 10.0f; // huge key scale -> score jumps >> 15!
      }
    } else if (tc.kind == 2) {
      // Force huge value scale jump in step 1 (entries 0..31 tiny vs 32..63 huge)
      for (uint32_t i = 0; i < 32; ++i) {
        uint32_t blk = i * 4u;
        for (uint32_t t = blk * 4u; t < blk * 4u + 4u; ++t)
          for (uint32_t kh = 0; kh < KVH; ++kh) vs[size_t(t) * KVH + kh] = 1e-6f;
      }
      for (uint32_t i = 32; i < 63; ++i) {
        uint32_t blk = i * 4u;
        for (uint32_t t = blk * 4u; t < blk * 4u + 4u; ++t)
          for (uint32_t kh = 0; kh < KVH; ++kh) vs[size_t(t) * KVH + kh] = 500.0f;
      }
    } else if (tc.kind == 3) {
      for (uint32_t i = 0; i < 32; ++i) {
        uint32_t blk = i * 4u;
        for (uint32_t t = blk * 4u; t < blk * 4u + 4u; ++t)
          for (uint32_t kh = 0; kh < KVH; ++kh) vs[size_t(t) * KVH + kh] = 0.0f;
      }
      for (uint32_t i = 32; i < 63; ++i) {
        uint32_t blk = i * 4u;
        for (uint32_t t = blk * 4u; t < blk * 4u + 4u; ++t)
          for (uint32_t kh = 0; kh < KVH; ++kh) vs[size_t(t) * KVH + kh] = 1e6f;
      }
    } else if (tc.kind == 5) {
      for (size_t i = 0; i < vs.size(); ++i) vs[i] = 1e-18f;
    } else if (tc.kind == 6) {
      // Poison tokens >= endPos with NaN/Inf scales and 127 codes!
      for (uint32_t t = endPos; t < T; ++t) {
        for (uint32_t kh = 0; kh < KVH; ++kh) {
          ks[size_t(t) * KVH + kh] = NAN;
          vs[size_t(t) * KVH + kh] = INFINITY;
          for (uint32_t d = 0; d < D; ++d) {
            kc[(size_t(t) * KVH + kh) * D + d] = 127;
            vc[(size_t(t) * KVH + kh) * D + d] = -127;
          }
        }
      }
    } else if (tc.kind == 7) {
      // Non-uniform valScale inside a single block in step 1 + score spike!
      uint32_t blk = 40u * 4u;
      for (uint32_t kh = 0; kh < KVH; ++kh) {
        ks[size_t(blk * 4u + 2u) * KVH + kh] = 30.0f;
        vs[size_t(blk * 4u + 2u) * KVH + kh] = 100.0f;
        ks[size_t(blk * 4u + 0u) * KVH + kh] = 0.001f;
        vs[size_t(blk * 4u + 0u) * KVH + kh] = 0.001f;
      }
    } else if (tc.kind == 8) {
      for (size_t i = 0; i < ks.size(); ++i) ks[i] = 20.0f;
      for (size_t i = 0; i < vs.size(); ++i) vs[i] = 1e-4f;
    }

    // CPU exact fp64 reference
    std::vector<float> expected(size_t(tc.rows) * QH * D, 0.0f);
    for (uint32_t gi = 0; gi < nGrps; ++gi) {
      uint32_t g = firstGrp + gi;
      const uint32_t *L = &lists[size_t(gi) * kPrefillSparseListStride];
      for (uint32_t lr = 0; lr < 4u; ++lr) {
        uint32_t pos = g * 4u + lr;
        if (pos < sparsePos0 || pos >= endPos) continue;
        uint32_t r = pos - tc.pos0;
        for (uint32_t h = 0; h < QH; ++h) {
          uint32_t kh = h / GQA, qg = h & 7u;
          const uint16_t *qRow = &qPad[(size_t(kh) * (tc.rows + 6) + (r + 3)) * 8 * D + qg * D];
          std::vector<uint32_t> visToks;
          std::vector<double> scs;
          double maxS = -INFINITY;
          for (uint32_t i = 0; i < tc.nEntries; ++i) {
            uint32_t raw = L[i];
            if (!(((raw & 0xFu) >> lr) & 1u)) continue;
            uint32_t tok0 = (raw >> 4) * 4u;
            for (uint32_t off = 0; off < 4u; ++off) {
              uint32_t t = tok0 + off;
              if (t > pos) continue;
              double dot = 0.0;
              for (uint32_t d = 0; d < D; ++d)
                dot += double(bf162f(qRow[d])) * double(kc[(size_t(t) * KVH + kh) * D + d]);
              double s = dot * double(ks[size_t(t) * KVH + kh]) * 0.0625;
              visToks.push_back(t);
              scs.push_back(s);
              maxS = std::max(maxS, s);
            }
          }
          std::vector<double> out(D, 0.0);
          if (!visToks.empty()) {
            double denom = 0.0;
            for (size_t j = 0; j < visToks.size(); ++j) {
              double w = std::exp(scs[j] - maxS);
              denom += w;
              double wv = w * double(vs[size_t(visToks[j]) * KVH + kh]);
              for (uint32_t d = 0; d < D; ++d)
                out[d] += wv * double(vc[(size_t(visToks[j]) * KVH + kh) * D + d]);
            }
            for (uint32_t d = 0; d < D; ++d) out[d] /= denom;
          }
          for (uint32_t d = 0; d < D; ++d) {
            float gate = bf162f(qRaw[(size_t(r) * QH + h) * 2 * D + D + d]);
            float sig = 1.0f / (1.0f + std::exp(-gate));
            expected[(size_t(r) * QH + h) * D + d] = rbf(rbf(float(out[d])) * sig);
          }
        }
      }
    }

    auto packKv = [&](const std::vector<int8_t> &src) {
      std::vector<int8_t> dst(src.size(), 0);
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t kh = 0; kh < KVH; ++kh)
          for (uint32_t dim = 0; dim < D; ++dim) {
            const uint32_t blk = t >> 2, tin = t & 3u;
            const uint32_t run = dim >> 5, k = (dim >> 3) & 3u, y = dim & 7u;
            dst[(size_t(blk) * KVH + kh) * 1024u + ((run * 8u + y) * 4u + k) * 4u + tin] = src[(t * KVH + kh) * D + dim];
          }
      return dst;
    };
    const auto kcBlk = packKv(kc);
    const auto vcBlk = packKv(vc);
    id<MTLBuffer> bQPad = mkBuf(dev, qPad.size() * 2, qPad.data());
    id<MTLBuffer> bQRaw = mkBuf(dev, qRaw.size() * 2, qRaw.data());
    id<MTLBuffer> bKC = mkBuf(dev, kcBlk.size(), kcBlk.data());
    id<MTLBuffer> bKS = mkBuf(dev, ks.size() * 4, ks.data());
    id<MTLBuffer> bVC = mkBuf(dev, vcBlk.size(), vcBlk.data());
    id<MTLBuffer> bVS = mkBuf(dev, vs.size() * 4, vs.data());
    id<MTLBuffer> bLists = mkBuf(dev, lists.size() * 4, lists.data());
    id<MTLBuffer> bCounts = mkBuf(dev, counts.size() * 4, counts.data());
    std::vector<uint16_t> initOut(size_t(tc.rows) * QH * D, 0x7FC0u); // NaN poison
    id<MTLBuffer> bOut = mkBuf(dev, initOut.size() * 2, initOut.data());
    PrefillAttnArgs args{tc.pos0, tc.rows, tc.sparse0, tc.sparse0, firstGrp, nGrps, endPos / 4u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bQPad offset:0 atIndex:0];
    [enc setBuffer:bQRaw offset:0 atIndex:1];
    [enc setBuffer:bKC offset:0 atIndex:2];
    [enc setBuffer:bKS offset:0 atIndex:3];
    [enc setBuffer:bVC offset:0 atIndex:4];
    [enc setBuffer:bVS offset:0 atIndex:5];
    [enc setBuffer:bLists offset:0 atIndex:6];
    [enc setBuffer:bCounts offset:0 atIndex:7];
    [enc setBuffer:bOut offset:0 atIndex:8];
    [enc setBytes:&args length:sizeof args atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(nGrps, KVH, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint16_t *gotBf = reinterpret_cast<const uint16_t *>(bOut.contents);
    double num = 0, den = 0;
    bool hasNan = false;
    bool untouchedDense = true;
    for (uint32_t r = 0; r < tc.rows; ++r) {
      for (size_t j = 0; j < QH * D; ++j) {
        uint16_t g16 = gotBf[size_t(r) * QH * D + j];
        if (r < tc.sparse0) {
          if (g16 != 0x7FC0u) untouchedDense = false;
          continue;
        }
        float gf = bf162f(g16);
        float ef = expected[size_t(r) * QH * D + j];
        if (!std::isfinite(gf)) hasNan = true;
        double d = double(gf) - double(ef);
        num += d * d;
        den += double(ef) * double(ef);
      }
    }
    double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    if (hasNan || !untouchedDense || rel > 0.02) {
      std::printf("[FAIL] sparse_attn %s: relL2=%.6f hasNan=%d untouchedDense=%d\n",
                  tc.name, rel, hasNan, untouchedDense);
      ++fails;
    } else {
      std::printf("[PASS] sparse_attn %s (relL2=%.6f)\n", tc.name, rel);
    }
  }
  return fails;
}

static int testGdnEdge(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
  auto pSolve = loadPipe(dev, lib, "prefill_gdn_solve_blocks");
  auto pScan = loadPipe(dev, lib, "prefill_gdn_scan_blocks");
  int fails = 0;

  struct Case {
    const char *name;
    uint32_t rows;
    int kind;
  };
  const Case cases[] = {
    {"rows_1_normal", 1, 0},
    {"rows_2_normal", 2, 0},
    {"rows_15_normal", 15, 0},
    {"rows_16_normal", 16, 0},
    {"rows_17_normal", 17, 0},
    {"rows_33_normal", 33, 0},
    {"rows_48_decay_zero_and_one", 48, 1},
    {"rows_48_beta_zero_and_one", 48, 2},
    {"rows_48_huge_S_decay_drop", 48, 3},
    {"rows_48_tiny_S_huge_val", 48, 4},
  };

  constexpr uint32_t D = 128, HK = 16, HV = 32, B = 16;
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

  for (const auto &tc : cases) {
    const uint32_t rows = tc.rows;
    const uint32_t nBlocks = (rows + B - 1u) / B;
    std::vector<uint16_t> kq(size_t(nBlocks) * HK * 2 * B * D, 0);
    std::vector<uint16_t> val(size_t(rows) * HV * D, 0);
    std::vector<float> decay(size_t(rows) * HV, 0.9f);
    std::vector<uint16_t> beta(size_t(rows) * HV, f2bf16(0.5f));
    std::vector<float> Sinit(size_t(HV) * D * D, 0.0f);

    for (size_t i = 0; i < Sinit.size(); ++i) Sinit[i] = ud(rng) * 0.1f;
    if (tc.kind == 3) for (float &s : Sinit) s *= 1e10f;
    if (tc.kind == 4) for (float &s : Sinit) s *= 1e-30f;

    for (uint32_t b = 0; b < nBlocks; ++b) {
      uint32_t r0 = b * B;
      for (uint32_t h = 0; h < HK; ++h) {
        for (uint32_t tr = 0; tr < B && r0 + tr < rows; ++tr) {
          std::vector<float> kv(D), qv(D);
          double kn = 0, qn = 0;
          for (uint32_t d = 0; d < D; ++d) {
            kv[d] = ud(rng); qv[d] = ud(rng);
            kn += kv[d] * kv[d]; qn += qv[d] * qv[d];
          }
          float ks = float(1.0 / std::sqrt(kn)) * 0.9f;
          float qs = float(1.0 / std::sqrt(qn)) * 0.9f;
          for (uint32_t d = 0; d < D; ++d) {
            kq[((size_t(b) * HK + h) * 2 * B + tr) * D + d] = f2bf16(kv[d] * ks);
            kq[((size_t(b) * HK + h) * 2 * B + B + tr) * D + d] = f2bf16(qv[d] * qs);
          }
        }
      }
    }
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t hv = 0; hv < HV; ++hv) {
        float d = 0.7f + 0.29f * std::fabs(ud(rng));
        float bv = 0.1f + 0.8f * std::fabs(ud(rng));
        if (tc.kind == 1) d = (r % 3 == 0) ? 0.0f : ((r % 3 == 1) ? 1.0f : 1e-5f);
        if (tc.kind == 2) bv = (r % 2 == 0) ? 0.0f : 1.0f;
        if (tc.kind == 3 && r == 16) d = 1e-12f;
        decay[size_t(r) * HV + hv] = d;
        beta[size_t(r) * HV + hv] = f2bf16(bv);
        for (uint32_t dIdx = 0; dIdx < D; ++dIdx) {
          float vv = ud(rng) * (tc.kind == 4 ? 1e10f : 1.0f);
          val[(size_t(r) * HV + hv) * D + dIdx] = f2bf16(vv);
        }
      }
    }

    // CPU fp64 reference (just head hv=0 and hv=16 to be fast, check full output for those heads)
    std::vector<float> Sref = Sinit;
    std::vector<float> outRef(size_t(rows) * HV * D, 0.0f);
    for (uint32_t hv : {0u, 16u, 31u}) {
      uint32_t h = hv & 15u;
      std::vector<double> Sh(D * D);
      for (size_t i = 0; i < D * D; ++i) Sh[i] = Sref[size_t(hv) * D * D + i];
      for (uint32_t r = 0; r < rows; ++r) {
        uint32_t b = r / B, tr = r % B;
        double d = decay[size_t(r) * HV + hv];
        double bv = bf162f(beta[size_t(r) * HV + hv]);
        double k[D], qv[D];
        for (uint32_t i = 0; i < D; ++i) {
          k[i] = bf162f(kq[((size_t(b) * HK + h) * 2 * B + tr) * D + i]);
          qv[i] = bf162f(kq[((size_t(b) * HK + h) * 2 * B + B + tr) * D + i]);
        }
        for (uint32_t row = 0; row < D; ++row) {
          double sk = 0.0;
          for (uint32_t col = 0; col < D; ++col) {
            Sh[row * D + col] *= d;
            sk += Sh[row * D + col] * k[col];
          }
          double v = bf162f(val[(size_t(r) * HV + hv) * D + row]);
          double delta = bv * (v - sk);
          double o = 0.0;
          for (uint32_t col = 0; col < D; ++col) {
            Sh[row * D + col] += delta * k[col];
            o += Sh[row * D + col] * qv[col];
          }
          outRef[(size_t(r) * HV + hv) * D + row] = float(o);
        }
      }
      for (size_t i = 0; i < D * D; ++i) Sref[size_t(hv) * D * D + i] = float(Sh[i]);
    }

    id<MTLBuffer> bKq = mkBuf(dev, kq.size() * 2, kq.data());
    id<MTLBuffer> bVal = mkBuf(dev, val.size() * 2, val.data());
    id<MTLBuffer> bDec = mkBuf(dev, decay.size() * 4, decay.data());
    id<MTLBuffer> bBeta = mkBuf(dev, beta.size() * 2, beta.data());
    id<MTLBuffer> bSol = mkBuf(dev, size_t(nBlocks) * HV * kPrefillGdnSolBytes);
    id<MTLBuffer> bS = mkBuf(dev, Sinit.size() * 4, Sinit.data());
    id<MTLBuffer> bOut = mkBuf(dev, size_t(rows) * HV * D * 2);
    PrefillGdnArgs args{rows, nBlocks, 1u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pSolve];
    [enc setBuffer:bKq offset:0 atIndex:0];
    [enc setBuffer:bDec offset:0 atIndex:1];
    [enc setBuffer:bBeta offset:0 atIndex:2];
    [enc setBuffer:bSol offset:0 atIndex:3];
    [enc setBytes:&args length:sizeof args atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(HK, nBlocks, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc setComputePipelineState:pScan];
    [enc setBuffer:bS offset:0 atIndex:0];
    [enc setBuffer:bKq offset:0 atIndex:1];
    [enc setBuffer:bVal offset:0 atIndex:2];
    [enc setBuffer:bSol offset:0 atIndex:3];
    [enc setBuffer:bOut offset:0 atIndex:4];
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint16_t *gotO = reinterpret_cast<const uint16_t *>(bOut.contents);
    const float *gotS = reinterpret_cast<const float *>(bS.contents);
    double numO = 0, denO = 0, numS = 0, denS = 0;
    bool hasNan = false;
    for (uint32_t hv : {0u, 16u, 31u}) {
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < D; ++i) {
          float g = bf162f(gotO[(size_t(r) * HV + hv) * D + i]);
          float e = outRef[(size_t(r) * HV + hv) * D + i];
          if (!std::isfinite(g)) hasNan = true;
          double diff = double(g) - double(e);
          numO += diff * diff; denO += double(e) * double(e);
        }
      }
      for (size_t i = 0; i < D * D; ++i) {
        float g = gotS[size_t(hv) * D * D + i];
        float e = Sref[size_t(hv) * D * D + i];
        if (!std::isfinite(g)) hasNan = true;
        double diff = double(g) - double(e);
        numS += diff * diff; denS += double(e) * double(e);
      }
    }
    double relO = denO > 0 ? std::sqrt(numO / denO) : std::sqrt(numO);
    double relS = denS > 0 ? std::sqrt(numS / denS) : std::sqrt(numS);
    if (hasNan || relO > 0.01 || relS > 0.01) {
      std::printf("[FAIL] gdn %s: relO=%.6f relS=%.6f hasNan=%d\n", tc.name, relO, relS, hasNan);
      ++fails;
    } else {
      std::printf("[PASS] gdn %s (relO=%.6f relS=%.6f)\n", tc.name, relO, relS);
    }
  }
  return fails;
}

static int testQsaSelectCodesTieBreak(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
  auto pso = loadPipe(dev, lib, "prefill_qsa_select_codes");
  constexpr uint32_t complete = 5000u, pos0 = complete * 4u - 1u;
  constexpr uint32_t stride = ((complete + 63u) / 64u) * 64u;
  constexpr uint32_t maskWords = (complete + 31u) / 32u;
  std::vector<uint16_t> scores(stride, 0x3C00u); // fp16 1.0 everywhere -> triggers fallback (>1920 tied blocks)
  std::vector<uint32_t> initMask(maskWords, 0xDEADBEEFu);
  std::vector<uint16_t> qBf(4u * 128u, 0u);
  std::vector<uint16_t> qsaIdx(size_t(complete) * 128u, 0u);
  std::vector<float> scales(stride + 4u, 1.0f);
  std::vector<float> limits(128u * 2u, 1.0f);

  id<MTLBuffer> bScores = mkBuf(dev, scores.size() * 2, scores.data());
  id<MTLBuffer> bMask = mkBuf(dev, initMask.size() * 4, initMask.data());
  id<MTLBuffer> bQBf = mkBuf(dev, qBf.size() * 2, qBf.data());
  id<MTLBuffer> bIdx = mkBuf(dev, qsaIdx.size() * 2, qsaIdx.data());
  id<MTLBuffer> bScales = mkBuf(dev, scales.size() * 4, scales.data());
  id<MTLBuffer> bLimits = mkBuf(dev, limits.size() * 4, limits.data());
  PrefillQsaArgs args{pos0, 1u, 0u, 0u, complete, stride, 1u, maskWords};

  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setBuffer:bScores offset:0 atIndex:0];
  [enc setBuffer:bMask offset:0 atIndex:1];
  [enc setBuffer:bQBf offset:0 atIndex:2];
  [enc setBuffer:bIdx offset:0 atIndex:3];
  [enc setBuffer:bScales offset:0 atIndex:4];
  [enc setBuffer:bLimits offset:0 atIndex:5];
  [enc setBytes:&args length:sizeof args atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];

  const uint32_t *got = reinterpret_cast<const uint32_t *>(bMask.contents);
  int pop = 0, mismatch = 0, firstW = -1;
  for (uint32_t w = 0; w < maskWords; ++w) {
    pop += __builtin_popcount(got[w]);
    const uint32_t exp = (w < 16u) ? 0xFFFFFFFFu : 0u;
    if (got[w] != exp) {
      if (firstW < 0) firstW = int(w);
      ++mismatch;
    }
  }
  if (mismatch || pop != 512) {
    std::printf("[FAIL] qsa_select_codes tie_break_5000: pop=%d mismatches=%d firstW=%d got=0x%08x\n",
                pop, mismatch, firstW, firstW >= 0 ? got[firstW] : 0u);
    return 1;
  }
  std::printf("[PASS] qsa_select_codes tie_break_5000 (blocks 0..511 exact)\n");
  return 0;
}

static int testHcNormQ8CodesNan(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib) {
  constexpr uint32_t R = 2u, W = 8192u, H = 2048u, SC = W >> 5;
  int fails = 0;
  std::vector<float> norm(W, 1.0f), wNew(R * 4u, 0.0f), wPrev(R * 4u, 1.0f);
  std::vector<uint8_t> inject(32768u + 2048u, 0u);
  std::vector<uint16_t> br(R * H, f2bf16(0.25f));
  std::vector<int8_t> nCodes(R * W, 0);
  std::vector<float> nScales(R * SC, 0.0f);

  // Test 1: prefill_hc_norm_q8_codes with row 0 valid, row 1 containing a single NaN in streams.
  {
    auto pso = loadPipe(dev, lib, "prefill_hc_norm_q8_codes");
    std::vector<uint16_t> streams(R * W, f2bf16(0.5f));
    streams[W + 17] = 0x7FC0u; // qNaN in row 1
    id<MTLBuffer> bSt = mkBuf(dev, streams.size() * 2, streams.data());
    id<MTLBuffer> bNm = mkBuf(dev, norm.size() * 4, norm.data());
    id<MTLBuffer> bIn = mkBuf(dev, inject.size(), inject.data());
    id<MTLBuffer> bNc = mkBuf(dev, nCodes.size(), nCodes.data());
    id<MTLBuffer> bNs = mkBuf(dev, nScales.size() * 4, nScales.data());
    id<MTLBuffer> bWn = mkBuf(dev, wNew.size() * 4, wNew.data());
    id<MTLBuffer> bBr = mkBuf(dev, br.size() * 2, br.data());
    id<MTLBuffer> bWp = mkBuf(dev, wPrev.size() * 4, wPrev.data());
    PrefillHcArgs ha{R, 0u, 0u, 0u};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bSt offset:0 atIndex:0];
    [enc setBuffer:bNm offset:0 atIndex:1];
    [enc setBuffer:bIn offset:0 atIndex:2];
    [enc setBuffer:bNc offset:0 atIndex:3];
    [enc setBuffer:bNs offset:0 atIndex:4];
    [enc setBuffer:bWn offset:0 atIndex:5];
    [enc setBuffer:bBr offset:0 atIndex:6];
    [enc setBuffer:bWp offset:0 atIndex:7];
    [enc setBytes:&ha length:sizeof ha atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const float *ns = reinterpret_cast<const float *>(bNs.contents);
    bool r0ok = true, r1s0nan = true, r1other = true;
    for (uint32_t i = 0; i < SC; ++i) r0ok &= std::isfinite(ns[i]) && ns[i] > 0.f;
    for (uint32_t i = 0; i < SC / 4u; ++i) r1s0nan &= std::isnan(ns[SC + i]);
    for (uint32_t i = SC / 4u; i < SC; ++i) r1other &= std::isfinite(ns[SC + i]) && ns[SC + i] > 0.f;
    if (!r0ok || !r1s0nan || !r1other) {
      std::printf("[FAIL] hc_norm_q8_codes nan_prop: r0ok=%d r1s0nan=%d r1other=%d\n", r0ok, r1s0nan, r1other);
      ++fails;
    } else {
      std::printf("[PASS] hc_norm_q8_codes nan_prop (stream 0 NaN, streams 1-3 finite)\n");
    }
  }

  // Test 2: prefill_moe_combine_hc_norm_q8_codes with row 0 valid, row 1 having NaN scale in Q8_0 expOut.
  {
    auto pso = loadPipe(dev, lib, "prefill_moe_combine_hc_norm_q8_codes");
    std::vector<uint16_t> streams(R * W, f2bf16(0.5f));
    const size_t eCodesBytes = size_t(2048u) * 8u * H;
    const size_t eScalesBytes = size_t(2048u) * 8u * (H >> 5) * 4u;
    std::vector<uint8_t> expOut(eCodesBytes + eScalesBytes, 0u);
    float *eSc = reinterpret_cast<float *>(expOut.data() + eCodesBytes);
    for (uint32_t i = 0; i < R * 8u * (H >> 5); ++i) eSc[i] = 0.01f;
    eSc[1u * 8u * (H >> 5) + 0u] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> routeW(R * 8u, 0.125f), shGate(R, 0.5f);
    id<MTLBuffer> bSt = mkBuf(dev, streams.size() * 2, streams.data());
    id<MTLBuffer> bNm = mkBuf(dev, norm.size() * 4, norm.data());
    id<MTLBuffer> bIn = mkBuf(dev, inject.size(), inject.data());
    id<MTLBuffer> bNc = mkBuf(dev, nCodes.size(), nCodes.data());
    id<MTLBuffer> bNs = mkBuf(dev, nScales.size() * 4, nScales.data());
    id<MTLBuffer> bWn = mkBuf(dev, wNew.size() * 4, wNew.data());
    id<MTLBuffer> bWp = mkBuf(dev, wPrev.size() * 4, wPrev.data());
    id<MTLBuffer> bEo = mkBuf(dev, expOut.size(), expOut.data());
    id<MTLBuffer> bRw = mkBuf(dev, routeW.size() * 4, routeW.data());
    id<MTLBuffer> bSh = mkBuf(dev, br.size() * 2, br.data());
    id<MTLBuffer> bSg = mkBuf(dev, shGate.size() * 4, shGate.data());
    uint32_t rowsArg = R;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bSt offset:0 atIndex:0];
    [enc setBuffer:bNm offset:0 atIndex:1];
    [enc setBuffer:bIn offset:0 atIndex:2];
    [enc setBuffer:bNc offset:0 atIndex:3];
    [enc setBuffer:bNs offset:0 atIndex:4];
    [enc setBuffer:bWn offset:0 atIndex:5];
    [enc setBuffer:bWp offset:0 atIndex:6];
    [enc setBuffer:bEo offset:0 atIndex:7];
    [enc setBuffer:bRw offset:0 atIndex:8];
    [enc setBuffer:bSh offset:0 atIndex:9];
    [enc setBuffer:bSg offset:0 atIndex:10];
    [enc setBytes:&rowsArg length:sizeof rowsArg atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const float *ns = reinterpret_cast<const float *>(bNs.contents);
    bool r0ok = true, r1nan = true;
    for (uint32_t i = 0; i < SC; ++i) r0ok &= std::isfinite(ns[i]) && ns[i] > 0.f;
    for (uint32_t i = 0; i < SC; ++i) r1nan &= std::isnan(ns[SC + i]);
    if (!r0ok || !r1nan) {
      std::printf("[FAIL] moe_combine_hc_norm_q8_codes nan_prop: r0ok=%d r1nan=%d\n", r0ok, r1nan);
      ++fails;
    } else {
      std::printf("[PASS] moe_combine_hc_norm_q8_codes nan_prop\n");
    }
  }
  return fails;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    const char *path = argc > 1 ? argv[1] : "build/gorilla-alloy.metallib";
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib) {
      std::fprintf(stderr, "Failed to load metallib: %s\n", err.localizedDescription.UTF8String);
      return 2;
    }
    int fails = 0;
    fails += testQsaSelect(dev, q, lib);
    fails += testQsaSelectCodesTieBreak(dev, q, lib);
    fails += testHcNormQ8CodesNan(dev, q, lib);
    fails += testSparseList(dev, q, lib);
    fails += testSparseAttn(dev, q, lib);
    fails += testGdnEdge(dev, q, lib);
    std::printf("\nTOTAL FAILS: %d\n", fails);
    return fails ? 1 : 0;
  }
}
