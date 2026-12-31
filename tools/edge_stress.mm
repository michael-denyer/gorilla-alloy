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
    fails += testQsaSelectCodesTieBreak(dev, q, lib);
    fails += testHcNormQ8CodesNan(dev, q, lib);
    fails += testSparseList(dev, q, lib);
    std::printf("\nTOTAL FAILS: %d\n", fails);
    return fails ? 1 : 0;
  }
}
