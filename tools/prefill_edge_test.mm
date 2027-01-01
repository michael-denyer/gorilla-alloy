// prefill_edge_test METALLIB: prompt and greedy-head kernels on inputs that a real prompt seldom gives them.
// Needs no model.
#include "../kernels/kv_layout.h"
#include "../kernels/prefill_args.h"
#include "../src/dense_m2d_pack.hpp"
#include "../src/dequant.hpp"
#include "../src/encoder.hpp"
#include "../src/gpu.hpp"
#include "../src/kernel_args.h"
#include "../src/layout_check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace q4e;

namespace {

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

uint16_t toBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return uint16_t((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

uint16_t toFp16(float x) {
  const _Float16 h = static_cast<_Float16>(x);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, 2);
  return bits;
}

uint32_t floatBits(float s) {
  if (!(s > 0.f)) return 0u;
  uint32_t u = 0;
  std::memcpy(&u, &s, 4);
  return u;
}

template <class T> BufView buffer(Gpu &gpu, const std::vector<T> &values) {
  const BufView b = gpu.alloc(std::max<size_t>(values.size() * sizeof(T), 16));
  if (!values.empty()) std::memcpy(b.host, values.data(), values.size() * sizeof(T));
  return b;
}

int report(const char *name, bool ok) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  return ok ? 0 : 1;
}

// The merged block lists of rows that share an attention tile, against lists built here.
int sparseLists(Gpu &gpu) {
  struct Case {
    const char *name;
    uint32_t pos0, rows, sparse0, maxBlocks;
    bool disjoint;  // no block is in the lists of two rows
    bool picksOpen; // the last row of a tile picks the block that it completes
  };
  const Case cases[] = {
      {"sparse list: 1 row from 2049", 2049, 1, 0, 1024, false, false},
      {"sparse list: 2 rows from 2050", 2050, 2, 0, 1024, false, false},
      {"sparse list: 3 rows from 2051", 2051, 3, 0, 1024, false, false},
      {"sparse list: 3 rows from 2051, last block picked", 2051, 3, 0, 1024, false, true},
      {"sparse list: 7 rows from 2051", 2051, 7, 0, 1024, false, false},
      {"sparse list: 8 rows from 2046, the first 2 dense", 2046, 8, 2, 1024, false, false},
      {"sparse list: 4 rows without a common block", 8192, 4, 0, 2100, true, true},
      {"sparse list: 9000 blocks", 35996, 4, 0, 9001, false, false},
      {"sparse list: 9000 blocks, last block picked", 35996, 4, 0, 9001, false, true},
  };
  int fails = 0;
  for (const Case &c : cases) {
    const uint32_t end = c.pos0 + c.rows, sparsePos0 = c.pos0 + c.sparse0, words = (c.maxBlocks + 31) / 32;
    const uint32_t first = sparsePos0 / 4, groups = (end - 1) / 4 - first + 1;
    std::vector<uint32_t> masks(size_t(c.rows) * words, 0);
    const auto word = [&](uint32_t row, uint32_t block) -> uint32_t & { return masks[size_t(row) * words + block / 32]; };
    std::mt19937 rng(42 + c.pos0);
    for (uint32_t r = c.sparse0; r < c.rows; ++r) {
      const uint32_t pos = c.pos0 + r, complete = (pos + 1) / 4;
      if (c.disjoint) {
        for (uint32_t k = 0; k < 512 && r * 512 + k < complete; ++k) {
          const uint32_t block = r * 512 + k;
          word(r, block) |= 1u << (block % 32);
        }
      } else {
        const uint32_t target = std::min(512u, complete);
        uint32_t added = 0;
        while (added < target) {
          const uint32_t block = rng() % complete;
          const uint32_t bit = 1u << (block % 32);
          if (!(word(r, block) & bit)) {
            word(r, block) |= bit;
            ++added;
          }
        }
      }
      if (pos % 4 == 3) {
        const uint32_t bit = 1u << (pos / 4 % 32);
        word(r, pos / 4) = c.picksOpen ? word(r, pos / 4) | bit : word(r, pos / 4) & ~bit;
      }
    }

    const BufView lists = buffer(gpu, std::vector<uint32_t>(size_t(groups) * kPrefillSparseListStride));
    const BufView counts = buffer(gpu, std::vector<uint32_t>(groups));
    const PrefillAttnArgs a{c.pos0, c.rows, c.sparse0, c.sparse0, first, groups, end / 4, words};
    Encoder enc(gpu);
    enc.dispatch("prefill_attn_sparse_list", {buffer(gpu, masks), lists, counts}, MTLSizeMake(groups, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.finish();

    bool ok = true;
    for (uint32_t g = 0; g < groups; ++g) {
      std::vector<uint32_t> want;
      for (uint32_t block = 0; block < std::max(end / 4, first + g + 1); ++block) {
        uint32_t rows = 0;
        for (uint32_t lane = 0; lane < 4; ++lane) {
          const uint32_t pos = (first + g) * 4 + lane;
          if (pos < sparsePos0 || pos >= end) continue;
          const bool open = lane < 3 && block == first + g;
          const bool picked = block < (pos + 1) / 4 && word(pos - c.pos0, block) >> (block % 32) & 1;
          rows |= uint32_t(open || picked) << lane;
        }
        if (rows) want.push_back(block << 4 | rows);
      }
      const uint32_t *got = reinterpret_cast<const uint32_t *>(lists.host) + size_t(g) * kPrefillSparseListStride;
      ok = ok && reinterpret_cast<const uint32_t *>(counts.host)[g] == want.size() &&
           !std::memcmp(got, want.data(), want.size() * 4);
    }
    fails += report(c.name, ok);
  }
  return fails;
}

// Encodes any positive float s <= 65000 into three non-overlapping BF16 terms whose sum with q = [1, 1, 1, 0, ...]
// reproduces s bit-identically in both BF16 matmul2d and FP32 dot products.
void splitPositiveBf16(float s, uint16_t *dst) {
  if (!(s > 0.f)) return;
  float rem = std::min(s, 65000.f);
  for (int t = 0; t < 3; ++t) {
    uint32_t u = 0;
    std::memcpy(&u, &rem, 4);
    u &= 0xFFFF0000u;
    float hi = 0.f;
    std::memcpy(&hi, &u, 4);
    dst[t] = uint16_t(u >> 16);
    rem -= hi;
  }
}

// Radix block selection boundaries on prefill_qsa_select_codes (1,920-candidate fast path vs >1,920 fallback,
// early return on complete <= 512, ties, zeros, subnormals, and end-to-end coded scoring).
int qsaSelectCodes(Gpu &gpu) {
  struct Case {
    const char *name;
    uint32_t complete;
    int kind;
  };
  const Case cases[] = {
      {"block selection: 512 complete early return", 512, 9},
      {"block selection: 513 zeros", 513, 0},
      {"block selection: 1921 zeros", 1921, 0},
      {"block selection: 5000 zeros", 5000, 0},
      {"block selection: 8192 zeros", 8192, 0},
      {"block selection: 10000 zeros", 10000, 0},
      {"block selection: 2500 equal positive", 2500, 1},
      {"block selection: 5000 equal positive", 5000, 1},
      {"block selection: 8192 equal positive", 8192, 1},
      {"block selection: 1920 in threshold bin (fast path)", 4000, 2},
      {"block selection: 1921 in threshold bin (fallback)", 4000, 3},
      {"block selection: 2500 in threshold bin shuffled", 4000, 4},
      {"block selection: 500 above + 1400 equal (fast path)", 4000, 5},
      {"block selection: 500 above + 2000 equal (fallback)", 4000, 6},
      {"block selection: subnormals, zeros, negatives, +inf", 4000, 7},
      {"block selection: exact 512 in top bin", 4000, 8},
      {"block selection: 5664 random", 5664, 10},
      {"block selection: 2500 all negative", 2500, 11},
  };

  int fails = 0;
  std::mt19937 rng(12345);
  for (const Case &tc : cases) {
    const uint32_t complete = tc.complete, pos0 = complete * 4 - 1;
    const uint32_t words = (complete + 31) / 32, stride = (complete + 63) / 64 * 64;
    std::vector<float> exact(complete, 0.f);
    std::vector<uint16_t> approx(stride, 0);

    std::vector<uint32_t> idxs(complete);
    for (uint32_t i = 0; i < complete; ++i) idxs[i] = i;
    if (tc.kind == 1) {
      std::fill(exact.begin(), exact.end(), 1.25f);
    } else if (tc.kind == 2 || tc.kind == 3) {
      const uint32_t cnt = tc.kind == 2 ? 1920u : 1921u;
      std::fill(exact.begin(), exact.end(), 0.1f);
      std::shuffle(idxs.begin(), idxs.end(), rng);
      for (uint32_t i = 0; i < cnt; ++i) exact[idxs[i]] = 1.0f + float(i + 1u) * 0x1p-19f;
    } else if (tc.kind == 4) {
      std::shuffle(idxs.begin(), idxs.end(), rng);
      for (uint32_t i = 0; i < 2500; ++i) exact[idxs[i]] = 2.0f + float(rng() & 0x1FFFu) * 0x1p-20f;
    } else if (tc.kind == 5 || tc.kind == 6) {
      const uint32_t eqCnt = tc.kind == 5 ? 1400u : 2000u;
      std::fill(exact.begin(), exact.end(), 0.05f);
      std::shuffle(idxs.begin(), idxs.end(), rng);
      for (uint32_t i = 0; i < 500; ++i) exact[idxs[i]] = 16.0f + float(i) * 0.25f;
      for (uint32_t i = 0; i < eqCnt; ++i) exact[idxs[500 + i]] = 4.0f;
    } else if (tc.kind == 7) {
      for (uint32_t i = 0; i < complete; ++i) {
        const uint32_t m = i % 8;
        if (m == 0) exact[i] = -5.0f;
        else if (m == 1) exact[i] = -0.0f;
        else if (m == 2) exact[i] = 0.0f;
        else if (m == 3) exact[i] = kInf;
        else if (m == 4) exact[i] = 0x1p-22f; // FP16 subnormal
        else if (m == 5) exact[i] = 0x1p-24f; // smallest FP16 subnormal
        else exact[i] = float((rng() & 0xFFu) + 1u) * 0.01f;
      }
    } else if (tc.kind == 8) {
      std::fill(exact.begin(), exact.end(), 0.5f);
      for (uint32_t i = 0; i < 512; ++i) exact[i * 7] = 128.0f + float(i % 4) * 0.01f;
    } else if (tc.kind == 9) {
      for (uint32_t i = 0; i < complete; ++i) exact[i] = float(i + 1);
    } else if (tc.kind == 10) {
      std::uniform_real_distribution<float> dist(-2.0f, 8.0f);
      for (uint32_t i = 0; i < complete; ++i) exact[i] = dist(rng);
    } else if (tc.kind == 11) {
      for (uint32_t i = 0; i < complete; ++i) exact[i] = -1.0f - float(i) * 0.01f;
    }

    // prefill_qsa_select_codes uses 2 rows of qBf in its matmul2d(8, 16, 32) tile even when rows == 1.
    std::vector<uint16_t> qBf(2 * 4 * 128, 0);
    qBf[0] = qBf[1] = qBf[2] = toBf16(1.0f);
    std::vector<uint16_t> qsaIdx(size_t(complete) * 128, 0);
    for (uint32_t i = 0; i < complete; ++i) {
      if (std::isinf(exact[i]) && exact[i] > 0.f) {
        approx[i] = 0x7C00u;
        qsaIdx[size_t(i) * 128] = toBf16(65000.f);
      } else if (exact[i] > 0.f) {
        approx[i] = toFp16(exact[i]);
        splitPositiveBf16(exact[i], &qsaIdx[size_t(i) * 128]);
      } else {
        approx[i] = 0u;
        if (exact[i] < 0.f) qsaIdx[size_t(i) * 128] = toBf16(-4.0f);
      }
    }

    // unit = 64 * lim.x * sum(qSc) = 64 * 2^-16 * 1024 = 1.0, near ~ 4.3e-5.
    std::vector<float> scales(stride + 4, 0.f);
    scales[stride] = 1024.f;
    std::vector<float> limits(64, 0.f);
    limits[0] = 0x1p-16f;

    const uint32_t poison = tc.kind == 9 ? 0xA5A5A5A5u : 0xDEADBEEFu;
    const BufView mask = buffer(gpu, std::vector<uint32_t>(words, poison));
    const PrefillQsaArgs a{pos0, 1, 0, 0, complete, stride, 1, words};
    Encoder enc(gpu);
    enc.dispatch("prefill_qsa_select_codes",
                 {buffer(gpu, approx), mask, buffer(gpu, qBf), buffer(gpu, qsaIdx), buffer(gpu, scales),
                  buffer(gpu, limits)},
                 MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.finish();

    const uint32_t *got = reinterpret_cast<const uint32_t *>(mask.host);
    bool ok = true;
    if (tc.kind == 9) {
      for (uint32_t w = 0; w < words; ++w) ok = ok && got[w] == poison;
      fails += report(tc.name, ok);
      continue;
    }

    std::vector<uint32_t> ord(complete), want(words, 0);
    for (uint32_t i = 0; i < complete; ++i) ord[i] = i;
    std::partial_sort(ord.begin(), ord.begin() + 512, ord.end(), [&](uint32_t x, uint32_t y) {
      const uint32_t kx = floatBits(exact[x]), ky = floatBits(exact[y]);
      return kx != ky ? kx > ky : x < y;
    });
    for (uint32_t i = 0; i < 512; ++i) want[ord[i] >> 5] |= 1u << (ord[i] & 31u);
    for (uint32_t w = 0; w < words; ++w) ok = ok && got[w] == want[w];
    fails += report(tc.name, ok);
  }

  // End-to-end 3-kernel check: prefill_qsa_code -> prefill_qsa_score_codes -> prefill_qsa_select_codes across 5 rows
  // straddling the 512-block boundary (pos0 = 2046: rows 0..1 have <= 512 complete blocks, rows 2..4 have 513).
  {
    constexpr uint32_t pos0 = 2046, rows = 5, maxComplete = (pos0 + rows) / 4, stride = (maxComplete + 63) / 64 * 64;
    constexpr uint32_t words = (maxComplete + 31) / 32;
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<uint16_t> qBf(rows * 4 * 128), qsaIdx(maxComplete * 128);
    for (uint16_t &v : qBf) v = toBf16(ud(rng));
    for (uint16_t &v : qsaIdx) v = toBf16(ud(rng));
    const BufView bQBf = buffer(gpu, qBf), bIdx = buffer(gpu, qsaIdx);
    const BufView bCodes = buffer(gpu, std::vector<int8_t>((stride + rows * 4) * 128));
    const BufView bScales = buffer(gpu, std::vector<float>(stride + rows * 4));
    const BufView bLimits = buffer(gpu, std::vector<float>(64));
    const BufView bScores = buffer(gpu, std::vector<uint16_t>(rows * stride));
    const BufView bMask = buffer(gpu, std::vector<uint32_t>(rows * words, 0xA5A5A5A5u));
    const PrefillQsaArgs a{pos0, rows, 0, 0, maxComplete, stride, 1, words};
    Encoder enc(gpu);
    enc.dispatch("prefill_qsa_code", {bQBf, bIdx, bCodes, bScales, bLimits}, MTLSizeMake(32, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.dispatch("prefill_qsa_score_codes", {bCodes, bScales, bLimits, bScores},
                 MTLSizeMake((maxComplete + 127) / 128, (rows + 63) / 64, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.dispatch("prefill_qsa_select_codes", {bScores, bMask, bQBf, bIdx, bScales, bLimits}, MTLSizeMake(rows, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.finish();

    const uint32_t *got = reinterpret_cast<const uint32_t *>(bMask.host);
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t comp = (pos0 + r + 1) / 4;
      if (comp <= 512) {
        for (uint32_t w = 0; w < words; ++w) ok = ok && got[r * words + w] == 0xA5A5A5A5u;
        continue;
      }
      std::vector<float> refS(comp);
      for (uint32_t b = 0; b < comp; ++b) {
        float tot = 0.f;
        for (uint32_t h = 0; h < 4; ++h) {
          float dot = 0.f;
          for (uint32_t d = 0; d < 128; ++d)
            dot += bf16ToFloat(qBf[(r * 4 + h) * 128 + d]) * bf16ToFloat(qsaIdx[b * 128 + d]);
          tot += std::max(dot, 0.f);
        }
        refS[b] = tot;
      }
      std::vector<uint32_t> ord(comp), want(words, 0);
      for (uint32_t i = 0; i < comp; ++i) ord[i] = i;
      std::partial_sort(ord.begin(), ord.begin() + 512, ord.end(), [&](uint32_t x, uint32_t y) {
        const uint32_t kx = floatBits(refS[x]), ky = floatBits(refS[y]);
        return kx != ky ? kx > ky : x < y;
      });
      for (uint32_t i = 0; i < 512; ++i) want[ord[i] >> 5] |= 1u << (ord[i] & 31u);
      for (uint32_t w = 0; w < words; ++w) ok = ok && got[r * words + w] == want[w];
    }
    fails += report("block selection: coded pipeline across 512-block boundary", ok);
  }
  return fails;
}

// Sparse INT8-query prefill attention (prefill_attn_sparse_q8q) across stage boundaries, dynamic reference raising,
// subnormal value scales, partial row tiles, NaN-poisoned padding rows, and NaN-poisoned tokens past endPos.
int sparseAttn(Gpu &gpu) {
  struct Case {
    const char *name;
    uint32_t pos0, rows, sparse0, entries;
    int kind;
  };
  const Case cases[] = {
      {"sparse attn: 64 entries", 2048, 4, 0, 64, 0},
      {"sparse attn: 0 entries", 2048, 4, 0, 0, 0},
      {"sparse attn: 16 entries (half stage)", 2048, 4, 0, 16, 0},
      {"sparse attn: 17 entries (cross stage)", 2048, 4, 0, 17, 0},
      {"sparse attn: 33 entries (multi-step)", 2048, 4, 0, 33, 0},
      {"sparse attn: score jump in step 1", 2048, 4, 0, 64, 1},
      {"sparse attn: value scale jump in step 1", 2048, 4, 0, 64, 2},
      {"sparse attn: zero then huge value scale", 2048, 4, 0, 64, 3},
      {"sparse attn: row 0 hidden until step 2", 2048, 4, 0, 96, 4},
      {"sparse attn: partial 3 rows at 2051", 2051, 3, 0, 35, 0},
      {"sparse attn: partial 7 rows at 2050, first 2 dense", 2050, 7, 2, 35, 0},
      {"sparse attn: tiny value scale", 2048, 4, 0, 32, 5},
      {"sparse attn: NaN poison past endPos", 2050, 1, 0, 10, 6},
      {"sparse attn: single-token spike inside block", 2048, 4, 0, 64, 7},
      {"sparse attn: extreme step-0 scores", 2048, 4, 0, 64, 8},
      {"sparse attn: NaN-padded query rows (1 row at 2051)", 2051, 1, 0, 32, 9},
      {"sparse attn: NaN-padded query rows (3 rows at 2050, first 2 dense)", 2050, 3, 2, 32, 9},
  };

  constexpr uint32_t D = 256, QH = 16, KVH = 2, GQA = 8;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
  std::uniform_int_distribution<int> idist(-127, 127);

  int fails = 0;
  for (const Case &tc : cases) {
    const uint32_t endPos = tc.pos0 + tc.rows, sparsePos0 = tc.pos0 + tc.sparse0;
    const uint32_t firstGrp = sparsePos0 / 4, lastGrp = (endPos - 1) / 4, nGrps = lastGrp - firstGrp + 1;
    const uint32_t T = (endPos + 15) / 4 * 4;

    std::vector<int8_t> kcRaw(size_t(T) * KVH * D), vcRaw(size_t(T) * KVH * D);
    std::vector<float> ks(size_t(T) * KVH), vs(size_t(T) * KVH);
    for (int8_t &v : kcRaw) v = int8_t(idist(rng));
    for (int8_t &v : vcRaw) v = int8_t(idist(rng));
    for (float &v : ks) v = 0.01f + 0.03f * std::fabs(ud(rng));
    for (float &v : vs) v = 0.01f + 0.03f * std::fabs(ud(rng));

    std::vector<int8_t> qCodes(size_t(KVH) * (tc.rows + 6) * 8 * D, tc.kind == 9 ? 127 : 0);
    std::vector<float> qScales(size_t(KVH) * (tc.rows + 6) * 8, tc.kind == 9 ? kNan : 0.f);
    if (tc.kind == 9) {
      for (size_t i = 0; i < qScales.size(); ++i) qScales[i] = (i & 1) ? kInf : kNan;
    }
    std::vector<uint16_t> qRaw(size_t(tc.rows) * QH * 2 * D, 0);
    for (uint32_t r = 0; r < tc.rows; ++r) {
      for (uint32_t h = 0; h < QH; ++h) {
        const uint32_t kh = h / GQA, qg = h & 7u;
        const size_t qRow = size_t(kh) * (tc.rows + 6) + (r + 3);
        qScales[qRow * 8 + qg] = (0.4f + 0.2f * std::fabs(ud(rng))) / 127.f;
        for (uint32_t d = 0; d < D; ++d) {
          qCodes[qRow * 8 * D + qg * D + d] = int8_t(idist(rng));
          qRaw[(size_t(r) * QH + h) * 2 * D + D + d] = toBf16(ud(rng));
        }
      }
    }

    std::vector<uint32_t> lists(size_t(nGrps) * kPrefillSparseListStride, 0);
    std::vector<uint32_t> counts(nGrps, tc.entries);
    for (uint32_t gi = 0; gi < nGrps; ++gi) {
      const uint32_t g = firstGrp + gi;
      uint32_t *L = &lists[size_t(gi) * kPrefillSparseListStride];
      for (uint32_t i = 0; i < tc.entries; ++i) {
        const uint32_t blk = (i + 1 < tc.entries) ? (i * 4) : g;
        const uint32_t m = (tc.kind == 4 && i < 64) ? 0xEu : 0xFu;
        L[i] = (blk << 4) | m;
      }
    }

    if (tc.kind == 1) {
      for (uint32_t t = 128 * 4; t < 128 * 4 + 4; ++t)
        for (uint32_t kh = 0; kh < KVH; ++kh) ks[size_t(t) * KVH + kh] = 10.0f;
    } else if (tc.kind == 2 || tc.kind == 3) {
      const float lo = tc.kind == 2 ? 1e-6f : 0.0f, hi = tc.kind == 2 ? 500.0f : 1e6f;
      for (uint32_t i = 0; i < 63; ++i)
        for (uint32_t t = i * 16; t < i * 16 + 4; ++t)
          for (uint32_t kh = 0; kh < KVH; ++kh) vs[size_t(t) * KVH + kh] = i < 32 ? lo : hi;
    } else if (tc.kind == 5) {
      std::fill(vs.begin(), vs.end(), 1e-18f);
    } else if (tc.kind == 6) {
      for (uint32_t t = endPos; t < T; ++t) {
        for (uint32_t kh = 0; kh < KVH; ++kh) {
          ks[size_t(t) * KVH + kh] = kNan;
          vs[size_t(t) * KVH + kh] = kInf;
          for (uint32_t d = 0; d < D; ++d) {
            kcRaw[(size_t(t) * KVH + kh) * D + d] = 127;
            vcRaw[(size_t(t) * KVH + kh) * D + d] = -127;
          }
        }
      }
    } else if (tc.kind == 7) {
      const uint32_t blk = 40 * 4;
      for (uint32_t kh = 0; kh < KVH; ++kh) {
        ks[size_t(blk * 4 + 2) * KVH + kh] = 30.0f;
        vs[size_t(blk * 4 + 2) * KVH + kh] = 100.0f;
        ks[size_t(blk * 4 + 0) * KVH + kh] = 0.001f;
        vs[size_t(blk * 4 + 0) * KVH + kh] = 0.001f;
      }
    } else if (tc.kind == 8) {
      std::fill(ks.begin(), ks.end(), 20.0f);
      std::fill(vs.begin(), vs.end(), 1e-4f);
    }

    // Pack KV codes into kv_blk_byte block layout expected by prefill_attn_sparse_q8q.
    std::vector<int8_t> kc((T / 4) * KVH * 1024, 0), vc((T / 4) * KVH * 1024, 0);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t kh = 0; kh < KVH; ++kh)
        for (uint32_t d = 0; d < D; ++d) {
          kc[kv_blk_byte(t, kh, d)] = kcRaw[(size_t(t) * KVH + kh) * D + d];
          vc[kv_blk_byte(t, kh, d)] = vcRaw[(size_t(t) * KVH + kh) * D + d];
        }

    std::vector<float> expected(size_t(tc.rows) * QH * D, 0.f);
    for (uint32_t gi = 0; gi < nGrps; ++gi) {
      const uint32_t g = firstGrp + gi;
      const uint32_t *L = &lists[size_t(gi) * kPrefillSparseListStride];
      for (uint32_t lr = 0; lr < 4; ++lr) {
        const uint32_t pos = g * 4 + lr;
        if (pos < sparsePos0 || pos >= endPos) continue;
        const uint32_t r = pos - tc.pos0;
        for (uint32_t h = 0; h < QH; ++h) {
          const uint32_t kh = h / GQA, qg = h & 7u;
          const size_t qRow = size_t(kh) * (tc.rows + 6) + (r + 3);
          const int8_t *qVec = &qCodes[qRow * 8 * D + qg * D];
          const double qSc = double(qScales[qRow * 8 + qg]);
          std::vector<uint32_t> vis;
          std::vector<double> scs;
          double maxS = -double(kInf);
          for (uint32_t i = 0; i < tc.entries; ++i) {
            const uint32_t raw = L[i];
            if (!(((raw & 0xFu) >> lr) & 1u)) continue;
            const uint32_t tok0 = (raw >> 4) * 4;
            for (uint32_t off = 0; off < 4; ++off) {
              const uint32_t t = tok0 + off;
              if (t > pos) continue;
              int32_t dot = 0;
              for (uint32_t d = 0; d < D; ++d) dot += int32_t(qVec[d]) * int32_t(kcRaw[(size_t(t) * KVH + kh) * D + d]);
              const double s = double(dot) * qSc * double(ks[size_t(t) * KVH + kh]) * 0.0625;
              vis.push_back(t);
              scs.push_back(s);
              maxS = std::max(maxS, s);
            }
          }
          std::vector<double> out(D, 0.0);
          if (!vis.empty()) {
            double denom = 0.0;
            for (size_t j = 0; j < vis.size(); ++j) {
              const double w = std::exp(scs[j] - maxS);
              denom += w;
              const double wv = w * double(vs[size_t(vis[j]) * KVH + kh]);
              for (uint32_t d = 0; d < D; ++d) out[d] += wv * double(vcRaw[(size_t(vis[j]) * KVH + kh) * D + d]);
            }
            for (uint32_t d = 0; d < D; ++d) out[d] /= denom;
          }
          for (uint32_t d = 0; d < D; ++d) {
            const float gate = bf16ToFloat(qRaw[(size_t(r) * QH + h) * 2 * D + D + d]);
            const float sig = 1.0f / (1.0f + std::exp(-gate));
            expected[(size_t(r) * QH + h) * D + d] = roundBf16(roundBf16(float(out[d])) * sig);
          }
        }
      }
    }

    const BufView bOut = buffer(gpu, std::vector<uint16_t>(size_t(tc.rows) * QH * D, 0x7FC0u));
    const PrefillAttnArgs a{tc.pos0, tc.rows, tc.sparse0, tc.sparse0, firstGrp, nGrps, endPos / 4, 0};
    Encoder enc(gpu);
    enc.dispatch("prefill_attn_sparse_q8q",
                 {buffer(gpu, qCodes), buffer(gpu, qScales), buffer(gpu, qRaw), buffer(gpu, kc), buffer(gpu, ks),
                  buffer(gpu, vc), buffer(gpu, vs), buffer(gpu, lists), buffer(gpu, counts), bOut},
                 MTLSizeMake(nGrps, KVH, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
    enc.finish();

    const uint16_t *gotBf = reinterpret_cast<const uint16_t *>(bOut.host);
    double num = 0, den = 0;
    bool finite = true, untouchedDense = true;
    for (uint32_t r = 0; r < tc.rows; ++r) {
      for (size_t j = 0; j < QH * D; ++j) {
        const uint16_t g16 = gotBf[size_t(r) * QH * D + j];
        if (r < tc.sparse0) {
          untouchedDense = untouchedDense && g16 == 0x7FC0u;
          continue;
        }
        const float gf = bf16ToFloat(g16), ef = expected[size_t(r) * QH * D + j];
        finite = finite && std::isfinite(gf);
        const double diff = double(gf) - double(ef);
        num += diff * diff;
        den += double(ef) * double(ef);
      }
    }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    fails += report(tc.name, finite && untouchedDense && rel <= 0.02);
  }
  return fails;
}

// A NaN in row 1 must reach that row's scales, and nothing else.
int nanReachesScales(Gpu &gpu) {
  constexpr uint32_t R = 2, H = 2048, W = 4 * H, scales = W / 32;
  constexpr uint16_t kHalfBf16 = 0x3F00;
  const BufView norm = buffer(gpu, std::vector<float>(W, 1)), inject = buffer(gpu, std::vector<uint8_t>(32768 + 2048));
  const BufView codes = buffer(gpu, std::vector<int8_t>(R * W)), out = buffer(gpu, std::vector<float>(R * scales));
  const BufView wNew = buffer(gpu, std::vector<float>(R * 4)), wPrev = buffer(gpu, std::vector<float>(R * 4, 1));
  const BufView branch = buffer(gpu, std::vector<uint16_t>(R * H, kHalfBf16));
  std::vector<uint16_t> streams(R * W, kHalfBf16);
  const auto check = [&](const char *name, uint32_t bad) {
    const float *s = reinterpret_cast<const float *>(out.host);
    bool ok = true;
    for (uint32_t i = 0; i < R * scales; ++i)
      ok = ok && (i >= scales && i < scales + bad ? std::isnan(s[i]) : std::isfinite(s[i]) && s[i] > 0);
    return report(name, ok);
  };

  constexpr size_t kExpertRows = 2048 * 8;
  std::vector<float> experts(kExpertRows * H / 4 + kExpertRows * H / 32);
  std::fill_n(&experts[kExpertRows * H / 4], R * 8 * H / 32, 0.01f);
  experts[kExpertRows * H / 4 + 8 * H / 32] = kNan;
  const uint32_t rows = R;
  Encoder merged(gpu);
  merged.dispatch("prefill_moe_combine_hc_norm_q8_codes",
                  {buffer(gpu, streams), norm, inject, codes, out, wNew, wPrev, buffer(gpu, experts),
                   buffer(gpu, std::vector<float>(R * 8, 0.125f)), branch, buffer(gpu, std::vector<float>(R, 0.5f))},
                  MTLSizeMake(R, 1, 1), MTLSizeMake(1024, 1, 1), &rows, sizeof rows);
  merged.finish();
  int fails = check("NaN in an expert's output: the whole row", scales);

  streams[W + 17] = 0x7FC0; // NaN in row 1, stream 0
  const PrefillHcArgs a{R, 0, 0, 0};
  Encoder enc(gpu);
  enc.dispatch("prefill_hc_norm_q8_codes", {buffer(gpu, streams), norm, inject, codes, out, wNew, branch, wPrev},
               MTLSizeMake(R, 1, 1), MTLSizeMake(1024, 1, 1), &a, sizeof a);
  enc.finish();
  return fails + check("NaN in one stream: that stream only", scales / 4);
}

// GDN's 16-row blocks against its recurrence row by row, for part blocks, decays and update rates of 0 and 1,
// mid-chunk sharp decay drops at the 16-row WY boundary, and states and values of extreme sizes.
int gdnBlocks(Gpu &gpu) {
  constexpr uint32_t D = 128, kKeyHeads = 16, kHeads = 32, B = 16, C = 8192;
  struct Case {
    const char *name;
    uint32_t rows;
    float state, value;
    float rate, forget;
    bool dropAt16;
  };
  const Case cases[] = {
      {"GDN: 1 row", 1, 0.1f, 1, 0, 0, false},
      {"GDN: 2 rows", 2, 0.1f, 1, 0, 0, false},
      {"GDN: 15 rows", 15, 0.1f, 1, 0, 0, false},
      {"GDN: 16 rows", 16, 0.1f, 1, 0, 0, false},
      {"GDN: 17 rows", 17, 0.1f, 1, 0, 0, false},
      {"GDN: 33 rows", 33, 0.1f, 1, 0, 0, false},
      {"GDN: 48 rows, decay 0 and 1", 48, 0.1f, 1, 0, 1000, false},
      {"GDN: 48 rows, update rate 0 and 1", 48, 0.1f, 1, 1000, 0, false},
      {"GDN: 48 rows, huge state with sharp decay drop at row 16", 48, 1e9f, 1, 0, 0, true},
      {"GDN: 48 rows, tiny state, huge values", 48, 1e-30f, 1e10f, 0, 0, false},
  };
  const auto sigmoid = [](double x) { return 1 / (1 + std::exp(-x)); };
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> any(-1, 1);
  int fails = 0;
  for (const Case &c : cases) {
    const uint32_t blocks = (c.rows + B - 1) / B;
    std::vector<float> P(c.rows * 12288), BA(c.rows * 64), taps(C * 4), state(kHeads * D * D);
    for (size_t i = 0; i < P.size(); ++i) P[i] = any(rng) * (i % 12288 < 4096 ? 1 : c.value);
    for (uint32_t r = 0; r < c.rows; ++r)
      for (uint32_t h = 0; h < 64; ++h) {
        const float logit = h < kHeads ? c.rate : c.forget;
        BA[r * 64 + h] = logit ? (r % 2 ? -logit : logit) : 2 * any(rng);
        if (c.dropAt16 && r == 16 && h >= kHeads) BA[r * 64 + h] = 27.631f; // decay = sigmoid(-27.631) ~ 1e-12
      }
    for (uint32_t i = 0; i < C; ++i) taps[i * 4 + 3] = 1;
    for (float &v : state) v = any(rng) * c.state;
    const BufView S = buffer(gpu, state), kq = gpu.alloc(blocks * kKeyHeads * 2 * B * D * 2);
    const BufView v = gpu.alloc(c.rows * kHeads * D * 2), out = gpu.alloc(c.rows * kHeads * D * 2);
    const BufView solutions = gpu.alloc(blocks * kHeads * kPrefillGdnSolBytes), history = gpu.alloc(2 * 3 * C * 2);
    const PrefillGdnArgs a{c.rows, blocks, 0, 0};
    Encoder enc(gpu);
    enc.dispatch("prefill_gdn_conv_prep_solve",
                 {history, history, bf16ProbeBuffer(gpu, P), bf16ProbeBuffer(gpu, BA), buffer(gpu, taps),
                  buffer(gpu, std::vector<float>(kHeads, -1)), buffer(gpu, std::vector<float>(kHeads)), kq, v, solutions},
                 MTLSizeMake(kKeyHeads, blocks, 1), MTLSizeMake(128, 1, 1), &a, sizeof a);
    enc.dispatch("prefill_gdn_scan_blocks", {S, kq, v, solutions, out}, MTLSizeMake(256, 1, 1), MTLSizeMake(32, 1, 1), &a,
                 sizeof a);
    enc.finish();

    const auto bf16 = [](BufView b, size_t i) { return double(bf16ToFloat(reinterpret_cast<const uint16_t *>(b.host)[i])); };
    double wrong[2] = {}, size[2] = {};
    const auto compare = [&](int which, double got, double want) {
      wrong[which] += (got - want) * (got - want);
      size[which] += want * want;
    };
    for (uint32_t h = 0; h < kHeads; ++h) {
      std::vector<double> m(&state[h * D * D], &state[h * D * D] + D * D);
      for (uint32_t r = 0; r < c.rows; ++r) {
        const size_t key = ((r / B * kKeyHeads + h % kKeyHeads) * 2 * B + r % B) * D;
        const double rate = roundBf16(float(sigmoid(roundBf16(BA[r * 64 + h]))));
        const double decay = sigmoid(-roundBf16(BA[r * 64 + kHeads + h]));
        for (uint32_t i = 0; i < D; ++i) {
          double known = 0, read = 0;
          for (uint32_t j = 0; j < D; ++j) known += (m[i * D + j] *= decay) * bf16(kq, key + j);
          const double update = rate * (bf16(v, (r * kHeads + h) * D + i) - known);
          for (uint32_t j = 0; j < D; ++j) read += (m[i * D + j] += update * bf16(kq, key + j)) * bf16(kq, key + B * D + j);
          compare(0, bf16(out, (r * kHeads + h) * D + i), read);
        }
      }
      for (uint32_t i = 0; i < D * D; ++i) compare(1, reinterpret_cast<const float *>(S.host)[h * D * D + i], m[i]);
    }
    const double off = std::sqrt(std::max(wrong[0] / size[0], wrong[1] / size[1]));
    std::printf("  relative error %.5f\n", off);
    fails += report(c.name, off < 0.003);
  }
  return fails;
}

// Writes one 256-weight Q6_K super-block (210 bytes) from 6-bit unsigned codes q[0..255], 16 int8 sub-scales, and
// raw IEEE-754 binary16 scale bits dBits.
void writeQ6kBlock(uint8_t *b, const uint8_t *q, const int8_t *sc, uint16_t dBits) {
  std::memset(b, 0, 210);
  for (uint32_t n = 0; n < 2; ++n) {
    uint8_t *ql = b + 64 * n;
    uint8_t *qh = b + 128 + 32 * n;
    for (uint32_t l = 0; l < 32; ++l) {
      const uint8_t q0 = q[128 * n + l + 0] & 63u;
      const uint8_t q1 = q[128 * n + l + 32] & 63u;
      const uint8_t q2 = q[128 * n + l + 64] & 63u;
      const uint8_t q3 = q[128 * n + l + 96] & 63u;
      ql[l + 0] = uint8_t((q0 & 0xFu) | ((q2 & 0xFu) << 4));
      ql[l + 32] = uint8_t((q1 & 0xFu) | ((q3 & 0xFu) << 4));
      qh[l] = uint8_t((q0 >> 4) | ((q1 >> 4) << 2) | ((q2 >> 4) << 4) | ((q3 >> 4) << 6));
    }
  }
  std::memcpy(b + 192, sc, 16);
  std::memcpy(b + 208, &dBits, 2);
}

// Synthetic Q6_K greedy-head screening vs full matmul + argmax across partial _r8/_r16 row counts, subnormal FP16
// super-block scales (d = 2^-24), cross-tile exact ties, adversarial left-out directions, tiny norms, and NaN rows.
int greedyHeadQ6k(Gpu &gpu) {
  constexpr uint32_t K = 256, N = 1024, kTiles = N / 32, kRowBytes = 210;
  std::vector<uint8_t> raw(size_t(N) * kRowBytes, 0);
  std::mt19937 rng(2026);

  // Base random Q6_K vocabulary across 32 tiles of 32 tokens.
  for (uint32_t t = 0; t < N; ++t) {
    uint8_t q[K];
    int8_t sc[16];
    for (uint32_t k = 0; k < K; ++k) q[k] = uint8_t(rng() % 64);
    for (uint32_t s = 0; s < 16; ++s) sc[s] = int8_t(int(rng() % 31) - 15);
    const uint16_t dBits = toFp16(0.005f + 0.02f * float(rng() % 100) * 0.01f);
    writeQ6kBlock(&raw[size_t(t) * kRowBytes], q, sc, dBits);
  }

  const auto runMatrix = [&](const std::vector<uint8_t> &wRaw, const std::vector<std::vector<float>> &rowStates,
                             uint32_t rows, uint32_t *outGroups = nullptr) -> bool {
    const PlaneShape sh = denseM2dShape(GGML_Q6_K, K, N);
    const BufView wBuf = gpu.alloc(sh.bytes);
    denseM2dPackTileRange(GGML_Q6_K, wRaw.data(), wBuf.host, wBuf.host + sh.p1Off, wBuf.host + sh.metaOff, K,
                          kRowBytes, 0, N / 64);
    std::vector<float> errVec(N, 0.f);
    q6UpperErrorNorms(wRaw.data(), kRowBytes, 0, N, errVec.data());
    const BufView bErr = buffer(gpu, errVec);

    // Pad xBf16 to 16 rows so _r8/_r16 cooperative tensor loads have valid backing memory, with NaN poison in pad rows.
    std::vector<uint16_t> xBf(size_t(kTreeRows) * K, 0x7FC0u);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t k = 0; k < K; ++k) xBf[size_t(r) * K + k] = toBf16(rowStates[r][k]);
    const BufView bX = buffer(gpu, xBf);

    const BufView bLogits = buffer(gpu, std::vector<float>(size_t(rows) * N, 0.f));
    const BufView bWant = buffer(gpu, std::vector<uint32_t>(rows, 0xEEEEEEEEu));
    const BufView bPartials = gpu.alloc(64);
    const BufView bCounters = buffer(gpu, std::vector<uint32_t>(kTiles, 0));
    DenseM2dArgs da{K, N, rows, K, N, 0, 0, 1, sh.p1Off, sh.metaOff};
    const uint32_t vocab = N;
    const std::string rSuf = rows <= 8 ? "_r8" : "_r16";
    {
      Encoder enc(gpu);
      enc.dispatch("dense_m2d_14_bf" + rSuf, {wBuf, bX, bLogits, bPartials, bCounters}, MTLSizeMake(kTiles, 1, 1),
                   MTLSizeMake(256, 1, 1), &da, sizeof da);
      enc.dispatch("argmax_rows_v4", {bLogits, bWant}, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1), &vocab,
                   sizeof vocab);
      enc.finish();
    }

    const BufView bNorms = buffer(gpu, std::vector<float>(kTreeRows, 0.f));
    const BufView bBounds = buffer(gpu, std::vector<HeadBound>(size_t(kTreeRows) * kTiles));
    const BufView bSeedsTiles = buffer(gpu, std::vector<uint32_t>(kTreeRows, 0));
    const BufView bCandTiles = buffer(gpu, std::vector<uint32_t>(kTiles, 0));
    const BufView bGroups = buffer(gpu, std::vector<uint32_t>(4, 0));
    const BufView bSeedScores = buffer(gpu, std::vector<HeadScore>(size_t(kTreeRows) * kTreeRows));
    const BufView bCandScores = buffer(gpu, std::vector<HeadScore>(size_t(kTiles) * kTreeRows));
    const BufView bGot = buffer(gpu, std::vector<uint32_t>(rows, 0xDDDDDDDDu));
    DenseM2dArgs ha{};
    ha.K = K;
    ha.N = N;
    ha.rows = rows;
    ha.xStride = K;
    ha.p1Off = sh.p1Off;
    ha.metaOff = sh.metaOff;
    {
      Encoder enc(gpu);
      enc.dispatch("head_row_norms", {bX, bNorms}, MTLSizeMake(rows, 1, 1), MTLSizeMake(32, 1, 1), &ha, sizeof ha);
      enc.dispatch("head_screen" + rSuf, {wBuf, bX, bNorms, bErr, bBounds}, MTLSizeMake(kTiles, 1, 1),
                   MTLSizeMake(256, 1, 1), &ha, sizeof ha);
      enc.dispatch("head_seeds", {bBounds, bSeedsTiles, bGroups}, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1),
                   &ha, sizeof ha);
      enc.dispatch("head_rescore" + rSuf, {wBuf, bX, bSeedsTiles, bSeedScores}, MTLSizeMake(rows, 1, 1),
                   MTLSizeMake(256, 1, 1), &ha, sizeof ha);
      enc.dispatchThreads("head_candidates", {bBounds, bSeedScores, bCandTiles, bGroups}, MTLSizeMake(kTiles, 1, 1),
                          MTLSizeMake(256, 1, 1), &ha, sizeof ha);
      enc.dispatchIndirect("head_rescore" + rSuf, {wBuf, bX, bCandTiles, bCandScores}, bGroups, 0,
                           MTLSizeMake(256, 1, 1), &ha, sizeof ha);
      enc.dispatch("head_argmax", {bCandScores, bSeedScores, bGroups, bGot}, MTLSizeMake(rows, 1, 1),
                   MTLSizeMake(256, 1, 1), &ha, sizeof ha);
      enc.finish();
    }

    const uint32_t *want = reinterpret_cast<const uint32_t *>(bWant.host);
    const uint32_t *got = reinterpret_cast<const uint32_t *>(bGot.host);
    const float *logits = reinterpret_cast<const float *>(bLogits.host);
    const HeadBound *bounds = reinterpret_cast<const HeadBound *>(bBounds.host);
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
      ok = ok && got[r] == want[r];
      const bool rowHasNan = std::any_of(rowStates[r].begin(), rowStates[r].end(), [](float v) { return std::isnan(v); });
      if (rowHasNan) continue;
      for (uint32_t t = 0; t < kTiles; ++t) {
        const float top = *std::max_element(logits + size_t(r) * N + t * 32, logits + size_t(r) * N + (t + 1) * 32);
        ok = ok && (top <= bounds[size_t(r) * kTiles + t].bound);
      }
    }
    if (outGroups) *outGroups = *reinterpret_cast<const uint32_t *>(bGroups.host);
    return ok;
  };

  int fails = 0;

  // 1. Subnormal FP16 Q6_K scale (d = 2^-24 = 0x0001) + cross-tile exact logit tie + NaN row isolation:
  //    - Row 0: token 64 (tile 2) has d=0x0001, sc=1, q=35 (w16 = 3*2^-24, u16 = 2*2^-24) on dims 0..127;
  //      all other tokens have q=32 (w16 = 0, u16 = 2*2^-24). Must return argmax = 64.
  //    - Row 1: token 0 (tile 0) has d=0x0001, sc=1, q=36 (w16 = 4*2^-24, u16 = 6*2^-24) on dims 128..175;
  //      token 96 (tile 3) has d=0x0001, sc=1, q=35 (w16 = 3*2^-24, u16 = 2*2^-24) on dims 128..255. Must return 96.
  //      (Tile 1 wins row 1's upper-bits seed because tokens 37/293/294 have d=1.0, giving u16=1.5 on dims 128..255.)
  //    - Row 2 (Cross-tile tie): token 37 (tile 1) and token 293 (tile 9) have identical full weights, while token 294
  //      in tile 9 has higher upper-4-bit score (so tile 9 is seed) but lower full logit. Must tie-break to 37.
  //    - Row 3: NaN state (must return 0xFFFFFFFF without corrupting rows 0..2 or row 4).
  //    - Row 4: all-zero state.
  //    - Separate all -1.0f check: on q=32 subnormal rows, w16 = 0 and u16 = 2*2^-24, so the old unrounded /512
  //      bound falls below the true logit on all 32 tiles while the binary16 bound stays sound.
  {
    std::vector<uint8_t> subRaw(size_t(N) * kRowBytes, 0);
    uint8_t qZero[K];
    int8_t scOne[16];
    std::fill_n(qZero, K, 32);
    std::fill_n(scOne, 16, 1);
    for (uint32_t t = 0; t < N; ++t) writeQ6kBlock(&subRaw[size_t(t) * kRowBytes], qZero, scOne, 0x0001u);

    // Token 64 (tile 2): q = 35 on dims 0..127 (active under row 0), q = 32 on dims 128..255.
    {
      uint8_t q[K];
      std::fill_n(q, K, 32);
      std::fill_n(q, 128, 35);
      writeQ6kBlock(&subRaw[64 * kRowBytes], q, scOne, 0x0001u);
    }
    // Token 0 (tile 0) vs Token 96 (tile 3, true winner for row 1) on dims 128..255:
    {
      uint8_t qSeed[K], qWin[K];
      std::fill_n(qSeed, K, 32);
      std::fill_n(qWin, K, 32);
      std::fill_n(qSeed + 128, 48, 36); // w16 = 4*2^-24, u16 = 6*2^-24 over 48 dims -> 192*2^-24
      std::fill_n(qWin + 128, 128, 35); // w16 = 3*2^-24, u16 = 2*2^-24 over 128 dims -> 384*2^-24
      writeQ6kBlock(&subRaw[0 * kRowBytes], qSeed, scOne, 0x0001u);
      writeQ6kBlock(&subRaw[96 * kRowBytes], qWin, scOne, 0x0001u);
    }
    // Cross-tile exact tie on dims 0..63 under x = +1 with normal scale d = 1.0 (0x3C00):
    //   Tokens 37 (tile 1) and 293 (tile 9) use code 43 (x.w = 704, x.u = 608).
    //   Token 294 (tile 9) uses 63x code 40 + 1x code 44 (x.u = 612 > 608 so tile 9 is seed, x.w = 516 < 704).
    {
      uint8_t qTie[K], qBait[K];
      std::fill_n(qTie, K, 32);
      std::fill_n(qBait, K, 32);
      std::fill_n(qTie, 64, 43);
      std::fill_n(qBait, 63, 40);
      qBait[63] = 44;
      writeQ6kBlock(&subRaw[37 * kRowBytes], qTie, scOne, 0x3C00u);
      writeQ6kBlock(&subRaw[293 * kRowBytes], qTie, scOne, 0x3C00u);
      writeQ6kBlock(&subRaw[294 * kRowBytes], qBait, scOne, 0x3C00u);
    }

    std::vector<std::vector<float>> states(5, std::vector<float>(K, 0.f));
    std::fill_n(states[0].begin() + 64, 64, 1.0f);   // activates token 64 (dims 64..127), avoids dims 0..63
    std::fill_n(states[1].begin() + 128, 128, 1.0f); // activates token 0 vs token 96 (subnormal winner); tile 1 seeds
    std::fill_n(states[2].begin(), 64, 1.0f);        // activates tie tokens 37 & 293 (704) and seed bait 294 (x.u=612)
    states[3][17] = kNan;                            // NaN row
    fails += report("greedy head Q6_K: subnormal scales, cross-tile ties, NaN & zero rows",
                    runMatrix(subRaw, states, 5));
    fails += report("greedy head Q6_K: subnormal all -1 state",
                    runMatrix(subRaw, {std::vector<float>(K, -1.f)}, 1));
  }

  // 2. Adversarial states parallel to (w - u) across _r8 and _r16 partial row counts, with tiny states in their own
  //    batch so norm=1e30 rows do not force all 32 tiles open for normal-length rows.
  const auto leftOutRow = [&](uint32_t token, float length) {
    std::vector<float> d(K);
    double sum = 0;
    const uint8_t *b = &raw[size_t(token) * kRowBytes];
    _Float16 scale;
    std::memcpy(&scale, b + 208, 2);
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t quarter = k / 32 % 4;
      const uint32_t code = b[k / 128 * 64 + quarter % 2 * 32 + k % 32] >> (quarter / 2 * 4);
      d[k] = (float(code & 3u) - 1.5f) * float(scale) * float(int8_t(b[192 + k / 16]));
      sum += double(d[k]) * double(d[k]);
    }
    const float mult = sum > 0 ? length / float(std::sqrt(sum)) : 0.f;
    for (float &v : d) v *= mult;
    return d;
  };

  const float normalLengths[] = {100.f, 1.f, 1e-3f, 1e-5f};
  bool allRowsOk = true;
  for (const uint32_t rows : {1u, 2u, 7u, 8u, 9u, 15u, 16u}) {
    std::vector<std::vector<float>> states(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      const float len = normalLengths[(rows + r) % 4];
      states[r] = leftOutRow(uint32_t(rng() % N), (r & 1u) ? -len : len);
    }
    uint32_t groups = kTiles;
    allRowsOk = allRowsOk && runMatrix(raw, states, rows, &groups);
    if (rows == 1u) allRowsOk = allRowsOk && (groups < kTiles);
  }
  const float tinyLengths[] = {1e-18f, 1e-30f, 1e-36f, 0.f};
  for (const uint32_t rows : {4u, 9u}) {
    std::vector<std::vector<float>> states(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      const float len = tinyLengths[r % 4];
      states[r] = leftOutRow(uint32_t(rng() % N), (r & 1u) ? -len : len);
    }
    allRowsOk = allRowsOk && runMatrix(raw, states, rows);
  }
  fails += report("greedy head Q6_K: adversarial left-out & tiny states across 1..16 rows", allRowsOk);
  return fails;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: prefill_edge_test METALLIB\n");
    return 2;
  }
  try {
    Gpu gpu(argv[1]);
    return sparseLists(gpu) + qsaSelectCodes(gpu) + sparseAttn(gpu) + nanReachesScales(gpu) + gdnBlocks(gpu) +
                   greedyHeadQ6k(gpu)
               ? 1
               : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "prefill_edge_test: %s\n", e.what());
    return 1;
  }
}
