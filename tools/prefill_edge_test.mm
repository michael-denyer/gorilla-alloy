// prefill_edge_test METALLIB: prompt kernels on inputs that a real prompt seldom gives them. Needs no model.
#include "../kernels/prefill_args.h"
#include "../src/encoder.hpp"
#include "../src/gpu.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace q4e;

namespace {

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

template <class T> BufView buffer(Gpu &gpu, const std::vector<T> &values) {
  const BufView b = gpu.alloc(values.size() * sizeof(T));
  std::memcpy(b.host, values.data(), values.size() * sizeof(T));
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
      for (uint32_t k = 0; k < 512; ++k) {
        const uint32_t block = c.disjoint ? r * 512 + k : rng() % complete;
        if (block < complete) word(r, block) |= 1u << (block % 32);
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

// 5,000 blocks with one score: more ties than the fast path holds. The earliest 512 win.
int tiedScores(Gpu &gpu) {
  constexpr uint32_t blocks = 5000, stride = 5056, words = (blocks + 31) / 32;
  const BufView mask = buffer(gpu, std::vector<uint32_t>(words, 0xDEADBEEF));
  const PrefillQsaArgs a{blocks * 4 - 1, 1, 0, 0, blocks, stride, 1, words};
  Encoder enc(gpu);
  enc.dispatch("prefill_qsa_select_codes",
               {buffer(gpu, std::vector<uint16_t>(stride, 0x3C00)), mask, buffer(gpu, std::vector<uint16_t>(4 * 128)),
                buffer(gpu, std::vector<uint16_t>(size_t(blocks) * 128)), buffer(gpu, std::vector<float>(stride + 4, 1)),
                buffer(gpu, std::vector<float>(256, 1))},
               MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
  enc.finish();
  bool ok = true;
  for (uint32_t w = 0; w < words; ++w)
    ok = ok && reinterpret_cast<const uint32_t *>(mask.host)[w] == (w < 512 / 32 ? ~0u : 0u);
  return report("block selection: 5000 equal scores", ok);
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
  // Whether row 1's first `bad` scales are NaN and all others are positive numbers.
  const auto check = [&](const char *name, uint32_t bad) {
    const float *s = reinterpret_cast<const float *>(out.host);
    bool ok = true;
    for (uint32_t i = 0; i < R * scales; ++i)
      ok = ok && (i >= scales && i < scales + bad ? std::isnan(s[i]) : std::isfinite(s[i]) && s[i] > 0);
    return report(name, ok);
  };

  // Eight experts' rows of int8 codes, then a scale for each 32 codes. One scale of row 1 is NaN.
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

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: prefill_edge_test METALLIB\n");
    return 2;
  }
  try {
    Gpu gpu(argv[1]);
    return sparseLists(gpu) + tiedScores(gpu) + nanReachesScales(gpu) ? 1 : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "prefill_edge_test: %s\n", e.what());
    return 1;
  }
}
