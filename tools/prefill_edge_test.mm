// prefill_edge_test METALLIB: prompt kernels on inputs that a real prompt seldom gives them. Needs no model.
#include "../kernels/prefill_args.h"
#include "../src/dequant.hpp"
#include "../src/encoder.hpp"
#include "../src/gpu.hpp"
#include "../src/layout_check.hpp"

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

// GDN's 16-row blocks against its recurrence row by row, for part blocks, decays and update rates of exactly 0 and 1, and
// states and values of extreme sizes.
int gdnBlocks(Gpu &gpu) {
  constexpr uint32_t D = 128, kKeyHeads = 16, kHeads = 32, B = 16, C = 8192;
  struct Case {
    const char *name;
    uint32_t rows;
    float state, value;  // sizes
    float rate, forget;  // logits of the update rate and of 1 - decay: as is on even rows, negated on odd ones; 0: random
  };
  const Case cases[] = {
      {"GDN: 1 row", 1, 0.1f, 1, 0, 0},
      {"GDN: 17 rows", 17, 0.1f, 1, 0, 0},
      {"GDN: 48 rows, decay 0 and 1", 48, 0.1f, 1, 0, 1000},
      {"GDN: 48 rows, update rate 0 and 1", 48, 0.1f, 1, 1000, 0},
      {"GDN: 48 rows, huge state", 48, 1e9f, 1, 0, 0},
      {"GDN: 48 rows, tiny state, huge values", 48, 1e-30f, 1e10f, 0, 0},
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
      }
    for (uint32_t i = 0; i < C; ++i) taps[i * 4 + 3] = 1; // no memory of earlier rows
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
    double wrong[2] = {}, size[2] = {}; // squared, of the outputs and of the final state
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
    fails += report(c.name, off < 0.003); // false for NaN; rounding the outputs to bf16 gives 0.002
  }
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
    return sparseLists(gpu) + tiedScores(gpu) + nanReachesScales(gpu) + gdnBlocks(gpu) ? 1 : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "prefill_edge_test: %s\n", e.what());
    return 1;
  }
}
