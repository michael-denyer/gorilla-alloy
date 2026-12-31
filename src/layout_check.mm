#include "layout_check.hpp"

#include "dense_m2d_pack.hpp"
#include "dequant.hpp"
#include "encoder.hpp"
#include "../kernels/prefill_args.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace q4e {

uint32_t ProbeRng::next() {
  state = state * 6364136223846793005ull + 1442695040888963407ull;
  return uint32_t(state >> 32);
}

int ProbeRng::in(int lo, int hi) { return lo + int(next() % uint32_t(hi - lo + 1)); }

BufView probeBuffer(Gpu &gpu, uint64_t bytes) {
  id<MTLDevice> device = gpu.device();
  id<MTLBuffer> b = [device newBufferWithLength:std::max<uint64_t>(bytes, 16) options:MTLResourceStorageModeShared];
  if (!b) throw std::runtime_error("buffer allocation failed");
  std::memset(b.contents, 0, b.length);
  return {b, 0, static_cast<uint8_t *>(b.contents)};
}

namespace {

uint16_t toBf16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return uint16_t(bits >> 16);
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

BufView f32ProbeBuffer(Gpu &gpu, const std::vector<float> &values) {
  BufView b = probeBuffer(gpu, values.size() * 4);
  std::memcpy(b.host, values.data(), values.size() * 4);
  return b;
}

BufView u32ProbeBuffer(Gpu &gpu, const std::vector<uint32_t> &values) {
  BufView b = probeBuffer(gpu, values.size() * 4);
  std::memcpy(b.host, values.data(), values.size() * 4);
  return b;
}

std::vector<float> eighths(ProbeRng &rng, size_t n) {
  std::vector<float> v(n);
  for (float &x : v) x = rng.eighth();
  return v;
}

// GGUF blocks of `rows` rows of K weights: random bytes with each block's scales
// pinned to small powers of two, so every weight is finite and moderate.
std::vector<uint8_t> syntheticRows(GgmlType type, uint32_t rows, uint32_t K, ProbeRng &rng) {
  const BlockShape shape = blockShape(type);
  const uint64_t blocks = uint64_t(rows) * K / shape.elements;
  std::vector<uint8_t> data(blocks * shape.bytes);
  if (type == GgmlType::BF16) {
    for (uint64_t i = 0; i < blocks; ++i) {
      const uint16_t v = toBf16(float(rng.in(-16, 16)) / 16.0f);
      std::memcpy(data.data() + 2 * i, &v, 2);
    }
    return data;
  }
  for (uint8_t &b : data) b = uint8_t(rng.next());
  const auto put16 = [](uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); };
  for (uint64_t i = 0; i < blocks; ++i) {
    uint8_t *b = data.data() + i * shape.bytes;
    switch (type) {
    case GgmlType::Q8_0: // d = 2^-5
      put16(b, 0x2800);
      break;
    case GgmlType::Q5_K: // d = dmin = 2^-8
      put16(b, 0x1C00);
      put16(b + 2, 0x1C00);
      break;
    case GgmlType::Q6_K: // scales in [-16, 15] and d = 2^-10, so every weight is exact in half
      for (int j = 0; j < 16; ++j) b[192 + j] = uint8_t(rng.in(-16, 15));
      put16(b + 208, 0x1400);
      break;
    case GgmlType::IQ3_S: // d = 2^-6
      put16(b, 0x2400);
      break;
    default:
      throw std::logic_error("no synthetic blocks of this type");
    }
  }
  return data;
}

std::vector<float> dequantized(GgmlType type, const std::vector<uint8_t> &blocks, uint32_t rows, uint32_t K) {
  std::vector<float> w(uint64_t(rows) * K);
  dequantize(type, blocks.data(), 0, w.size(), w.data());
  return w;
}

float dot(const float *a, const float *b, uint32_t n) {
  double s = 0;
  for (uint32_t i = 0; i < n; ++i) s += double(a[i]) * b[i];
  return float(s);
}

// The weights of one matrix: GGUF blocks for its first 64 rows and 256 inputs, packed
// by the engine's own repack into planes of the matrix's full K and N, the rest zero.
struct MoeProbeMatrix {
  MoeNativePlanes planes;
  std::vector<float> w; // [64][256]
};

constexpr uint32_t kProbeRows = 64, kProbeInputs = 256;

MoeProbeMatrix moeProbeMatrix(Gpu &gpu, GgmlType type, uint32_t K, uint32_t N, ProbeRng &rng) {
  const MoePlaneSpec sp = moePlaneSpec(type);
  MoeProbeMatrix m;
  m.planes.p0 = probeBuffer(gpu, uint64_t(N) * (K / 32) * sp.p0Bytes);
  m.planes.p1 = sp.p1Bytes ? probeBuffer(gpu, uint64_t(N) * (K / 32) * sp.p1Bytes) : m.planes.p0;
  m.planes.meta = probeBuffer(gpu, uint64_t(N) * (K / 256) * sp.metaBytes);
  m.planes.type = uint32_t(type);
  m.planes.K = K;
  m.planes.N = N;
  const std::vector<uint8_t> blocks = syntheticRows(type, kProbeRows, kProbeInputs, rng);
  const Tensor t{"layout probe", {kProbeInputs, kProbeRows}, type, 0, 0, blocks.size(), blocks.data()};
  repackMoeNativeRange(t, m.planes.p0.host, m.planes.p1.host, m.planes.meta.host, 0, 1);
  m.w = dequantized(type, blocks, kProbeRows, kProbeInputs);
  return m;
}

// A dense matrix of N rows of K weights in the dense_m2d planes.
struct DenseProbeMatrix {
  DenseM2d m2d;
  std::vector<float> w; // [N][K]
};

DenseProbeMatrix denseProbeMatrix(Gpu &gpu, GgmlType type, uint32_t K, uint32_t N, ProbeRng &rng) {
  const std::vector<uint8_t> blocks = syntheticRows(type, N, K, rng);
  const Tensor t{"layout probe", {K, N}, type, 0, 0, blocks.size(), blocks.data()};
  const PlaneShape s = denseM2dShape(uint32_t(type), K, N);
  const DenseM2d m2d{probeBuffer(gpu, s.bytes), s.p1Off, s.metaOff};
  uint8_t *to = m2d.buf.host;
  denseM2dPackTileRange(uint32_t(type), blocks.data(), to, to + s.p1Off, to + s.metaOff, K, t.rowBytes(), 0, N / 64);
  return {m2d, dequantized(type, blocks, N, K)};
}

// dense_m2d for 8 rows as decoding runs it: X as bf16 through matmul2d(8, 32, 16), and
// as f32 through matmul2d(16, 32, 16) with a cooperative left operand. The products
// are exact in float.
void probeDenseM2d(Gpu &gpu, Encoder &enc, ProbeRng &rng, std::vector<KernelProbe> &probes) {
  constexpr uint32_t R = 8, K = 256, N = 64;
  const std::vector<float> x = eighths(rng, R * K);
  const BufView xBf = bf16ProbeBuffer(gpu, x), xF32 = f32ProbeBuffer(gpu, x), unused = probeBuffer(gpu, 16);
  for (const auto &[type, bf] :
       {std::pair{GgmlType::Q5_K, true}, std::pair{GgmlType::Q6_K, true}, std::pair{GgmlType::BF16, false}}) {
    const DenseProbeMatrix m = denseProbeMatrix(gpu, type, K, N, rng);
    KernelProbe p{"dense_m2d_" + std::to_string(uint32_t(type)) + (bf ? "_bf_r8" : "_f32_r8"),
                  probeBuffer(gpu, R * N * 4), false, std::vector<float>(R * N), 1e-3};
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t n = 0; n < N; ++n) p.expected[r * N + n] = dot(&x[r * K], &m.w[n * K], K);
    DenseM2dArgs a{};
    a.K = K;
    a.N = N;
    a.rows = R;
    a.xStride = K;
    a.yStride = N;
    a.splits = 1;
    a.p1Off = m.m2d.p1Off;
    a.metaOff = m.m2d.metaOff;
    enc.dispatch(p.kernel, {m.m2d.buf, bf ? xBf : xF32, p.out, unused, unused}, MTLSizeMake(N / 32, 1, 1),
                 MTLSizeMake(256, 1, 1), &a, sizeof a);
    probes.push_back(std::move(p));
  }
}

// One moe_m2d chain over 16 rows: a tile of the shared expert and a tile of routed
// expert 0, gate and up then SwiGLU then down, with the groups table that
// moe_router_route_group_m2d_r16 would write (kernels/moe_m2d.metal's kM2d* offsets).
void probeMoeM2d(Gpu &gpu, Encoder &enc, ProbeRng &rng, std::vector<KernelProbe> &probes) {
  constexpr uint32_t R = 16, H = 2048, I = 512, kTiles = 2, kGuCols = 16, kDownCols = 32;
  constexpr uint32_t kTilesOff = 16, kSlotsOff = 416, kCountersOff = 576, kSharedExpert = 256;
  const MoeProbeMatrix g = moeProbeMatrix(gpu, GgmlType::IQ3_S, H, I, rng);
  const MoeProbeMatrix u = moeProbeMatrix(gpu, GgmlType::IQ3_S, H, I, rng);
  const MoeProbeMatrix d = moeProbeMatrix(gpu, GgmlType::IQ3_S, I, H, rng);
  const MoeProbeMatrix sg = moeProbeMatrix(gpu, GgmlType::Q5_K, H, I, rng);
  const MoeProbeMatrix su = moeProbeMatrix(gpu, GgmlType::Q5_K, H, I, rng);
  const MoeProbeMatrix sd = moeProbeMatrix(gpu, GgmlType::Q6_K, I, H, rng);
  const std::vector<float> x = eighths(rng, R * H);

  std::vector<uint32_t> groups(kCountersOff + kTiles * (1 + kDownCols), 0);
  groups[0] = kTiles * (kGuCols + kDownCols);
  groups[1] = groups[2] = 1;
  groups[4] = kTiles;
  const uint32_t tiles[] = {kSharedExpert, R, 0, 0, R, R}; // expert, rows, first slot
  std::copy(std::begin(tiles), std::end(tiles), groups.begin() + kTilesOff);
  for (uint32_t r = 0; r < R; ++r) {
    groups[kSlotsOff + r] = r * 9 + 8;
    groups[kSlotsOff + R + r] = r * 9;
  }

  KernelProbe p{"moe_m2d_chain_21_21_21_13_13_14", probeBuffer(gpu, uint64_t(R) * 9 * H * 2), true,
                std::vector<float>(uint64_t(R) * 9 * H), 0.03};
  for (const auto &[gate, up, down, slot] : {std::tuple{&sg, &su, &sd, 8u}, std::tuple{&g, &u, &d, 0u}}) {
    for (uint32_t r = 0; r < R; ++r) {
      float act[kProbeRows];
      for (uint32_t n = 0; n < kProbeRows; ++n) {
        const float gv = roundBf16(dot(&x[r * H], &gate->w[n * kProbeInputs], kProbeInputs));
        const float uv = roundBf16(dot(&x[r * H], &up->w[n * kProbeInputs], kProbeInputs));
        act[n] = roundBf16(uv * silu(gv));
      }
      for (uint32_t c = 0; c < kProbeRows; ++c)
        p.expected[uint64_t(r * 9 + slot) * H + c] = roundBf16(dot(act, &down->w[c * kProbeInputs], kProbeRows));
    }
  }
  enc.moeM2dChained(g.planes, u.planes, d.planes, sg.planes, su.planes, sd.planes, bf16ProbeBuffer(gpu, x),
                    probeBuffer(gpu, uint64_t(2 * R) * I * 2), p.out, u32ProbeBuffer(gpu, groups));
  probes.push_back(std::move(p));
}

// prefill_moe_down: two tiles of expert 0 (a full 32-row tile and a 25-row tail tile),
// checking all 32 cooperative-tensor rows as well as a partial nRows % 8 != 0 tile.
void probePrefillMoe(Gpu &gpu, Encoder &enc, ProbeRng &rng, std::vector<KernelProbe> &probes) {
  constexpr uint32_t R0 = 32, R1 = 25, R = R0 + R1, H = 2048, I = 512;
  const MoeProbeMatrix d = moeProbeMatrix(gpu, GgmlType::IQ3_S, I, H, rng);
  const std::vector<float> act = eighths(rng, R * I);
  std::vector<uint32_t> slots(R), tiles(kPrefillTileHeader + 6, 0);
  for (uint32_t r = 0; r < R; ++r) slots[r] = r;
  tiles[kPrefillTileHeader + 2] = R0; // tile 0: expert 0, start 0, 32 rows
  tiles[kPrefillTileHeader + 4] = R0; // tile 1: expert 0, start 32, 25 rows
  tiles[kPrefillTileHeader + 5] = R1;

  KernelProbe p{"prefill_moe_down_21", probeBuffer(gpu, R * H * 2), true, std::vector<float>(R * H), 1e-3};
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t c = 0; c < kProbeRows; ++c)
      p.expected[r * H + c] = roundBf16(dot(&act[r * I], &d.w[c * kProbeInputs], kProbeInputs));
  enc.dispatch(p.kernel,
               {d.planes.p0, d.planes.p1, d.planes.meta, bf16ProbeBuffer(gpu, act), u32ProbeBuffer(gpu, slots),
                u32ProbeBuffer(gpu, tiles), p.out},
               MTLSizeMake(H / 256, 2, 1), MTLSizeMake(64, 1, 1));
  probes.push_back(std::move(p));
}

// prefill_attn_causal_q8q for 2 rows at positions 30 and 31 over a 32-token INT8 cache.
void probePrefillAttention(Gpu &gpu, Encoder &enc, ProbeRng &rng, std::vector<KernelProbe> &probes) {
  constexpr uint32_t R = 2, T = 32, D = 256, QH = 16, KVH = 2, G = QH / KVH, pos0 = T - R;
  const std::vector<float> qRaw = eighths(rng, R * QH * 2 * D);
  // Queries lie as [KVH][3 rows, R rows, 3 rows][G][D].
  std::vector<int8_t> kc(T * KVH * D), vc(T * KVH * D), qc(KVH * (R + 6) * G * D);
  for (int8_t &c : qc) c = int8_t(rng.in(-127, 127));
  for (int8_t &c : kc) c = int8_t(rng.in(-127, 127));
  for (int8_t &c : vc) c = int8_t(rng.in(-127, 127));
  std::vector<float> ks(T * KVH), vs(T * KVH), qs(KVH * (R + 6) * G);
  for (float &s : qs) s = float(rng.in(5, 10)) / 1000.0f;
  for (float &s : ks) s = float(rng.in(20, 50)) / 1000.0f;
  for (float &s : vs) s = float(rng.in(5, 10)) / 1000.0f;
  BufView qCodes = probeBuffer(gpu, qc.size()), kCodes = probeBuffer(gpu, kc.size()), vCodes = probeBuffer(gpu, vc.size());
  std::memcpy(qCodes.host, qc.data(), qc.size());
  auto packKv = [&](BufView dst, const std::vector<int8_t> &src) {
    auto *d = reinterpret_cast<int8_t *>(dst.host);
    std::memset(d, 0, src.size());
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t kh = 0; kh < KVH; ++kh)
        for (uint32_t dim = 0; dim < D; ++dim) {
          const uint32_t blk = t >> 2, tin = t & 3u;
          const uint32_t run = dim >> 5, k = (dim >> 3) & 3u, y = dim & 7u;
          d[(size_t(blk) * KVH + kh) * 1024u + ((run * 8u + y) * 4u + k) * 4u + tin] = src[(t * KVH + kh) * D + dim];
        }
  };
  packKv(kCodes, kc);
  packKv(vCodes, vc);

  KernelProbe p{"prefill_attn_causal_q8q", probeBuffer(gpu, R * QH * D * 2), true, std::vector<float>(R * QH * D), 0.03};
  for (uint32_t r = 0; r < R; ++r) {
    for (uint32_t h = 0; h < QH; ++h) {
      const uint32_t kh = h / G, last = pos0 + r, at = (kh * (R + 6) + r + 3) * G + h % G;
      float s[T], m = -INFINITY, l = 0;
      for (uint32_t t = 0; t <= last; ++t) {
        double sum = 0;
        for (uint32_t i = 0; i < D; ++i) sum += double(qc[at * D + i]) * kc[(t * KVH + kh) * D + i];
        s[t] = float(sum) * qs[at] * ks[t * KVH + kh] * 0.0625f;
        m = std::max(m, s[t]);
      }
      for (uint32_t t = 0; t <= last; ++t) {
        s[t] = std::exp(s[t] - m);
        l += s[t];
      }
      for (uint32_t i = 0; i < D; ++i) {
        double o = 0;
        for (uint32_t t = 0; t <= last; ++t) o += double(roundBf16(s[t] * vs[t * KVH + kh])) * vc[(t * KVH + kh) * D + i];
        const float gate = qRaw[(r * QH + h) * 2 * D + D + i];
        p.expected[(r * QH + h) * D + i] = roundBf16(roundBf16(float(o) / l) / (1.0f + std::exp(-gate)));
      }
    }
  }
  const PrefillAttnArgs a{pos0, R, R, R, 0u, 0u, T / 4u, 0u};
  enc.dispatch(p.kernel,
               {qCodes, f32ProbeBuffer(gpu, qs), bf16ProbeBuffer(gpu, qRaw), kCodes, f32ProbeBuffer(gpu, ks), vCodes,
                f32ProbeBuffer(gpu, vs), p.out},
               MTLSizeMake(1, KVH, 1), MTLSizeMake(256, 1, 1), &a, sizeof a);
  probes.push_back(std::move(p));
}

// prefill_hc_down_ksplit, with its own copy of the lane layout, for 16 rows of a Q8_0 matrix.
void probePrefillDense(Gpu &gpu, Encoder &enc, ProbeRng &rng, std::vector<KernelProbe> &probes) {
  constexpr uint32_t R = 16, K = 256, N = 64;
  const DenseProbeMatrix m = denseProbeMatrix(gpu, GgmlType::Q8_0, K, N, rng);
  const std::vector<float> x = eighths(rng, R * K);
  KernelProbe p{"prefill_hc_down_ksplit_8", probeBuffer(gpu, R * N * 2), true, std::vector<float>(R * N), 0.03};
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t n = 0; n < N; ++n) p.expected[r * N + n] = roundBf16(silu(roundBf16(dot(&x[r * K], &m.w[n * K], K)) * 0.25f));
  const BufView p0{m.m2d.buf.buffer, m.m2d.buf.offset, nullptr};
  const BufView meta{m.m2d.buf.buffer, m.m2d.buf.offset + m.m2d.metaOff, nullptr};
  const PrefillDenseArgs a{K, N, R, K, N, 0};
  enc.dispatch(p.kernel, {p0, p0, meta, bf16ProbeBuffer(gpu, x), p.out}, MTLSizeMake(N / 32, R / 16, 1),
               MTLSizeMake(256, 1, 1), &a, sizeof a);
  probes.push_back(std::move(p));
}

} // namespace

float roundBf16(float x) {
  const uint32_t bits = uint32_t(toBf16(x)) << 16;
  float y;
  std::memcpy(&y, &bits, 4);
  return y;
}

BufView bf16ProbeBuffer(Gpu &gpu, const std::vector<float> &values) {
  BufView b = probeBuffer(gpu, values.size() * 2);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint16_t v = toBf16(values[i]);
    std::memcpy(b.host + 2 * i, &v, 2);
  }
  return b;
}

void requireProbes(Encoder &enc, const std::vector<KernelProbe> &probes) {
  enc.finish();
  std::string failed;
  for (const KernelProbe &p : probes) {
    double maxError = 0, maxValue = 0;
    for (size_t i = 0; i < p.expected.size(); ++i) {
      float got;
      if (p.bf16) {
        uint16_t h;
        std::memcpy(&h, p.out.host + 2 * i, 2);
        got = bf16ToFloat(h);
      } else {
        std::memcpy(&got, p.out.host + 4 * i, 4);
      }
      const double error = std::fabs(double(got) - p.expected[i]);
      maxError = std::isnan(error) || error > maxError ? error : maxError;
      maxValue = std::max(maxValue, std::fabs(double(p.expected[i])));
    }
    if (maxError <= p.tolerance * maxValue) continue;
    char line[160];
    std::snprintf(line, sizeof line, "%s%s is off by up to %.3g where the answer reaches %.3g", failed.empty() ? "" : "; ",
                  p.kernel.c_str(), maxError, maxValue);
    failed += line;
  }
  if (failed.empty()) return;
  throw std::runtime_error(
      "the GPU computes wrong matrix products in a start-up check (" + failed +
      "). The Metal kernels assume how the GPU lays out the elements of a cooperative tensor, which Metal leaves "
      "implementation defined, and they have been tested only on an Apple M5 Pro with macOS 27.3. This GPU, or a "
      "shader library built for an earlier macOS, lays them out differently, and the model would print nonsense.");
}

void checkDecodeKernels(Gpu &gpu) {
  ProbeRng rng;
  Encoder enc(gpu);
  std::vector<KernelProbe> probes;
  probeDenseM2d(gpu, enc, rng, probes);
  probeMoeM2d(gpu, enc, rng, probes);
  requireProbes(enc, probes);
}

void checkPrefillKernels(Gpu &gpu) {
  ProbeRng rng;
  Encoder enc(gpu);
  std::vector<KernelProbe> probes;
  probePrefillMoe(gpu, enc, rng, probes);
  probePrefillAttention(gpu, enc, rng, probes);
  probePrefillDense(gpu, enc, rng, probes);
  requireProbes(enc, probes);
}

} // namespace q4e
