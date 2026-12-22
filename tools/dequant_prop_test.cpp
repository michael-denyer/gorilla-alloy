// Model-free, deterministic-seed property tests for src/dequant.cpp and the
// lossless weight packers (hc_inject_pack, dense_m2d_pack, moe_pack).
#include "../src/dense_m2d_pack.hpp"
#include "../src/dequant.hpp"
#include "../src/gguf.hpp"
#include "../src/hc_inject_pack.hpp"
#include "../src/moe_pack.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace q4e;

namespace {

int gFailures = 0;

void fail(const char *what, const char *detail = nullptr) {
  if (++gFailures <= 25) {
    if (detail) std::printf("FAIL: %s (%s)\n", what, detail);
    else std::printf("FAIL: %s\n", what);
  }
}

// Pure integer IEEE-754 binary16 -> binary32 reference conversion.
uint32_t refHalfBitsToF32Bits(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return sign;
    uint32_t m = mant;
    uint32_t e = 127 - 15 + 1;
    while ((m & 0x0400u) == 0) {
      m <<= 1;
      --e;
    }
    return sign | (e << 23) | ((m & 0x03FFu) << 13);
  }
  if (exp == 31) return sign | 0x7F800000u | (mant << 13);
  return sign | ((exp + (127 - 15)) << 23) | (mant << 13);
}

void writeU16(uint8_t *p, uint16_t v) {
  p[0] = uint8_t(v & 0xFFu);
  p[1] = uint8_t(v >> 8);
}

uint16_t readU16(const uint8_t *p) { return uint16_t(p[0] | (uint16_t(p[1]) << 8)); }

void testFloatConversions() {
  for (uint32_t i = 0; i <= 0xFFFFu; ++i) {
    const uint16_t h = uint16_t(i);
    const float bf = bf16ToFloat(h);
    const uint32_t bfBits = std::bit_cast<uint32_t>(bf);
    if (bfBits != (uint32_t(h) << 16)) {
      fail("bf16ToFloat bit mismatch");
      break;
    }

    const float hf = halfToFloat(h);
    const uint32_t gotBits = std::bit_cast<uint32_t>(hf);
    const uint32_t expBits = refHalfBitsToF32Bits(h);
    const bool isNan = ((h >> 10) & 0x1Fu) == 31 && (h & 0x03FFu) != 0;
    if (isNan) {
      if (!std::isnan(hf)) {
        fail("halfToFloat NaN lost");
        break;
      }
    } else if (gotBits != expBits) {
      fail("halfToFloat bit mismatch");
      break;
    }
  }
}

std::vector<uint8_t> makeBlockPattern(GgmlType type, uint32_t blocks, int mode, std::mt19937_64 &rng) {
  const BlockShape sh = blockShape(type);
  std::vector<uint8_t> data(uint64_t(blocks) * sh.bytes);
  for (size_t i = 0; i < data.size(); ++i) {
    if (mode == 0) data[i] = 0x00;
    else if (mode == 1) data[i] = 0xFF;
    else if (mode == 2) data[i] = (i & 1) ? 0xAA : 0x55;
    else data[i] = uint8_t(rng() & 0xFFu);
  }
  if (mode >= 3) {
    // Inject controlled half-float scales (normal, subnormal, max finite, -0) depending on mode.
    const uint16_t specialScales[] = {0x3C00, 0x0001, 0x8001, 0x7BFF, 0xFBFF, 0x0000, 0x8000, 0x3800};
    const uint16_t s = (mode == 4) ? specialScales[rng() % 8] : (mode == 5 ? uint16_t(rng() & 0xFFFFu) : uint16_t(0x3400 + (rng() % 0x0C00)));
    for (uint32_t b = 0; b < blocks; ++b) {
      uint8_t *blk = data.data() + uint64_t(b) * sh.bytes;
      if (type == GgmlType::Q4_K || type == GgmlType::Q5_K) {
        writeU16(blk, s);
        writeU16(blk + 2, (mode == 4) ? specialScales[rng() % 8] : s);
      } else if (type == GgmlType::Q6_K) {
        writeU16(blk + 208, s);
      } else if (sh.elements > 1) {
        writeU16(blk, s);
      } else if (type == GgmlType::F16 && mode == 4) {
        writeU16(blk, s);
      }
    }
  }
  return data;
}

void testQ8KnownBlock() {
  uint8_t block[34] = {};
  writeU16(block, 0x3800); // the scale, 0.5 as a half
  const int8_t values[] = {1, -2, 127, -128};
  std::memcpy(block + 2, values, sizeof values);
  float out[32];
  dequantize(GgmlType::Q8_0, block, 0, 32, out);
  if (out[0] != 0.5f || out[1] != -1.0f || out[2] != 63.5f || out[3] != -64.0f || out[31] != 0.0f)
    fail("Q8_0 known block mismatch");
}

void testDequantAllTypes() {
  const std::array<GgmlType, 13> allTypes = {
      GgmlType::F32,    GgmlType::F16,    GgmlType::BF16,   GgmlType::Q8_0,   GgmlType::Q4_K,
      GgmlType::Q5_K,   GgmlType::Q6_K,   GgmlType::IQ2_XS, GgmlType::IQ3_XXS, GgmlType::IQ4_NL,
      GgmlType::IQ3_S,  GgmlType::IQ2_S,  GgmlType::IQ4_XS,
  };
  const std::array<BlockShape, 13> expectedShapes = {{
      {1, 4},   {1, 2},   {1, 2},   {32, 34}, {256, 144}, {256, 176}, {256, 210},
      {256, 74}, {256, 98}, {32, 18}, {256, 110}, {256, 82}, {256, 136},
  }};

  std::mt19937_64 rng(0x1122334455667788ull);
  for (size_t ti = 0; ti < allTypes.size(); ++ti) {
    const GgmlType ty = allTypes[ti];
    const BlockShape sh = blockShape(ty);
    if (sh.elements != expectedShapes[ti].elements || sh.bytes != expectedShapes[ti].bytes)
      fail("blockShape mismatch", typeName(ty));
    const char *nm = typeName(ty);
    if (!nm || std::strcmp(nm, "?") == 0) fail("typeName missing");

    // Unaligned first/count must throw for block types.
    if (sh.elements > 1) {
      std::vector<uint8_t> buf(sh.bytes, 0);
      std::vector<float> out(sh.elements, 0.0f);
      bool threwFirst = false, threwCount = false;
      try {
        dequantize(ty, buf.data(), 1, sh.elements, out.data());
      } catch (const std::runtime_error &) {
        threwFirst = true;
      }
      try {
        dequantize(ty, buf.data(), 0, sh.elements - 1, out.data());
      } catch (const std::runtime_error &) {
        threwCount = true;
      }
      if (!threwFirst || !threwCount) fail("dequantize failed to reject unaligned range", nm);
    }

    // Modes: 0=zeros, 1=0xFF, 2=0x55/0xAA, 3=finite random scales, 4=extreme finite/subnormal, 5=fully random bytes.
    for (uint32_t blocks : {1u, 2u, 3u}) {
      for (int mode = 0; mode < 6; ++mode) {
        const std::vector<uint8_t> src = makeBlockPattern(ty, blocks, mode, rng);
        const uint64_t n = uint64_t(blocks) * sh.elements;
        std::vector<float> outA(n), outB(n);
        dequantize(ty, src.data(), 0, n, outA.data());
        dequantize(ty, src.data(), 0, n, outB.data());
        if (std::memcmp(outA.data(), outB.data(), n * sizeof(float)) != 0) fail("dequantize not deterministic", nm);

        // Modes 0, 3, 4 always use finite scales, so every output must be finite.
        if (mode == 0 || mode == 3 || mode == 4) {
          for (uint64_t i = 0; i < n; ++i) {
            if (!std::isfinite(outA[i])) {
              fail("non-finite output on finite-scale block", nm);
              break;
            }
          }
        }
        // Check exact bitwise values for F32/F16/BF16 and all-zero block.
        if (ty == GgmlType::F32) {
          if (std::memcmp(outA.data(), src.data(), n * 4) != 0) fail("F32 dequantize not bitwise copy");
        } else if (ty == GgmlType::F16) {
          for (uint64_t i = 0; i < n; ++i) {
            const float exp = halfToFloat(readU16(src.data() + i * 2));
            if (std::bit_cast<uint32_t>(outA[i]) != std::bit_cast<uint32_t>(exp)) fail("F16 dequantize mismatch");
          }
        } else if (ty == GgmlType::BF16) {
          for (uint64_t i = 0; i < n; ++i) {
            const float exp = bf16ToFloat(readU16(src.data() + i * 2));
            if (std::bit_cast<uint32_t>(outA[i]) != std::bit_cast<uint32_t>(exp)) fail("BF16 dequantize mismatch");
          }
        } else if (mode == 0) {
          for (uint64_t i = 0; i < n; ++i) {
            if (outA[i] != 0.0f) {
              fail("all-zero block produced non-zero output", nm);
              break;
            }
          }
        }

        // Exact slice via dequantizeRow on a 3-D tensor with non-zero offset.
        if (blocks >= 2) {
          const uint64_t rowElems = sh.elements;
          Tensor t{};
          t.type = ty;
          t.dims = {rowElems, blocks, 1};
          t.data = src.data();
          t.bytes = src.size();
          for (uint64_t r = 0; r < blocks; ++r) {
            std::vector<float> row(rowElems);
            dequantizeRow(t, r, row.data());
            if (std::memcmp(row.data(), outA.data() + r * rowElems, rowElems * sizeof(float)) != 0)
              fail("dequantizeRow mismatch vs dequantize", nm);
          }
        }
      }
    }
  }
}

void fillRandomBytes(std::vector<uint8_t> &v, std::mt19937_64 &rng) {
  for (auto &b : v) b = uint8_t(rng() & 0xFFu);
}

void testPackHcInjectQ8(std::mt19937_64 &rng) {
  constexpr uint64_t kRowDataBytes = 256 * 34;
  static_assert(kHcInjectQ8Bytes == 4 * kRowDataBytes, "hc_inject Q8 size mismatch");
  const uint64_t rowStride = kRowDataBytes + 17; // test non-tight stride
  std::vector<uint8_t> src(4 * rowStride, 0xCC);
  for (uint32_t j = 0; j < 4; ++j)
    for (uint64_t i = 0; i < kRowDataBytes; ++i) src[j * rowStride + i] = uint8_t(rng() & 0xFFu);

  std::vector<uint8_t> dst1(kHcInjectQ8Bytes), dst2(kHcInjectQ8Bytes);
  packHcInjectQ8(src.data(), rowStride, dst1.data());
  packHcInjectQ8(src.data(), rowStride, dst2.data());
  if (dst1 != dst2) fail("packHcInjectQ8 not deterministic");

  // Inverse unpack and bitwise equality.
  std::vector<uint8_t> recon(4 * rowStride, 0xCC);
  for (uint32_t j = 0; j < 4; ++j)
    for (uint32_t b = 0; b < 256; ++b) {
      uint8_t *blk = recon.data() + j * rowStride + uint64_t(b) * 34;
      std::memcpy(blk, dst1.data() + 4 * 8192 + (b * 4 + j) * 2, 2);
      for (uint32_t g = 0; g < 8; ++g) std::memcpy(blk + 2 + g * 4, dst1.data() + ((b * 8 + g) * 4 + j) * 4, 4);
    }
  if (recon != src) fail("packHcInjectQ8 round-trip mismatch");
}

void testDenseM2dPack(std::mt19937_64 &rng) {
  if (denseM2dSupported(GGML_F32, 256, 64)) fail("denseM2dSupported accepted F32");
  if (denseM2dSupported(GGML_Q8_0, 128, 64)) fail("denseM2dSupported accepted K=128");
  if (denseM2dSupported(GGML_Q8_0, 256, 32)) fail("denseM2dSupported accepted N=32");
  if (alignUp16(0) != 0 || alignUp16(1) != 16 || alignUp16(16) != 16 || alignUp16(17) != 32)
    fail("alignUp16 wrong");

  const uint32_t types[] = {GGML_Q8_0, GGML_IQ4_XS, GGML_Q5_K, GGML_Q6_K, GGML_BF16};
  const uint32_t K = 512, N = 128, G = K / 32, S = G / 8;

  for (uint32_t ty : types) {
    if (!denseM2dSupported(ty, K, N)) fail("denseM2dSupported rejected valid shape");
    const DenseM2dLayout L = denseM2dLayout(ty);
    const BlockShape bs = blockShape(GgmlType(ty));
    const uint64_t dataRow = uint64_t(K / bs.elements) * bs.bytes;
    const uint64_t rowStride = dataRow + 13;
    std::vector<uint8_t> src(N * rowStride, 0xDD);
    for (uint32_t r = 0; r < N; ++r)
      for (uint64_t i = 0; i < dataRow; ++i) src[r * rowStride + i] = uint8_t(rng() & 0xFFu);

    const uint64_t p0Bytes = uint64_t(N) * G * L.p0Bytes;
    const uint64_t p1Bytes = uint64_t(N) * G * L.p1Bytes;
    const uint64_t metaBytes = uint64_t(N) * (G / L.metaGroups) * L.metaBytes;
    const uint64_t p1Off = p1Bytes ? alignUp16(p0Bytes) : 0;
    const uint64_t metaOff = metaBytes ? alignUp16(p1Bytes ? (p1Off + p1Bytes) : p0Bytes) : 0;
    const uint64_t total = metaBytes ? (metaOff + metaBytes) : (p1Bytes ? (p1Off + p1Bytes) : p0Bytes);

    std::vector<uint8_t> full(total, 0), split(total, 0);
    denseM2dPackTileRange(ty, src.data(), full.data(), p1Off, metaOff, K, N, rowStride, 0, N / 64);
    denseM2dPackTileRange(ty, src.data(), split.data(), p1Off, metaOff, K, N, rowStride, 0, 1);
    denseM2dPackTileRange(ty, src.data(), split.data(), p1Off, metaOff, K, N, rowStride, 1, N / 64);
    if (full != split) fail("denseM2dPackTileRange split != full", typeName(GgmlType(ty)));

    // Exact inverse unpack.
    std::vector<uint8_t> recon(N * rowStride, 0xDD);
    for (uint32_t pt = 0; pt < N / 64; ++pt) {
      for (uint32_t pr = 0; pr < 64; ++pr) {
        uint8_t *row = recon.data() + uint64_t(pt * 64 + pr) * rowStride;
        std::memset(row, 0, dataRow);
        if (ty == GGML_Q8_0) {
          for (uint32_t g = 0; g < G; ++g) {
            uint8_t *b = row + uint64_t(g) * 34;
            const uint64_t idx = (uint64_t(pt) * G + g) * 64 + pr;
            std::memcpy(b, full.data() + metaOff + idx * 2, 2);
            const uint8_t *in = full.data() + idx * 32;
            for (uint32_t c = 0; c < 4; ++c) {
              std::memcpy(b + 2 + 4 * c, in + 8 * c, 4);
              std::memcpy(b + 2 + 16 + 4 * c, in + 8 * c + 4, 4);
            }
          }
        } else if (ty == GGML_IQ4_XS) {
          for (uint32_t sb = 0; sb < S; ++sb) {
            uint8_t *b = row + uint64_t(sb) * 136;
            std::memcpy(b, full.data() + metaOff + ((uint64_t(pt) * S + sb) * 64 + pr) * 8, 8);
            for (uint32_t jg = 0; jg < 8; ++jg) {
              uint8_t *qs = b + 8 + 16 * jg;
              const uint8_t *in = full.data() + ((uint64_t(pt) * G + sb * 8 + jg) * 64 + pr) * 16;
              for (uint32_t c = 0; c < 4; ++c) {
                qs[4 * c + 0] = uint8_t((in[4 * c + 0] & 0xFu) | ((in[4 * c + 2] & 0xFu) << 4));
                qs[4 * c + 1] = uint8_t((in[4 * c + 0] >> 4) | ((in[4 * c + 2] >> 4) << 4));
                qs[4 * c + 2] = uint8_t((in[4 * c + 1] & 0xFu) | ((in[4 * c + 3] & 0xFu) << 4));
                qs[4 * c + 3] = uint8_t((in[4 * c + 1] >> 4) | ((in[4 * c + 3] >> 4) << 4));
              }
            }
          }
        } else if (ty == GGML_Q5_K) {
          for (uint32_t sb = 0; sb < S; ++sb) {
            uint8_t *b = row + uint64_t(sb) * 176;
            std::memcpy(b, full.data() + metaOff + ((uint64_t(pt) * S + sb) * 64 + pr) * 16, 16);
            uint8_t *qh = b + 16;
            for (uint32_t jg = 0; jg < 8; ++jg) {
              uint8_t *ql = b + 48 + 32 * (jg >> 1);
              const uint32_t hi = jg & 1u;
              const uint64_t gidx = (uint64_t(pt) * G + sb * 8 + jg) * 64 + pr;
              const auto *in0 = reinterpret_cast<const uint32_t *>(full.data() + gidx * 16);
              const uint8_t *in1 = full.data() + p1Off + gidx * 4;
              for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < 4; ++p) {
                  const uint32_t e0 = (p >= 2 ? 16u : 0u) + 4u * c + 2u * (p & 1u);
                  const uint32_t e1 = e0 + 1u;
                  const uint32_t l0 = (in0[c] >> (4u * p)) & 0xFu;
                  const uint32_t l1 = (in0[c] >> (16u + 4u * p)) & 0xFu;
                  ql[e0] |= uint8_t(l0 << (hi ? 4 : 0));
                  ql[e1] |= uint8_t(l1 << (hi ? 4 : 0));
                  const uint32_t h0 = (in1[c] >> (2u * p)) & 1u;
                  const uint32_t h1 = (in1[c] >> (2u * p + 1u)) & 1u;
                  qh[e0] |= uint8_t(h0 << jg);
                  qh[e1] |= uint8_t(h1 << jg);
                }
              }
            }
          }
        } else if (ty == GGML_Q6_K) {
          for (uint32_t sb = 0; sb < S; ++sb) {
            uint8_t *b = row + uint64_t(sb) * 210;
            const uint8_t *mdst = full.data() + metaOff + ((uint64_t(pt) * S + sb) * 64 + pr) * 20;
            if (mdst[18] != 0 || mdst[19] != 0) fail("Q6_K denseM2d padding bytes non-zero");
            std::memcpy(b + 192, mdst, 16);
            std::memcpy(b + 208, mdst + 16, 2);
            for (uint32_t jg = 0; jg < 8; ++jg) {
              const uint32_t n = jg >> 2, q = jg & 3u;
              uint8_t *ql = b + 64 * n + (q & 1u) * 32;
              uint8_t *qh = b + 128 + 32 * n;
              const uint32_t nib = q < 2 ? 0u : 4u;
              const uint32_t hshift = 2u * q;
              const uint64_t gidx = (uint64_t(pt) * G + sb * 8 + jg) * 64 + pr;
              const auto *in0 = reinterpret_cast<const uint32_t *>(full.data() + gidx * 16);
              const auto *in1 = reinterpret_cast<const uint16_t *>(full.data() + p1Off + gidx * 8);
              for (uint32_t c = 0; c < 4; ++c) {
                for (uint32_t p = 0; p < 4; ++p) {
                  const uint32_t e0 = (p >= 2 ? 16u : 0u) + 4u * c + 2u * (p & 1u);
                  const uint32_t e1 = e0 + 1u;
                  const uint32_t l0 = (in0[c] >> (4u * p)) & 0xFu;
                  const uint32_t l1 = (in0[c] >> (16u + 4u * p)) & 0xFu;
                  ql[e0] |= uint8_t(l0 << nib);
                  ql[e1] |= uint8_t(l1 << nib);
                  const uint32_t h0 = (in1[c] >> (4u * p)) & 3u;
                  const uint32_t h1 = (in1[c] >> (4u * p + 2u)) & 3u;
                  qh[e0] |= uint8_t(h0 << hshift);
                  qh[e1] |= uint8_t(h1 << hshift);
                }
              }
            }
          }
        } else if (ty == GGML_BF16) {
          for (uint32_t g = 0; g < G; ++g) {
            uint8_t *b = row + uint64_t(g) * 64;
            const uint8_t *in = full.data() + ((uint64_t(pt) * G + g) * 64 + pr) * 64;
            for (uint32_t c = 0; c < 4; ++c) {
              std::memcpy(b + 8 * c, in + 16 * c, 8);
              std::memcpy(b + 32 + 8 * c, in + 16 * c + 8, 8);
            }
          }
        }
      }
    }
    if (recon != src) fail("denseM2dPackTileRange round-trip mismatch", typeName(GgmlType(ty)));
  }
}

void testMoeNativePack(std::mt19937_64 &rng) {
  bool seen[32]{};
  for (uint32_t c = 0; c < 4; ++c)
    for (uint32_t k = 0; k < 8; ++k) {
      const uint32_t e = moeChunkElem(c, k);
      if (e >= 32 || seen[e]) fail("moeChunkElem not a bijection");
      seen[e] = true;
    }

  const GgmlType types[] = {GgmlType::IQ2_XS, GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ3_S,
                            GgmlType::Q5_K,   GgmlType::Q6_K,  GgmlType::IQ4_XS};
  for (GgmlType ty : types) {
    const bool routed = isMoeNativeType(ty);
    const bool shared = isMoeSharedType(ty);
    if (routed == shared) fail("moe type classification wrong", typeName(ty));
    const uint32_t K = 512, N = 128, E = routed ? 3u : 1u;
    const uint32_t G = K / 32, U = K / 256, tilesPerExp = N / 64;
    const BlockShape bs = blockShape(ty);
    const uint64_t rowBytes = uint64_t(K / bs.elements) * bs.bytes;
    const uint64_t expertBytes = rowBytes * N;
    std::vector<uint8_t> src(uint64_t(E) * expertBytes);
    fillRandomBytes(src, rng);

    Tensor t{};
    t.name = "test";
    t.type = ty;
    t.dims = routed ? std::vector<uint64_t>{K, N, E} : std::vector<uint64_t>{K, N};
    t.data = src.data();
    t.bytes = src.size();

    const MoePlaneSpec sp = moePlaneSpec(ty);
    std::vector<uint8_t> p0a(uint64_t(E) * N * G * sp.p0Bytes), p0b(p0a.size());
    std::vector<uint8_t> p1a(uint64_t(E) * N * G * sp.p1Bytes), p1b(p1a.size());
    std::vector<uint8_t> metaA(uint64_t(E) * N * U * sp.metaBytes), metaB(metaA.size());

    // Pass nullptr for p1 on IQ4_XS (p1Bytes == 0) to catch any null-pointer arithmetic under UBSan.
    uint8_t *p1PtrA = sp.p1Bytes ? p1a.data() : nullptr;
    uint8_t *p1PtrB = sp.p1Bytes ? p1b.data() : nullptr;
    repackMoeNativeRange(t, p0a.data(), p1PtrA, metaA.data(), 0, E);
    repackMoeNativeRange(t, p0b.data(), p1PtrB, metaB.data(), 0, 1);
    if (E > 1) repackMoeNativeRange(t, p0b.data(), p1PtrB, metaB.data(), 1, E);
    if (p0a != p0b || p1a != p1b || metaA != metaB)
      fail("repackMoeNativeRange split != full", typeName(ty));

    // Exact inverse unpack.
    std::vector<uint8_t> recon(src.size(), 0);
    for (uint32_t e = 0; e < E; ++e) {
      uint8_t *expDst = recon.data() + uint64_t(e) * expertBytes;
      for (uint32_t pt = 0; pt < tilesPerExp; ++pt) {
        const uint64_t tileIdx = uint64_t(e) * tilesPerExp + pt;
        const uint8_t *p0Tile = p0a.data() + tileIdx * G * 64ull * sp.p0Bytes;
        const uint8_t *p1Tile = sp.p1Bytes ? (p1a.data() + tileIdx * G * 64ull * sp.p1Bytes) : nullptr;
        const uint8_t *metaTile = metaA.data() + tileIdx * U * 64ull * sp.metaBytes;
        for (uint32_t lr = 0; lr < 64; ++lr) {
          uint8_t *row = expDst + uint64_t(pt * 64 + lr) * rowBytes;
          for (uint32_t u = 0; u < U; ++u) {
            const uint8_t *md = metaTile + (uint64_t(u) * 64 + lr) * sp.metaBytes;
            if (ty == GgmlType::IQ2_XS) {
              uint8_t *b = row + 74ull * u;
              std::memcpy(b, md, 2);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                std::memcpy(b + 2 + 8 * j, p0Tile + gr * 8, 8);
                b[66 + j] = p1Tile[gr];
              }
            } else if (ty == GgmlType::IQ2_S) {
              uint8_t *b = row + 82ull * u;
              std::memcpy(b, md, 2);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                const uint8_t *d0 = p0Tile + gr * 8;
                for (uint32_t l = 0; l < 4; ++l) {
                  b[2 + 4 * j + l] = d0[2 * l + 0];
                  b[34 + 4 * j + l] = d0[2 * l + 1];
                }
                b[66 + j] = p1Tile[gr * 2 + 0];
                b[74 + j] = p1Tile[gr * 2 + 1];
              }
            } else if (ty == GgmlType::IQ3_XXS) {
              uint8_t *b = row + 98ull * u;
              std::memcpy(b, md, 2);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                std::memcpy(b + 2 + 8 * j, p0Tile + gr * 8, 8);
                std::memcpy(b + 66 + 4 * j, p1Tile + gr * 4, 4);
              }
            } else if (ty == GgmlType::IQ3_S) {
              uint8_t *b = row + 110ull * u;
              std::memcpy(b, md, 2);
              std::memcpy(b + 106, md + 2, 4);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                const uint8_t *d0 = p0Tile + gr * 12;
                std::memcpy(b + 2 + 8 * j, d0, 8);
                std::memcpy(b + 74 + 4 * j, d0 + 8, 4);
                b[66 + j] = p1Tile[gr];
              }
            } else if (ty == GgmlType::Q5_K) {
              uint8_t *b = row + 176ull * u;
              std::memcpy(b, md, 16);
              uint8_t *qh = b + 16;
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                uint8_t *qs = b + 48 + (j >> 1) * 32;
                const uint32_t nibShift = 4u * (j & 1u);
                const auto *w0 = reinterpret_cast<const uint32_t *>(p0Tile + gr * 16);
                const uint8_t *w1 = p1Tile + gr * 4;
                for (uint32_t c = 0; c < 4; ++c) {
                  for (uint32_t p = 0; p < 4; ++p) {
                    const uint32_t e0 = moeChunkElem(c, 2 * p), e1 = moeChunkElem(c, 2 * p + 1);
                    qs[e0] |= uint8_t(((w0[c] >> (4 * p)) & 0xFu) << nibShift);
                    qs[e1] |= uint8_t(((w0[c] >> (16 + 4 * p)) & 0xFu) << nibShift);
                    qh[e0] |= uint8_t(((w1[c] >> (2 * p)) & 1u) << j);
                    qh[e1] |= uint8_t(((w1[c] >> (2 * p + 1)) & 1u) << j);
                  }
                }
              }
            } else if (ty == GgmlType::Q6_K) {
              uint8_t *b = row + 210ull * u;
              if (md[18] != 0 || md[19] != 0) fail("Q6_K moe_pack padding bytes non-zero");
              std::memcpy(b + 192, md, 16);
              b[208] = md[16];
              b[209] = md[17];
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                const uint32_t hb = j >> 2, qtr = j & 3u;
                uint8_t *ql = b + 64 * hb + 32 * (qtr & 1u);
                uint8_t *qh = b + 128 + 32 * hb;
                const uint32_t lShift = 4u * (qtr >> 1), hShift = 2u * qtr;
                const auto *w0 = reinterpret_cast<const uint32_t *>(p0Tile + gr * 16);
                const auto *w1 = reinterpret_cast<const uint16_t *>(p1Tile + gr * 8);
                for (uint32_t c = 0; c < 4; ++c) {
                  for (uint32_t p = 0; p < 4; ++p) {
                    const uint32_t e0 = moeChunkElem(c, 2 * p), e1 = moeChunkElem(c, 2 * p + 1);
                    ql[e0] |= uint8_t(((w0[c] >> (4 * p)) & 0xFu) << lShift);
                    ql[e1] |= uint8_t(((w0[c] >> (16 + 4 * p)) & 0xFu) << lShift);
                    qh[e0] |= uint8_t(((w1[c] >> (4 * p)) & 3u) << hShift);
                    qh[e1] |= uint8_t(((w1[c] >> (4 * p + 2)) & 3u) << hShift);
                  }
                }
              }
            } else { // IQ4_XS
              uint8_t *b = row + 136ull * u;
              std::memcpy(b, md, 8);
              for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t gr = uint64_t(u * 8 + j) * 64 + lr;
                uint8_t *qs = b + 8 + 16 * j;
                const uint8_t *w0 = p0Tile + gr * 16;
                auto putIdx = [qs](uint32_t e, uint8_t v) {
                  if (e < 16u) qs[e] |= uint8_t(v & 0xFu);
                  else qs[e - 16u] |= uint8_t((v & 0xFu) << 4);
                };
                for (uint32_t c = 0; c < 4; ++c)
                  for (uint32_t p = 0; p < 4; ++p) {
                    putIdx(moeChunkElem(c, 2 * p), w0[4 * c + p] & 0xFu);
                    putIdx(moeChunkElem(c, 2 * p + 1), w0[4 * c + p] >> 4);
                  }
              }
            }
          }
        }
      }
    }
    if (recon != src) fail("repackMoeNativeRange round-trip mismatch", typeName(ty));
  }
}

} // namespace

int main() {
  std::mt19937_64 rng(0xcafebabe01234567ull);
  testFloatConversions();
  testQ8KnownBlock();
  testDequantAllTypes();
  testPackHcInjectQ8(rng);
  testDenseM2dPack(rng);
  testMoeNativePack(rng);
  std::printf("dequant_prop_test: %d failures\n", gFailures);
  return gFailures != 0;
}
