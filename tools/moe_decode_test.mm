// Direct unit test for kernels/iq_entry.h's routed IQ half4 decoders
// (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), shared by moe_m2d.metal and prefill_moe.metal.
//
// Verifies both:
//   1. Exact equality with half(half(s) * signedGrid) for first and last experts.
//   2. NaN-safe agreement with CPU dequantizeRow within FP16 rounding bounds.
//
// Usage: moe_decode_test GGUF METALLIB
#include "../src/dequant.hpp"
#include "../src/gguf.hpp"
#include "../src/gpu.hpp"
#include "../src/moe_pack.hpp"
#include "../src/quant_tables.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4e;

namespace {

uint16_t rd16(const uint8_t *p) { return uint16_t(p[0] | (p[1] << 8)); }
uint8_t iqGridByte(uint64_t entry, int j) { return uint8_t(entry >> (8 * j)); }
uint8_t iqSigns7(uint32_t i) { return uint8_t(i | ((__builtin_popcount(i) & 1) << 7)); }

float scaleHalfFirst(float s, uint8_t g, bool neg) {
  const _Float16 sh = _Float16(s);
  const _Float16 gh = neg ? -_Float16(g) : _Float16(g);
  return float(_Float16(gh * sh));
}

void dequantizeRowHalfScaleFirst(const Tensor &t, uint64_t row, float *out) {
  const uint64_t K = t.dims[0];
  const uint64_t blocks = K / 256;
  const uint8_t *src = t.data + row * t.rowBytes();
  for (uint64_t u = 0; u < blocks; ++u) {
    if (t.type == GgmlType::IQ2_XS) {
      const uint8_t *b = src + 74ull * u;
      const float d = halfToFloat(rd16(b));
      const uint8_t *qs = b + 2, *scales = b + 66;
      for (int ib = 0; ib < 8; ++ib) {
        const float db[2] = {d * float(1u + 2u * (scales[ib] & 0xFu)) * 0.125f,
                             d * float(1u + 2u * (scales[ib] >> 4)) * 0.125f};
        for (int l = 0; l < 4; ++l) {
          const uint16_t q = rd16(qs + 2 * (4 * ib + l));
          const uint64_t grid = kIQ2XSGrid[q & 511];
          const uint8_t sg = iqSigns7(q >> 9);
          for (int j = 0; j < 8; ++j) out[j] = scaleHalfFirst(db[l / 2], iqGridByte(grid, j), (sg & (1 << j)) != 0);
          out += 8;
        }
      }
    } else if (t.type == GgmlType::IQ2_S) {
      const uint8_t *b = src + 82ull * u;
      const float d = halfToFloat(rd16(b));
      const uint8_t *qs = b + 2, *signs = b + 34, *qh = b + 66, *scales = b + 74;
      for (int ib = 0; ib < 8; ++ib) {
        const float db[2] = {d * float(1u + 2u * (scales[ib] & 0xFu)) * 0.125f,
                             d * float(1u + 2u * (scales[ib] >> 4)) * 0.125f};
        for (int l = 0; l < 4; ++l) {
          const uint64_t grid = kIQ2SGrid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
          for (int j = 0; j < 8; ++j)
            out[j] = scaleHalfFirst(db[l / 2], iqGridByte(grid, j), (signs[l] & (1 << j)) != 0);
          out += 8;
        }
        qs += 4;
        signs += 4;
      }
    } else if (t.type == GgmlType::IQ3_XXS) {
      const uint8_t *b = src + 98ull * u;
      const float d = halfToFloat(rd16(b));
      const uint8_t *qs = b + 2, *ss = b + 66;
      for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux;
        std::memcpy(&aux, ss + 4 * ib, 4);
        const float db = d * float(1u + 2u * (aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint8_t sg = iqSigns7((aux >> (7 * l)) & 127);
          const uint32_t g1 = kIQ3XXSGrid[qs[2 * l]], g2 = kIQ3XXSGrid[qs[2 * l + 1]];
          for (int j = 0; j < 4; ++j) {
            out[j] = scaleHalfFirst(db, iqGridByte(g1, j), (sg & (1 << j)) != 0);
            out[j + 4] = scaleHalfFirst(db, iqGridByte(g2, j), (sg & (1 << (j + 4))) != 0);
          }
          out += 8;
        }
        qs += 8;
      }
    } else if (t.type == GgmlType::IQ3_S) {
      const uint8_t *b = src + 110ull * u;
      const float d = halfToFloat(rd16(b));
      const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
      for (int ib = 0; ib < 8; ib += 2) {
        const float dbs[2] = {d * float(1u + 2u * (scales[ib / 2] & 0xFu)),
                              d * float(1u + 2u * (scales[ib / 2] >> 4))};
        for (int hIdx = 0; hIdx < 2; ++hIdx) {
          const float db = dbs[hIdx];
          const uint8_t h = qh[hIdx];
          for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = kIQ3SGrid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)];
            const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)];
            for (int j = 0; j < 4; ++j) {
              out[j] = scaleHalfFirst(db, iqGridByte(g1, j), (signs[l] & (1 << j)) != 0);
              out[j + 4] = scaleHalfFirst(db, iqGridByte(g2, j), (signs[l] & (1 << (j + 4))) != 0);
            }
            out += 8;
          }
          qs += 8;
          signs += 4;
        }
        qh += 2;
      }
    } else {
      throw std::runtime_error("unexpected IQ type in moe_decode_test");
    }
  }
}

int checkType(Gpu &gpu, const GgufModel &model, GgmlType ty, const char *label) {
  const Tensor *found = nullptr;
  for (uint32_t L = 0; L < 40 && !found; ++L) {
    for (const char *suffix : {".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight"}) {
      const std::string name = "blk." + std::to_string(L) + suffix;
      const Tensor &t = model.tensor(name);
      if (t.type == ty) {
        found = &t;
        break;
      }
    }
  }
  if (!found) {
    std::printf("%-8s: FAIL (no tensor in GGUF)\n", label);
    return 1;
  }
  const uint32_t K = uint32_t(found->dims[0]), N = uint32_t(found->dims[1]);
  const uint32_t E = found->dims.size() >= 3 ? uint32_t(found->dims[2]) : 1u;
  const uint32_t testExperts[2] = {0u, E > 1u ? E - 1u : 0u};
  const uint32_t nSlots = E > 1u ? 2u : 1u;

  const MoePlaneSpec sp = moePlaneSpec(ty);
  const uint64_t G = K / 32, U = K / 256;
  const uint64_t expP0 = uint64_t(N) * G * sp.p0Bytes;
  const uint64_t expP1 = sp.p1Bytes ? uint64_t(N) * G * sp.p1Bytes : 16;
  const uint64_t expMeta = uint64_t(N) * U * sp.metaBytes;
  MoeNativePlanes planes;
  planes.type = uint32_t(ty);
  planes.K = K;
  planes.N = N;
  planes.p0 = gpu.alloc(expP0 * nSlots, "moe-dec-p0");
  planes.p1 = gpu.alloc(expP1 * nSlots, "moe-dec-p1");
  planes.meta = gpu.alloc(expMeta * nSlots, "moe-dec-meta");
  for (uint32_t s = 0; s < nSlots; ++s) {
    Tensor single = *found;
    if (single.dims.size() >= 3) single.dims[2] = 1;
    single.data = found->data + uint64_t(testExperts[s]) * found->rowBytes() * N;
    repackMoeNativeRange(single, planes.p0.host + s * expP0, sp.p1Bytes ? planes.p1.host + s * expP1 : nullptr,
                         planes.meta.host + s * expMeta, 0, 1);
  }

  BufView out = gpu.alloc(uint64_t(N) * K * sizeof(_Float16), "moe-dec-out");
  const std::string kernel = "moe_m2d_decode_probe_" + std::to_string(uint32_t(ty));
  std::vector<float> refExact(size_t(N) * K), refF32(size_t(N) * K);

  uint64_t badExact = 0, badRef = 0;
  double maxAbs = 0.0, maxRel = 0.0;
  for (uint32_t s = 0; s < nSlots; ++s) {
    const uint32_t expIdx = testExperts[s];
    const uint32_t dims[4] = {N, K, s, 0u};
    id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:gpu.pipeline(kernel)];
    [ce setTexture:gpu.grids() atIndex:0];
    [ce setBuffer:planes.p0.buffer offset:planes.p0.offset atIndex:0];
    [ce setBuffer:planes.p1.buffer offset:planes.p1.offset atIndex:1];
    [ce setBuffer:planes.meta.buffer offset:planes.meta.offset atIndex:2];
    [ce setBuffer:out.buffer offset:out.offset atIndex:3];
    [ce setBytes:dims length:sizeof(dims) atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake(K / 256, N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    throwIfFailed(cb);

    const _Float16 *gotH = reinterpret_cast<const _Float16 *>(out.host);
    for (uint32_t r = 0; r < N; ++r) {
      const uint64_t row = uint64_t(expIdx) * N + r;
      dequantizeRowHalfScaleFirst(*found, row, refExact.data() + size_t(r) * K);
      dequantizeRow(*found, row, refF32.data() + size_t(r) * K);
    }

    for (size_t i = 0; i < refExact.size(); ++i) {
      const float g = float(gotH[i]);
      if (!std::isfinite(g) || !(g == refExact[i])) ++badExact;
      // NaN-safe check against FP32 dequantizeRow rounded to half (allows up to ~2 FP16 eps).
      const float refH = float(_Float16(refF32[i]));
      const float d = std::fabs(g - refH);
      if (std::isnan(d) || d > maxAbs) maxAbs = d;
      if (std::fabs(refH) > 1e-6f) {
        const double rel = double(d) / double(std::fabs(refH));
        if (std::isnan(rel) || rel > maxRel) maxRel = rel;
        if (!(rel <= 2e-3)) ++badRef;
      } else if (!(d <= 1e-5f)) {
        ++badRef;
      }
    }
  }
  const bool ok = badExact == 0 && badRef == 0;
  std::printf("%-8s (%s, experts=[%u,%u], K=%u N=%u, %zu vals): maxAbs=%.3e maxRel=%.3e badExact=%llu badRef=%llu  %s\n",
              label, found->name.c_str(), testExperts[0], testExperts[nSlots - 1], K, N,
              refExact.size() * nSlots, maxAbs, maxRel,
              static_cast<unsigned long long>(badExact), static_cast<unsigned long long>(badRef),
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: moe_decode_test GGUF METALLIB\n");
    return 2;
  }
  try {
    GgufModel model(argv[1]);
    Gpu gpu(argv[2]);
    int fails = 0;
    fails += checkType(gpu, model, GgmlType::IQ2_XS, "IQ2_XS");
    fails += checkType(gpu, model, GgmlType::IQ2_S, "IQ2_S");
    fails += checkType(gpu, model, GgmlType::IQ3_XXS, "IQ3_XXS");
    fails += checkType(gpu, model, GgmlType::IQ3_S, "IQ3_S");
    return fails ? 1 : 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "moe_decode_test: %s\n", e.what());
    return 1;
  }
}
