// Direct unit test for kernels/moe_m2d.metal's routed IQ half4 decoders
// (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) against CPU dequantizeRow on real GGUF experts.
//
// Usage: moe_decode_test GGUF METALLIB
#include "../src/dequant.hpp"
#include "../src/encoder.hpp"
#include "../src/gguf.hpp"
#include "../src/gpu.hpp"
#include "../src/moe_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4e;

namespace {

int checkType(Gpu &gpu, const GgufModel &model, GgmlType ty, const char *label) {
  // Find a routed expert tensor of this exact type.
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
    std::printf("%-8s: SKIP (no tensor in GGUF)\n", label);
    return 0;
  }
  const uint32_t K = uint32_t(found->dims[0]), N = uint32_t(found->dims[1]);
  const MoePlaneSpec sp = moePlaneSpec(ty);
  const uint64_t G = K / 32, U = K / 256;
  MoeNativePlanes planes;
  planes.type = uint32_t(ty);
  planes.K = K;
  planes.N = N;
  planes.p0 = gpu.alloc(uint64_t(N) * G * sp.p0Bytes, "moe-dec-p0");
  planes.p1 = gpu.alloc(sp.p1Bytes ? uint64_t(N) * G * sp.p1Bytes : 16, "moe-dec-p1");
  planes.meta = gpu.alloc(uint64_t(N) * U * sp.metaBytes, "moe-dec-meta");
  repackMoeNativeRange(*found, planes, 0, 1);

  BufView out = gpu.alloc(uint64_t(N) * K * sizeof(float), "moe-dec-out");
  const uint32_t dims[4] = {N, K, 0u, 0u};
  const std::string kernel = "moe_m2d_decode_probe_" + std::to_string(uint32_t(ty));
  id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
  id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
  [ce setComputePipelineState:gpu.pipeline(kernel)];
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

  const float *got = reinterpret_cast<const float *>(out.host);
  std::vector<float> ref(size_t(N) * K);
  for (uint32_t r = 0; r < N; ++r) dequantizeRow(*found, r, ref.data() + size_t(r) * K);

  uint64_t nDiffHalf = 0;
  double maxAbs = 0.0, maxRel = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    // Expected half-rounded value from float reference (allows <= 1 half ULP from half(s) * g).
    const float refH = float(_Float16(ref[i]));
    const float d = std::fabs(got[i] - refH);
    if (d > maxAbs) maxAbs = d;
    if (std::fabs(refH) > 1e-6f) {
      const double rel = double(d) / double(std::fabs(refH));
      if (rel > maxRel) maxRel = rel;
      // 2 * FP16 eps (~9.77e-4) bounds half(s) * g vs half(s * g).
      if (rel > 2e-3) ++nDiffHalf;
    } else if (d > 1e-5f) {
      ++nDiffHalf;
    }
  }
  const bool ok = nDiffHalf == 0;
  std::printf("%-8s (%s, K=%u N=%u, %zu vals): maxAbs=%.3e maxRel=%.3e bad=%llu  %s\n", label, found->name.c_str(), K,
              N, ref.size(), maxAbs, maxRel, static_cast<unsigned long long>(nDiffHalf), ok ? "PASS" : "FAIL");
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
