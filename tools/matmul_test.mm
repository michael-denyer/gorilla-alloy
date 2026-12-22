// GPU matmul against the CPU dequantization, one tensor per type, B = 1 and 3.
#include "../src/dequant.hpp"
#include "../src/gpu.hpp"
#include "../src/kernel_args.h"
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>
using namespace q4e;
int main(int argc, char **argv) {
  GgufModel model(argv[1]);
  Gpu gpu(argv[2]);
  std::vector<BufView> files;
  for (auto &f : model.files) files.push_back(gpu.wrap(f.base, f.size));
  std::map<GgmlType, const Tensor *> pick;
  for (auto &[n, t] : model.tensors)
    if (t.dims.size() >= 2 && t.dims[0] >= 128 && !pick.count(t.type) && t.type != GgmlType::F16) pick[t.type] = &t;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  int bad = 0;
  for (auto &[type, t] : pick) {
    const uint32_t K = uint32_t(t->dims[0]);
    const uint32_t N = uint32_t(std::min<uint64_t>(t->dims[1], 700));
    for (uint32_t B : {1u, 3u}) {
      const uint32_t Bk = B == 1 ? 1 : 4;
      BufView x = gpu.alloc(sizeof(float) * K * B), y = gpu.alloc(sizeof(float) * N * B);
      float *xs = (float *)x.host;
      for (uint32_t i = 0; i < K * B; ++i) xs[i] = nd(rng);
      MatmulArgs a{};
      a.K = K; a.N = N; a.rowBytes = t->rowBytes(); a.batch = B; a.xStride = K; a.yStride = N;
      std::string name = "matmul_" + std::to_string(uint32_t(type)) + "_" + std::to_string(Bk);
      id<MTLComputePipelineState> ps = gpu.pipeline(name);
      id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:ps];
      [enc setBuffer:files[t->file].buffer offset:t->offset atIndex:0];
      [enc setBuffer:x.buffer offset:0 atIndex:1];
      [enc setBuffer:y.buffer offset:0 atIndex:2];
      [enc setBytes:&a length:sizeof a atIndex:3];
      const uint32_t L = std::min(32u, K / 32), G = 32 / L, rowsPerSimd = 4 * G, simds = 4;
      const uint32_t tgs = (N + rowsPerSimd * simds - 1) / (rowsPerSimd * simds);
      [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * simds, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      std::vector<float> w(K);
      double maxRel = 0;
      for (uint32_t n = 0; n < N; ++n) {
        dequantizeRow(*t, n, w.data());
        for (uint32_t b = 0; b < B; ++b) {
          double s = 0, mag = 0;
          for (uint32_t k = 0; k < K; ++k) s += double(w[k]) * xs[b * K + k], mag += std::fabs(double(w[k]) * xs[b * K + k]);
          const double got = ((float *)y.host)[b * N + n];
          const double rel = std::fabs(got - s) / (mag + 1e-30);
          maxRel = std::isnan(rel) ? INFINITY : std::max(maxRel, rel);
        }
      }
      const bool ok = maxRel < 1e-5;
      bad += !ok;
      std::printf("%-8s %-36s K=%u N=%u B=%u max |err|/sum|terms| = %.2e %s\n", typeName(type), t->name.c_str(), K, N, B,
                  maxRel, ok ? "ok" : "FAIL");
    }
  }
  return bad;
}
