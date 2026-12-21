// GPU time of one weight's matmul over every layer that has it, at batch
// sizes 1 to 16, for the per-vector kernels (matmul_TYPE_B) and the matrix
// kernels (mma_TYPE_TILES). Prints DRAM GB/s and GMAC/s, the matrix kernel's
// largest difference from the per-vector one, and whether a vector's result
// has the same bits in every column of a 16-vector batch as alone.
// matmul_bench GGUF METALLIB NAME [ROUNDS]
// NAME is a tensor name or its part after a '.' ("ffn_up_shexp.weight" for
// every block's), or one of the probes dispatch, peak, decode, grouped:TENSOR
// and decodediff:TYPE.
#include "../src/gguf.hpp"
#include "../src/gpu.hpp"
#include "../src/kernel_args.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

using namespace q4e;

namespace {

// Commits cb, waits for it and returns its GPU seconds; throws on a GPU error.
double commitChecked(id<MTLCommandBuffer> cb) {
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
  return cb.GPUEndTime - cb.GPUStartTime;
}

// The middle of `times` sorted (the upper of the two for an even count).
double middle(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

struct Bench {
  Gpu &gpu;
  std::vector<BufView> &files;
  std::vector<const Tensor *> tensors;
  BufView x, y;

  // One pass: every tensor's matmul in one command buffer; returns its GPU seconds.
  double pass(const std::string &kernel, uint32_t batch, bool matrix) {
    id<MTLComputePipelineState> ps = gpu.pipeline(kernel);
    id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    for (const Tensor *t : tensors) {
      const uint32_t K = uint32_t(t->dims[0]), N = uint32_t(t->dims[1]);
      MatmulArgs a{};
      a.K = K;
      a.N = N;
      a.rowBytes = t->rowBytes();
      a.batch = batch;
      a.xStride = K;
      a.yStride = N;
      [enc setBuffer:files[t->file].buffer offset:t->offset atIndex:0];
      [enc setBuffer:x.buffer offset:x.offset atIndex:1];
      [enc setBuffer:y.buffer offset:y.offset atIndex:2];
      [enc setBytes:&a length:sizeof a atIndex:3];
      if (matrix) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        const uint32_t L = std::min(32u, K / 32), G = 32 / L, perGroup = 4 * G * 4;
        [enc dispatchThreadgroups:MTLSizeMake((N + perGroup - 1) / perGroup, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [enc endEncoding];
    return commitChecked(cb);
  }

  double median(const std::string &kernel, uint32_t batch, bool matrix, int rounds) {
    pass(kernel, batch, matrix);
    std::vector<double> t;
    for (int i = 0; i < rounds; ++i) t.push_back(pass(kernel, batch, matrix));
    return middle(t);
  }

  // The last tensor's outputs for `batch` vectors.
  std::vector<float> lastY(uint32_t batch) const {
    const uint32_t N = uint32_t(tensors.back()->dims[1]);
    const float *p = reinterpret_cast<const float *>(y.host);
    return std::vector<float>(p, p + size_t(batch) * N);
  }
};

float bfRound(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t batchKernel(uint32_t rows) {
  for (uint32_t b : {1u, 2u, 4u, 8u, 16u})
    if (rows <= b) return b;
  throw std::runtime_error("batch above 16");
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: matmul_bench GGUF METALLIB NAME [ROUNDS]\n");
    return 2;
  }
  try {
    const std::string name = argv[3];
    const int rounds = argc > 4 ? std::atoi(argv[4]) : 5;
    Gpu gpu(argv[2]);
    if (name == "dispatch") { // the cost of a dispatch: 1000 one-threadgroup dispatches, serial and concurrent
      BufView buf = gpu.alloc(sizeof(float) * 256);
      for (int concurrent = 0; concurrent < 3; ++concurrent) { // 2: concurrent with a barrier after each
        std::vector<double> times;
        for (int r = 0; r < 7; ++r) {
          id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
          id<MTLComputeCommandEncoder> enc =
              concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
          [enc setComputePipelineState:gpu.pipeline("hc_low")];
          [enc setBuffer:buf.buffer offset:buf.offset atIndex:0];
          for (int i = 0; i < 1000; ++i) {
            [enc dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (concurrent == 2) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (r >= 2) times.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        std::printf("%s: %.2f us a dispatch\n",
                    concurrent == 0 ? "serial encoder" : concurrent == 1 ? "concurrent encoder" : "concurrent, barrier each",
                    1e3 * middle(times));
      }
      return 0;
    }
    if (name == "peak") { // the matrix unit's and plain FMA's peak rates
      const uint32_t groups = 2560, iters = 4096;
      BufView out = gpu.alloc(sizeof(float) * groups * 4 * 256);
      for (const char *kernel : {"mma_peak", "fma_peak"}) {
        const bool matrix = kernel[0] == 'm';
        std::vector<double> times;
        for (int r = 0; r < 7; ++r) {
          id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:gpu.pipeline(kernel)];
          [enc setBuffer:out.buffer offset:out.offset atIndex:0];
          [enc setBytes:&iters length:sizeof iters atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (r >= 2) times.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        const double t = middle(times);
        const double macs = matrix ? double(groups) * 4 * iters * 4 * 512 : double(groups) * 128 * iters * 8;
        std::printf("%s: %.3f ms, %.2f TMAC/s\n", kernel, 1e3 * t, macs / t / 1e12);
      }
      return 0;
    }
    GgufModel model(argv[1]);
    std::vector<BufView> files;
    for (auto &f : model.files) files.push_back(gpu.wrap(f.base, f.size));

    if (name.rfind("grouped:", 0) == 0) { // grouped:TENSOR, mma_grouped's slot results against each slot alone
      const std::string tensorName = name.substr(8);
      const Tensor &t = model.tensors.at(tensorName);
      const uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]), expert = 5, kSlots = 16;
      MatmulArgs a{};
      a.K = K;
      a.N = N;
      a.rowBytes = t.rowBytes();
      a.expertBytes = a.rowBytes * N;
      a.xStride = K;
      a.yStride = N;
      a.xPerSlot = 1;
      a.slotsPerX = 1;
      a.round = 1;
      BufView x = gpu.alloc(sizeof(float) * kSlots * K), y = gpu.alloc(sizeof(float) * kSlots * N);
      BufView groups = gpu.alloc(sizeof(uint32_t) * (kGroupActive + 1 + 256));
      std::mt19937 rng(5);
      std::normal_distribution<float> nd;
      float *xs = reinterpret_cast<float *>(x.host);
      for (uint32_t i = 0; i < kSlots * K; ++i) xs[i] = bfRound(nd(rng));
      auto *g = reinterpret_cast<uint32_t *>(groups.host);
      const float *ys = reinterpret_cast<const float *>(y.host);
      // One dispatch with the given slots on `expert`.
      auto run = [&](const std::vector<uint32_t> &slots) {
        std::fill(g, g + kGroupActive + 1 + 256, 0u);
        for (uint32_t e = expert + 1; e <= 256; ++e) g[e] = uint32_t(slots.size());
        std::copy(slots.begin(), slots.end(), g + 257);
        g[kGroupActive] = 1;
        g[kGroupActive + 1] = expert;
        std::fill(reinterpret_cast<float *>(y.host), reinterpret_cast<float *>(y.host) + kSlots * N, NAN);
        id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:gpu.pipeline("mma_grouped_" + std::to_string(uint32_t(t.type)))];
        [enc setBuffer:files[t.file].buffer offset:t.offset atIndex:0];
        [enc setBuffer:x.buffer offset:x.offset atIndex:1];
        [enc setBuffer:y.buffer offset:y.offset atIndex:2];
        [enc setBytes:&a length:sizeof a atIndex:3];
        [enc setBuffer:groups.buffer offset:groups.offset atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        commitChecked(cb);
      };
      std::vector<std::vector<float>> alone(kSlots);
      for (uint32_t s = 0; s < kSlots; ++s) {
        run({s});
        alone[s].assign(ys + size_t(s) * N, ys + size_t(s + 1) * N);
        if (std::any_of(alone[s].begin(), alone[s].end(), [](float v) { return std::isnan(v); }))
          throw std::runtime_error("slot " + std::to_string(s) + " alone was not written");
      }
      if (alone[0] == alone[1]) throw std::runtime_error("different inputs gave the same output");
      uint32_t bad = 0;
      for (uint32_t n = 1; n <= kSlots; ++n) {
        std::vector<uint32_t> slots(n);
        for (uint32_t i = 0; i < n; ++i) slots[i] = (i * 7 + n) % kSlots; // scattered, in a different order each n
        run(slots);
        uint32_t differ = 0;
        for (const uint32_t s : slots) differ += std::memcmp(ys + size_t(s) * N, alone[s].data(), sizeof(float) * N) != 0;
        if (differ) std::printf("%u slots: %u differ from the slot alone\n", n, differ);
        bad += differ;
      }
      std::printf("%s (type %u, K %u, N %u), expert %u, 1 to %u slots: %s\n", tensorName.c_str(), uint32_t(t.type), K, N,
                  expert, kSlots, bad ? "slot results differ" : "every slot has the same bits as alone");
      return bad ? 1 : 0;
    }
    if (name.rfind("decodediff:", 0) == 0) { // quant.h's decode32 against probe.metal's byte decoder, every value
      const uint32_t type = uint32_t(std::stoul(name.substr(11)));
      BufView count = gpu.alloc(sizeof(uint32_t));
      *reinterpret_cast<uint32_t *>(count.host) = 0;
      uint64_t values = 0;
      size_t tensors = 0;
      id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:gpu.pipeline("decode_diff_" + std::to_string(type))];
      for (auto &[n, t] : model.tensors) {
        if (uint32_t(t.type) != type) continue;
        MatmulArgs a{};
        a.K = uint32_t(t.dims[0]);
        a.N = uint32_t(t.elements() / t.dims[0]);
        a.rowBytes = t.rowBytes();
        [enc setBuffer:files[t.file].buffer offset:t.offset atIndex:0];
        [enc setBuffer:count.buffer offset:count.offset atIndex:1];
        [enc setBytes:&a length:sizeof a atIndex:2];
        [enc dispatchThreads:MTLSizeMake(uint64_t(a.N) * (a.K / 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        values += t.elements();
        ++tensors;
      }
      [enc endEncoding];
      commitChecked(cb);
      const uint32_t differ = *reinterpret_cast<const uint32_t *>(count.host);
      std::printf("type %u: %zu tensors, %llu values, %u differ from the byte decoder\n", type, tensors,
                  (unsigned long long)values, differ);
      return tensors && !differ ? 0 : 1;
    }
    if (name == "decode") { // mma's weight decode alone, over every weight tensor, by type
      std::map<GgmlType, std::vector<const Tensor *>> byType;
      for (auto &[n, t] : model.tensors)
        if (t.dims.size() >= 2 && t.dims[0] % 128 == 0) byType[t.type].push_back(&t);
      uint64_t sinkBytes = 0; // a float a lane: 4 per row
      for (auto &[type, tensors] : byType)
        for (const Tensor *t : tensors) sinkBytes = std::max(sinkBytes, (t->elements() / t->dims[0] + 31) * 4 * sizeof(float));
      BufView out = gpu.alloc(sinkBytes);
      std::printf("%5s %8s %9s %9s %7s\n", "type", "tensors", "MB", "ms", "GB/s");
      double allBytes = 0, allSeconds = 0;
      for (auto &[type, tensors] : byType) {
        const std::string kernel = "decode_probe_" + std::to_string(uint32_t(type));
        uint64_t bytes = 0;
        for (const Tensor *t : tensors) bytes += t->rowBytes() * (t->elements() / t->dims[0]);
        std::vector<double> times;
        for (int r = 0; r < rounds + 2; ++r) {
          id<MTLCommandBuffer> cb = [gpu.queue() commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:gpu.pipeline(kernel)];
          for (const Tensor *t : tensors) {
            MatmulArgs a{};
            a.K = uint32_t(t->dims[0]);
            a.N = uint32_t(t->elements() / t->dims[0]);
            a.rowBytes = t->rowBytes();
            if (uint64_t(a.N) * 4 * sizeof(float) > sinkBytes) throw std::runtime_error("decode probe sink too small");
            [enc setBuffer:files[t->file].buffer offset:t->offset atIndex:0];
            [enc setBuffer:out.buffer offset:out.offset atIndex:1];
            [enc setBytes:&a length:sizeof a atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((a.N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [enc endEncoding];
          const double seconds = commitChecked(cb);
          if (r >= 2) times.push_back(seconds);
        }
        const double t = middle(times);
        allBytes += bytes;
        allSeconds += t;
        std::printf("%5u %8zu %9.1f %9.3f %7.0f\n", uint32_t(type), tensors.size(), bytes / 1e6, 1e3 * t, bytes / t / 1e9);
      }
      std::printf("%5s %8s %9.1f %9.3f %7.0f\n", "all", "", allBytes / 1e6, 1e3 * allSeconds, allBytes / allSeconds / 1e9);
      return 0;
    }

    std::map<GgmlType, std::vector<const Tensor *>> byType;
    for (auto &[n, t] : model.tensors) {
      const bool match = n == name || (n.size() > name.size() && n.compare(n.size() - name.size(), name.size(), name) == 0 &&
                                       n[n.size() - name.size() - 1] == '.');
      if (match && t.dims.size() == 2) byType[t.type].push_back(&t);
    }
    if (byType.empty()) throw std::runtime_error("no 2-D tensor named " + name);

    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    for (auto &[type, tensors] : byType) {
      uint64_t bytes = 0, weights = 0, maxK = 0, maxN = 0;
      for (const Tensor *t : tensors) {
        bytes += t->rowBytes() * t->dims[1];
        weights += t->dims[0] * t->dims[1];
        maxK = std::max<uint64_t>(maxK, t->dims[0]);
        maxN = std::max<uint64_t>(maxN, t->dims[1]);
      }
      Bench b{gpu, files, tensors, gpu.alloc(sizeof(float) * 16 * maxK), gpu.alloc(sizeof(float) * 16 * maxN)};
      float *xs = reinterpret_cast<float *>(b.x.host);
      for (uint64_t i = 0; i < 16 * maxK; ++i) xs[i] = bfRound(nd(rng)); // the engine's X are bf16 values
      std::printf("\n%s, type %u: %zu tensors, %.1f MB, K %u, N %u\n", name.c_str(), uint32_t(type), tensors.size(),
                  bytes / 1e6, uint32_t(tensors[0]->dims[0]), uint32_t(tensors[0]->dims[1]));
      const std::string tn = std::to_string(uint32_t(type));
      for (int i = 0; i < 30; ++i) b.pass("matmul_" + tn + "_1", 1, false); // clocks up
      std::printf("%5s %22s %22s %10s\n", "batch", "per-vector ms GB/s GMAC/s", "matrix ms GB/s GMAC/s", "max diff");
      for (uint32_t batch : {1u, 2u, 4u, 8u, 11u, 16u}) {
        const double tv = b.median("matmul_" + tn + "_" + std::to_string(batchKernel(batch)), batch, false, rounds);
        const std::vector<float> yv = b.lastY(batch);
        const double tm = b.median("mma_" + tn + "_" + std::to_string(batch <= 8 ? 1 : 2), batch, true, rounds);
        const std::vector<float> ym = b.lastY(batch);
        double diff = 0, mag = 0;
        for (size_t i = 0; i < yv.size(); ++i) diff = std::max(diff, double(std::fabs(yv[i] - ym[i]))), mag = std::max(mag, double(std::fabs(yv[i])));
        std::printf("%5u %7.3f %6.0f %7.0f %7.3f %6.0f %7.0f %10.2e\n", batch, 1e3 * tv, bytes / tv / 1e9,
                    weights * batch / tv / 1e9, 1e3 * tm, bytes / tm / 1e9, weights * batch / tm / 1e9, diff / mag);
      }

      // The same vector in every column: every column's output must have the same bits, at batch 16 and 1.
      for (uint32_t c = 1; c < 16; ++c) std::memcpy(xs + c * maxK, xs, sizeof(float) * maxK);
      b.pass("mma_" + tn + "_2", 16, true);
      const std::vector<float> y16 = b.lastY(16);
      b.pass("mma_" + tn + "_1", 1, true);
      const std::vector<float> y1 = b.lastY(1);
      const size_t N = y1.size();
      uint32_t badColumns = 0;
      for (uint32_t c = 0; c < 16; ++c)
        badColumns += std::memcmp(y16.data() + c * N, y1.data(), sizeof(float) * N) != 0;
      std::printf("matrix kernel, one vector in 16 columns and alone: %u of 16 columns differ from batch 1\n", badColumns);
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "matmul_bench: %s\n", e.what());
    return 1;
  }
  return 0;
}
