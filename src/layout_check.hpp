#pragma once

#include "gpu.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace q4e {

// The Metal 4 kernels hard-code which lane of a simdgroup holds which element of a
// matmul2d cooperative tensor, a layout MPPTensorOpsMatMul2d.h calls implementation
// defined. Where a GPU or shader library lays the tensors out differently, those
// kernels compute wrong products and say nothing. These checks run the kernels on
// small synthetic inputs, compare with the answer computed on the CPU, and throw
// std::runtime_error naming the kernels that differ.

// Decoding's dense_m2d and moe_m2d kernels.
void checkDecodeKernels(Gpu &gpu);
// The draft's draft_m2d kernels (in draft.mm, next to their weight packing).
void checkDraftKernels(Gpu &gpu);
// Prompt processing's prefill_moe, prefill_attn and prefill_dense kernels.
void checkPrefillKernels(Gpu &gpu);

// A kernel's output buffer (bf16 or f32) and the CPU's answer for it.
struct KernelProbe {
  std::string kernel;
  BufView out;
  bool bf16 = false;
  std::vector<float> expected;
  double tolerance = 0; // of the largest expected magnitude
};

class Encoder;
// Waits for the encoded probes, then throws if any output differs from its answer.
void requireProbes(Encoder &enc, const std::vector<KernelProbe> &probes);

// A zeroed shared buffer that, unlike Gpu::alloc's, is freed with its last view.
BufView probeBuffer(Gpu &gpu, uint64_t bytes);
BufView bf16ProbeBuffer(Gpu &gpu, const std::vector<float> &values);
float roundBf16(float x);

// Deterministic probe inputs.
struct ProbeRng {
  uint64_t state = 0x9E3779B97F4A7C15ull;
  uint32_t next();
  int in(int lo, int hi);
  float eighth() { return float(in(-8, 8)) / 8.0f; } // exact in bf16
};

} // namespace q4e
