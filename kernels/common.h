// Helpers that several kernel files use.
#pragma once
#include <metal_stdlib>
using namespace metal;

// Instantiates a kernel template under a name: KERNEL("scale_f32", scale<float>).
#define KERNEL(name, ...) template [[host_name(name)]] kernel decltype(__VA_ARGS__) __VA_ARGS__;

constant constexpr float kLog2e = 1.44269504089f;

inline float bf16r(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.f / (1.f + fast::exp2(-kLog2e * x)); }
inline float silu(float x) { return x / (1.f + fast::exp2(-kLog2e * x)); }

// Where the four elements of a lane begin in a 16-column, 8-row fragment of an operand of matmul2d(16, 32, 16):
// x in {0, 4, 8, 12}, y in 0..7. Metal does not promise this layout, so the start-up check tests it.
inline ushort2 lane_quad(ushort lane) {
  return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u, ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}
