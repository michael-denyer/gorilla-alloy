// Helpers that several kernel files use.
#pragma once
#include <metal_stdlib>
#include "../src/kernel_args.h"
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

// A thread's part of the 4 products with the interleaved Q8_0 hyper-connection injection rows.
[[clang::always_inline]] inline void hc_inject_q8(device const uchar *inject, uint c0, uint c1, float4 xn0, float4 xn1,
                                                  thread float (&p)[4]) {
  device const uint4 *iq = (device const uint4 *)inject;
  device const half4 *isc = (device const half4 *)(inject + kHcInjectQ8OffScales);
  const uint4 u0 = iq[c0 >> 2], u1 = iq[c1 >> 2];
  const float4 sc0 = float4(isc[c0 >> 5]), sc1 = float4(isc[c1 >> 5]);
  p[0] = dot(xn0, float4(as_type<char4>(u0.x)) * sc0.x) + dot(xn1, float4(as_type<char4>(u1.x)) * sc1.x);
  p[1] = dot(xn0, float4(as_type<char4>(u0.y)) * sc0.y) + dot(xn1, float4(as_type<char4>(u1.y)) * sc1.y);
  p[2] = dot(xn0, float4(as_type<char4>(u0.z)) * sc0.z) + dot(xn1, float4(as_type<char4>(u1.z)) * sc1.z);
  p[3] = dot(xn0, float4(as_type<char4>(u0.w)) * sc0.w) + dot(xn1, float4(as_type<char4>(u1.w)) * sc1.w);
}
