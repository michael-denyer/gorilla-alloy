#pragma once
#include <metal_stdlib>
using namespace metal;

// Block-major transposed INT8 KV cache layout (4 tokens per block, 2 KV heads, D=256).
// Each block (blk = pos >> 2, kh in 0..1) is 1024 bytes = 64 uint4s:
//   uint4 words = ((device const uint4 *)base)[(ulong(blk) * 2 + kh) * 64 + run * 8 + y]
// where run = d >> 5 (0..7), y = d & 7 (0..7), k = (d >> 3) & 3 (0..3), tok = pos & 3 (0..3).
// Matches Apple10 matmul2d cooperative tensor right-input layout natively for both
// QK (transpose_right=false, K=32 dims, N=16 tokens) and PV (transpose_right=true, K=64 tokens, N=32 dims)
// with zero threadgroup staging in sparse and causal attention.
inline ulong kv_blk_byte(uint pos, uint kh, uint d) {
  const uint blk = pos >> 2;
  const uint t = pos & 3u;
  const uint run = d >> 5;
  const uint k = (d >> 3) & 3u;
  const uint y = d & 7u;
  return (ulong(blk) * 2u + kh) * 1024u + ((run * 8u + y) * 4u + k) * 4u + t;
}

inline device const int8_t *kv_blk_ptr(device const char *base, uint blk, uint kh) {
  return reinterpret_cast<device const int8_t *>(base + (ulong(blk) * 2u + kh) * 1024u);
}

template <class Operand>
__attribute__((always_inline)) inline void kv_unpack_block(thread Operand &op, ushort4 at, uint4 words) {
#pragma unroll
  for (ushort k = 0u; k < 4u; ++k) {
    const vec<int8_t, 4> toks = as_type<vec<int8_t, 4>>(words[k]);
#pragma unroll
    for (ushort i = 0u; i < 4u; ++i) op[at[k] + i] = toks[i];
  }
}

template <class Operand>
__attribute__((always_inline)) inline void kv_load_block(thread Operand &op, ushort4 at,
                                                         device const int8_t *block, uint run, ushort y) {
  const uint4 words = block ? reinterpret_cast<device const uint4 *>(block)[run * 8u + y] : uint4(0u);
  kv_unpack_block(op, at, words);
}
