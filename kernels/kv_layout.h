// Where the KV cache keeps the int8 codes of its keys and values: blocks of 4 tokens and one of the 2 KV heads, 1,024
// bytes each. In a block, a uint4 holds dims d, d + 8, d + 16 and d + 24 of all 4 tokens, for each run of 32 dims and
// d = 0..7. A lane of matmul2d's right input holds just that, for keys (N = 16 tokens, K = 32 dims) and for values
// (K = 64 tokens, N = 32 dims), so a prompt's attention loads its operands without a copy in threadgroup memory.
#pragma once

#include "../src/kernel_args.h"

// The byte of head kh's dim d at position pos.
inline u64 kv_blk_byte(u32 pos, u32 kh, u32 d) {
  const u32 run = d >> 5, k = (d >> 3) & 3u, y = d & 7u;
  return (u64(pos >> 2) * 2u + kh) * 1024u + ((run * 8u + y) * 4u + k) * 4u + (pos & 3u);
}

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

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

#endif
