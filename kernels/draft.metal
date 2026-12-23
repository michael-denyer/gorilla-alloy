// The parts of the DFlash2 draft (docs/spec/quant_draft_verify.md §2) that run no matmul2d.
#include <metal_stdlib>
#include "../src/kernel_args.h"

using namespace metal;

// edges[p][i][c] = sum_d pred[a][d] * sel[p][d] * succ[b][d] for candidate c
// at position p after predecessor i: the anchor (i = 0 only) at position 0, or
// position p - 1's candidate i. Codebooks are BF16 [vocab][256].
kernel void draft_edges(device const uint *ids [[buffer(0)]], device const float *sel [[buffer(1)]],
                        device const bfloat *pred [[buffer(2)]], device const bfloat *succ [[buffer(3)]],
                        device float *edges [[buffer(4)]], constant uint &anchor [[buffer(5)]],
                        uint3 e [[thread_position_in_grid]]) {
  const uint c = e.x, i = e.y, p = e.z;
  if (c >= 16 || i >= 16 || p >= 7) return;
  float s = 0.0f;
  if (p > 0 || i == 0) {
    const ulong a = p ? ids[(p - 1) * 16 + i] : anchor, b = ids[p * 16 + c];
    for (uint d = 0; d < 256; ++d) s += float(pred[a * 256 + d]) * sel[p * 256 + d] * float(succ[b * 256 + d]);
  }
  edges[(p * 16 + i) * 16 + c] = s;
}

// dst row r = src row a.rows[r]. Grid: (width, rows).
kernel void draft_gather(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                         constant GatherArgs &a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  dst[ulong(gid.y) * a.width + gid.x] = src[ulong(a.rows[gid.y]) * a.width + gid.x];
}
