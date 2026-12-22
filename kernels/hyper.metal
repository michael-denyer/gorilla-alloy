// Hyper-connection residual (4 streams of 2048), the per-layer mixes and the
// PLE n-gram embedding.
// Values that splash rounds to bf16 between ops are rounded here at the same
// points (docs/spec/hc_ple_moe_head.md §6.1) and kept in float buffers.
#include <metal_stdlib>
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kStreams = 4;
constant constexpr uint kHidden = 2048;
constant constexpr uint kWidth = kStreams * kHidden;
constant constexpr float kEps = 1e-6f;
constant constexpr float kLog2e = 1.44269504089f;

inline float bf16r(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.f / (1.f + fast::exp2(-kLog2e * x)); }
inline float silu(float x) { return x / (1.f + fast::exp2(-kLog2e * x)); }

// Sum over a threadgroup of 256 threads (8 simdgroups), partials added in simdgroup order.
inline float tg_sum(float v, threadgroup float *scratch, uint tid) {
  v = simd_sum(v);
  if (tid % 32 == 0) scratch[tid / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.f;
  for (uint i = 0; i < 8; ++i) s += scratch[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

// streams[row][s][d] = f32(e[token][d]) for each stream. Grid: (2048/256, rows), 256 threads.
kernel void hc_init(device const ushort *embd [[buffer(0)]], device const uint *tokens [[buffer(1)]],
                    device float *streams [[buffer(2)]], constant uint &vocab [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, row = gid.y;
  uint t = tokens[row];
  if (t >= vocab) t = 0;
  const float e = as_type<float>(uint(embd[ulong(t) * kHidden + d]) << 16);
  for (uint s = 0; s < kStreams; ++s) streams[(ulong(row) * kStreams + s) * kHidden + d] = e;
}

// streams[row][s] += branch[row] * w[row][s]. Grid: (2048, rows).
kernel void hc_combine(device float *streams [[buffer(0)]], device const float *branch [[buffer(1)]],
                       device const float *w [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, row = gid.y;
  const float b = branch[ulong(row) * kHidden + d];
  for (uint s = 0; s < kStreams; ++s) {
    device float *p = streams + (ulong(row) * kStreams + s) * kHidden + d;
    *p = *p + b * w[row * kStreams + s];
  }
}

// low = bf16(silu(bf16(acc) / 4)), in place. Grid: rows * 256.
kernel void hc_low(device float *low [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  low[i] = bf16r(silu(bf16r(low[i]) / float(kStreams)));
}

// x[row][d] = bf16(sum_s n[s][d] * sigma(bf16(g[s][d])) / 4). Grid: (2048, rows).
kernel void hc_mix(device const float *n [[buffer(0)]], device const float *g [[buffer(1)]],
                   device float *x [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, row = gid.y;
  float s = 0.f;
  for (uint k = 0; k < kStreams; ++k) {
    const ulong c = ulong(row) * kWidth + k * kHidden + d;
    s += n[c] * sigm(bf16r(g[c]));
  }
  x[ulong(row) * kHidden + d] = bf16r(s / float(kStreams));
}

// The draft's features: x rows into slot `slot` of captures [rows][5][2048]. Grid: (2048, rows).
kernel void capture_rows(device const float *x [[buffer(0)]], device float *captures [[buffer(1)]],
                         constant uint &slot [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  captures[(ulong(gid.y) * 5 + slot) * kHidden + gid.x] = x[ulong(gid.y) * kHidden + gid.x];
}

// ---- PLE (layer 1) ----

// Gather IQ4_NL rows of 128 into r[row][16*128] as bf16 values. Grid: (16*4, rows), 32 values a thread.
kernel void ple_gather(device const uchar *table [[buffer(0)]], device const uint *idx [[buffer(1)]],
                       device float *r [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint head = gid.x / 4, blk = gid.x % 4, row = gid.y;
  device const uchar *b = table + ulong(idx[row * 16 + head]) * 72 + 18 * blk;
  const float d = float(as_type<half>(ushort(b[0] | (b[1] << 8))));
  const char kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  device float *o = r + ulong(row) * 2048 + head * 128 + blk * 32;
  for (uint j = 0; j < 16; ++j) {
    o[j] = bf16r(d * float(kv[b[2 + j] & 0xF]));
    o[j + 16] = bf16r(d * float(kv[b[2 + j] >> 4]));
  }
}

// Gate for one row: cin[row][c] = bf16 convolution input, gated[row][c] = val * gate (F32).
// k[row][8192] and val[row][2048] are bf16-rounded projections. One threadgroup of 256 threads per row.
kernel void ple_gate(device const float *streams [[buffer(0)]], device const float *k [[buffer(1)]],
                     device const float *val [[buffer(2)]], device const float *keyNorm [[buffer(3)]],
                     device const float *queryNorm [[buffer(4)]], device const float *convNorm [[buffer(5)]],
                     device float *cin [[buffer(6)]], device float *gated [[buffer(7)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  device const float *st = streams + ulong(row) * kWidth;
  device const float *kr = k + ulong(row) * kWidth;
  device const float *vr = val + ulong(row) * kHidden;
  float gate[kStreams];
  for (uint s = 0; s < kStreams; ++s) {
    float kss = 0.f, xss = 0.f;
    for (uint i = 0; i < 8; ++i) {
      const uint c = s * kHidden + tid + 256 * i;
      kss += kr[c] * kr[c];
      xss += st[c] * st[c];
    }
    const float ks = rsqrt(tg_sum(kss, scratch, tid) / float(kHidden) + kEps);
    const float qs = rsqrt(tg_sum(xss, scratch, tid) / float(kHidden) + kEps);
    float dot = 0.f;
    for (uint i = 0; i < 8; ++i) {
      const uint c = s * kHidden + tid + 256 * i;
      dot += (kr[c] * ks * keyNorm[c]) * (st[c] * qs * queryNorm[c]);
    }
    const float score = tg_sum(dot, scratch, tid) / sqrt(float(kHidden));
    gate[s] = sigm(sign(score) * sqrt(max(fabs(score), 1e-6f)));
  }
  float vss = 0.f;
  for (uint i = 0; i < 8; ++i) vss += vr[tid + 256 * i] * vr[tid + 256 * i];
  vss = tg_sum(vss, scratch, tid);
  for (uint s = 0; s < kStreams; ++s) {
    const float cs = rsqrt(gate[s] * gate[s] * vss / float(kHidden) + kEps);
    for (uint i = 0; i < 8; ++i) {
      const uint d = tid + 256 * i, c = s * kHidden + d;
      const float gv = vr[d] * gate[s];
      gated[ulong(row) * kWidth + c] = gv;
      cin[ulong(row) * kWidth + c] = bf16r(gv * cs * convNorm[c]);
    }
  }
}

// Dilated causal depthwise convolution (4 taps, dilation 3) over each row's
// path, the 9 committed rows before the step from hist (hist[8] the latest),
// and the add into the streams. Grid: (8192, rows).
kernel void ple_conv(device float *streams [[buffer(0)]], device const float *cin [[buffer(1)]],
                     device const float *gated [[buffer(2)]], device const float *taps [[buffer(3)]],
                     device const float *hist [[buffer(4)]], constant StepTree &step [[buffer(5)]],
                     uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint row = gid.y;
  float sum = 0.f;
  for (uint t = 0; t < 4; ++t) {
    const int src = t == 3 ? int(row) : tree_back(step, row, (3 - t) * 3);
    const float in = src >= 0 ? cin[ulong(src) * kWidth + c] : hist[uint(9 + src) * kWidth + c];
    sum += taps[c * 4 + t] * in;
  }
  device float *p = streams + ulong(row) * kWidth + c;
  *p = *p + gated[ulong(row) * kWidth + c] + silu(sum);
}

// After a step that committed `fold` rows (`folded`, root first): hist becomes the last 9 of
// (hist rows, committed cin rows). Grid: 8192.
kernel void ple_commit(device float *hist [[buffer(0)]], device const float *cin [[buffer(1)]],
                       constant StepTree &step [[buffer(2)]], uint c [[thread_position_in_grid]]) {
  float h[9];
  for (uint j = 0; j < 9; ++j) h[j] = hist[j * kWidth + c];
  for (uint j = 0; j < 9; ++j) {
    const int src = int(j) + int(step.fold) - 9; // index into the sequence hist ++ committed cin rows
    hist[j * kWidth + c] = src >= 0 ? cin[ulong(step.folded[src]) * kWidth + c] : h[9 + src];
  }
}
