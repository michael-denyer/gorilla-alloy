// Hyper-connection residual (4 streams of 2048), the per-layer mixes, the
// PLE n-gram embedding, the MoE router and combine, and the SwiGLU.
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

// hc_norm's threadgroup: 1024 threads a row ran 1.35 ms a step against 1.85
// for 256 (step_profile), each thread holding kHidden / kHcThreads positions.
constant constexpr uint kHcThreads = 1024;
constant constexpr uint kHcSimds = kHcThreads / 32;
constant constexpr uint kHcPer = kHidden / kHcThreads;

// The threadgroup's sum of each of v[0..N), with two barriers for all N.
// scratch holds N * kHcSimds floats.
template <uint N>
inline void tg_sums(thread float *v, threadgroup float *scratch, uint tid) {
  for (uint j = 0; j < N; ++j) {
    v[j] = simd_sum(v[j]);
    if (tid % 32 == 0) scratch[j * kHcSimds + tid / 32] = v[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < N; ++j) {
    float s = 0.f;
    for (uint i = 0; i < kHcSimds; ++i) s += scratch[j * kHcSimds + i];
    v[j] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One mix's norm, with an optional combine first and optional injection
// weights. One threadgroup of kHcThreads threads per row.
//   n[row][c] = bf16(streams * rsqrt(mean sq + eps) * norm[c]), c = s*H + d
//   wNew[row][j] = 2 sigma((inject[j] . v) / 4), v the unrounded normalized values
kernel void hc_norm(device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
                    device const float *inject [[buffer(2)]], device float *n [[buffer(3)]],
                    device float *wNew [[buffer(4)]], device const float *branch [[buffer(5)]],
                    device const float *wPrev [[buffer(6)]], constant HcNormArgs &a [[buffer(7)]],
                    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[kStreams * kStreams * kHcSimds];
  device float *st = streams + ulong(row) * kWidth;
  float v[kStreams][kHcPer], ss[kStreams];
  for (uint s = 0; s < kStreams; ++s) {
    ss[s] = 0.f;
    for (uint i = 0; i < kHcPer; ++i) {
      const uint d = tid + kHcThreads * i;
      float x = st[s * kHidden + d];
      if (a.combine) {
        x = x + branch[ulong(row) * kHidden + d] * wPrev[row * kStreams + s];
        st[s * kHidden + d] = x;
      }
      v[s][i] = x;
      ss[s] += x * x;
    }
  }
  tg_sums<kStreams>(ss, scratch, tid);
  for (uint s = 0; s < kStreams; ++s) {
    const float scale = rsqrt(ss[s] / float(kHidden) + kEps);
    for (uint i = 0; i < kHcPer; ++i) {
      const uint c = s * kHidden + tid + kHcThreads * i;
      v[s][i] = (v[s][i] * scale) * norm[c];
      n[ulong(row) * kWidth + c] = bf16r(v[s][i]);
    }
  }
  if (!a.inject) return;
  float part[kStreams * kStreams]; // [j][s]
  for (uint j = 0; j < kStreams; ++j)
    for (uint s = 0; s < kStreams; ++s) {
      float p = 0.f;
      for (uint i = 0; i < kHcPer; ++i) p += inject[j * kWidth + s * kHidden + tid + kHcThreads * i] * v[s][i];
      part[j * kStreams + s] = p;
    }
  tg_sums<kStreams * kStreams>(part, scratch, tid);
  if (tid != 0) return;
  for (uint j = 0; j < kStreams; ++j) {
    float dot = 0.f;
    for (uint s = 0; s < kStreams; ++s) dot += part[j * kStreams + s];
    wNew[row * kStreams + j] = 2.f * sigm(dot / float(kStreams));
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

// In-place bf16 rounding of n values. Grid: n.
kernel void round_bf16(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = bf16r(x[i]); }

// ---- MoE ----

// Router: logits[row][256] (from the F32 router matmul), shared-expert gate
// from y . gate_inp_shexp. Picks the top 8 (ties to the lower id), softmax
// over the 8. Writes ids[row*9 + r] (r = 8 is the shared expert, id 256)
// and weights[row*9 + r]. One threadgroup of 256 threads per row.
kernel void moe_route(device const float *logits [[buffer(0)]], device const float *y [[buffer(1)]],
                      device const float *sharedGate [[buffer(2)]], device uint *ids [[buffer(3)]],
                      device float *weights [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  threadgroup float bestV[8];
  threadgroup uint bestI[8];
  threadgroup uint chosen[8];
  threadgroup float chosenV[8];
  float my = logits[row * 256 + tid];
  bool taken = false;
  for (uint r = 0; r < 8; ++r) {
    const float cand = taken ? -INFINITY : my;
    const float m = simd_max(cand);
    const uint idx = simd_min(cand == m && !taken ? tid : 0xFFFFFFFFu);
    if (tid % 32 == 0) bestV[tid / 32] = m, bestI[tid / 32] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float bv = bestV[0];
      uint bi = bestI[0];
      for (uint k = 1; k < 8; ++k)
        if (bestV[k] > bv || (bestV[k] == bv && bestI[k] < bi)) bv = bestV[k], bi = bestI[k];
      chosen[r] = bi;
      chosenV[r] = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == chosen[r]) taken = true;
  }
  float part = 0.f;
  for (uint i = 0; i < 8; ++i) part += y[row * kHidden + tid + 256 * i] * sharedGate[tid + 256 * i];
  const float gate = tg_sum(part, scratch, tid);
  if (tid == 0) {
    const float lmax = chosenV[0];
    float e[8], sum = 0.f;
    for (uint r = 0; r < 8; ++r) e[r] = fast::exp2((chosenV[r] - lmax) * kLog2e), sum += e[r];
    for (uint r = 0; r < 8; ++r) {
      ids[row * 9 + r] = chosen[r];
      weights[row * 9 + r] = e[r] / sum;
    }
    ids[row * 9 + 8] = 256;
    weights[row * 9 + 8] = sigm(gate);
  }
}

// The routed slots by expert: groups[e] is expert e's first entry in the
// slot list groups[257..], groups[256] the list's end; an expert's slots in
// slot order. groups[kGroupActive] counts the experts with slots, listed in
// expert order from groups[kGroupActive + 1]. One threadgroup of 256
// threads, a thread an expert.
kernel void moe_group(device const uint *ids [[buffer(0)]], device uint *groups [[buffer(1)]],
                      constant uint &rows [[buffer(2)]], uint e [[thread_position_in_threadgroup]]) {
  threadgroup uint counts[256];
  uint n = 0;
  for (uint s = 0; s < rows * 9; ++s) n += ids[s] == e;
  counts[e] = n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint first = 0, rank = 0;
  for (uint i = 0; i < e; ++i) first += counts[i], rank += counts[i] != 0;
  groups[e] = first;
  if (n) groups[kGroupActive + 1 + rank] = e;
  if (e == 255) {
    groups[256] = first + n;
    groups[kGroupActive] = rank + (n != 0);
  }
  for (uint s = 0, at = 257 + first; s < rows * 9; ++s)
    if (ids[s] == e) groups[at++] = s;
}

// act = bf16(bf16(up) * silu(bf16(gate))). Grid: count.
kernel void swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                   device float *act [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  act[i] = bf16r(bf16r(up[i]) * silu(bf16r(gate[i])));
}

// branch[row][d] = bf16(sum over 9 slots in order of w * bf16(out)). Grid: (2048, rows).
kernel void moe_combine(device const float *out [[buffer(0)]], device const float *weights [[buffer(1)]],
                        device float *branch [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, row = gid.y;
  float s = 0.f;
  for (uint r = 0; r < 9; ++r) s += weights[row * 9 + r] * bf16r(out[(ulong(row) * 9 + r) * kHidden + d]);
  branch[ulong(row) * kHidden + d] = bf16r(s);
}

// The draft's features: x rows into slot `slot` of captures [rows][5][2048]. Grid: (2048, rows).
kernel void capture_rows(device const float *x [[buffer(0)]], device float *captures [[buffer(1)]],
                         constant uint &slot [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  captures[(ulong(gid.y) * 5 + slot) * kHidden + gid.x] = x[ulong(gid.y) * kHidden + gid.x];
}

// ---- PLE (layer 1) ----

// Hash: 16 row ids per row from the token and the two before it.
kernel void ple_hash(device const uint *tokens [[buffer(0)]], device const uint *before [[buffer(1)]],
                     device uint *idx [[buffer(2)]], constant PleArgs &a [[buffer(3)]],
                     uint row [[thread_position_in_grid]]) {
  // before[row*2 + 0] is one back, [row*2 + 1] two back; kPleNone before the start.
  ulong c[3];
  c[0] = tokens[row];
  bool cut = false;
  for (uint back = 1; back <= 2; ++back) {
    const uint prev = before[row * 2 + back - 1];
    cut = cut || prev == kPleNone || prev == a.eos;
    c[back] = cut ? a.eos : prev;
  }
  const ulong h2 = (c[0] * a.mult[0]) ^ (c[1] * a.mult[1]);
  const ulong h3 = h2 ^ (c[2] * a.mult[2]);
  for (uint g = 0; g < 8; ++g) idx[row * 16 + g] = uint(h2 % a.vocab[g]) + a.offset[g];
  for (uint g = 0; g < 8; ++g) idx[row * 16 + 8 + g] = uint(h3 % a.vocab[8 + g]) + a.offset[8 + g];
}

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
