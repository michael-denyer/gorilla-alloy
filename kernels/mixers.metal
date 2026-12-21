// GDN (gated delta net) and gated full attention for a step whose rows form a
// tree (StepTree; docs/spec/gdn_attention.md). Values splash rounds to bf16
// are rounded at the same points and kept in float buffers. Each row sees
// the committed tokens and its own path, through the same operations in the
// same order as decoding that path one token at a time.
//
// Rollback: the GDN state and conv history are stored as of the last
// committed row. A step first folds the rows the previous step accepted
// (from that step's tape), stores the result, and then runs its own rows
// into a new tape without storing them.
#include <metal_stdlib>
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr float kLog2e = 1.44269504089f;
constant constexpr float kEps = 1e-6f;
inline float bf16r(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.f / (1.f + fast::exp2(-kLog2e * x)); }
inline float silu(float x) { return x / (1.f + fast::exp2(-kLog2e * x)); }

// ---- GDN ----
// P rows: [rows][12288] bf16 projection (qkv 8192 | z 4096); BA rows: [rows][64] (beta 32 | alpha 32).
// Tape per row: raw qkv [8192], k [16][128], v [32][128], decay [32], beta [32].

// Conv: commit the previous step's accepted rows into convState, then the
// causal 4-tap conv + SiLU over each row's path. Grid: 8192 channels.
kernel void gdn_conv(device float *convState [[buffer(0)]], device const float *prevTape [[buffer(1)]],
                     device const float *P [[buffer(2)]], device const float *w [[buffer(3)]],
                     device float *u [[buffer(4)]], device float *tape [[buffer(5)]],
                     constant StepTree &step [[buffer(6)]], uint c [[thread_position_in_grid]]) {
  float h[3];
  for (uint j = 0; j < 3; ++j) h[j] = convState[j * 8192 + c];
  for (uint f = 0; f < step.fold; ++f) {
    h[0] = h[1];
    h[1] = h[2];
    h[2] = prevTape[ulong(step.folded[f]) * kGdnTapeStride + c];
  }
  for (uint j = 0; j < 3; ++j) convState[j * 8192 + c] = h[j];
  const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  for (uint r = 0; r < step.rows; ++r) {
    const float cur = P[ulong(r) * 12288 + c];
    tape[ulong(r) * kGdnTapeStride + c] = cur;
    float x[3]; // x[2] one back
    for (uint k = 1; k <= 3; ++k) {
      const int b = tree_back(step, r, k);
      x[3 - k] = b >= 0 ? P[ulong(b) * 12288 + c] : h[3 + b];
    }
    float acc = 0.f;
    acc += x[0] * w0;
    acc += x[1] * w1;
    acc += x[2] * w2;
    acc += cur * w3;
    u[ulong(r) * 8192 + c] = bf16r(silu(bf16r(acc)));
  }
}

// q/k RMS norms and scales per key head; beta and decay per value head.
// Grid: (rows, 16 + 1) simdgroups of 32: groups 0..15 are key heads, group 16 the gates.
kernel void gdn_prepare(device const float *u [[buffer(0)]], device const float *BA [[buffer(1)]],
                        device const float *ssmA [[buffer(2)]], device const float *dtBias [[buffer(3)]],
                        device float *q [[buffer(4)]], device float *tape [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, h = tg.y;
  device float *tr = tape + ulong(r) * kGdnTapeStride;
  device const float *ur = u + ulong(r) * 8192;
  if (h < 16) {
    float qv[4], kv[4], qs = 0.f, ks = 0.f;
    for (uint g = 0; g < 4; ++g) {
      qv[g] = ur[h * 128 + 32 * g + lane];
      kv[g] = ur[2048 + h * 128 + 32 * g + lane];
    }
    float qp[4], kp[4];
    for (uint g = 0; g < 4; ++g) qp[g] = simd_sum(qv[g] * qv[g]), kp[g] = simd_sum(kv[g] * kv[g]);
    qs = ((qp[0] + qp[1]) + qp[2]) + qp[3];
    ks = ((kp[0] + kp[1]) + kp[2]) + kp[3];
    const float qi = rsqrt(qs / 128.f + kEps), ki = rsqrt(ks / 128.f + kEps);
    for (uint g = 0; g < 4; ++g) {
      const uint d = 32 * g + lane;
      q[ulong(r) * 2048 + h * 128 + d] = bf16r(bf16r(qv[g] * qi) * 0.0078125f);
      tr[kGdnTapeK + h * 128 + d] = bf16r(bf16r(kv[g] * ki) * 0.08838834765f);
    }
    // v rows of this key head's two value heads (GGUF order: value head t uses key head t % 16).
    for (uint t = h; t < 32; t += 16)
      for (uint g = 0; g < 4; ++g) tr[kGdnTapeV + t * 128 + 32 * g + lane] = ur[4096 + t * 128 + 32 * g + lane];
  } else {
    const uint t = lane;
    const float b = BA[r * 64 + t], al = BA[r * 64 + 32 + t];
    tr[kGdnTapeBeta + t] = bf16r(sigm(b));
    const float xa = bf16r(al + dtBias[t]);
    const float sp = bf16r(max(xa, 0.f) + fast::log2(1.f + fast::exp2(-kLog2e * fabs(xa))) * 0.69314718056f);
    tr[kGdnTapeDecay + t] = fast::exp(ssmA[t] * sp);
  }
}

inline void gdn_advance(thread float *s, device const float *tr, uint t, uint i, uint lane) {
  const uint h = t % 16;
  const float d = tr[kGdnTapeDecay + t], beta = tr[kGdnTapeBeta + t];
  const float v = tr[kGdnTapeV + t * 128 + i];
  float kk[4];
  float part = 0.f;
  for (uint g = 0; g < 4; ++g) {
    kk[g] = tr[kGdnTapeK + h * 128 + 32 * g + lane];
    part += s[g] * kk[g];
  }
  const float dot = simd_sum(part);
  const float delta = fma(-d, dot, v) * beta;
  for (uint g = 0; g < 4; ++g) s[g] = fma(s[g], d, kk[g] * delta);
}

// Delta rule. One simdgroup per state row (value head t, row i); lane owns columns 32g + lane.
// A row whose parent is the row before continues from that row's state;
// another row starts again from the committed state along its path.
// Grid: 4096 simdgroups (t = sg / 128, i = sg % 128).
kernel void gdn_delta(device float *S [[buffer(0)]], device const float *prevTape [[buffer(1)]],
                      device const float *tape [[buffer(2)]], device const float *q [[buffer(3)]],
                      device float *o [[buffer(4)]], constant StepTree &step [[buffer(5)]],
                      uint sg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = sg / 128, i = sg % 128, h = t % 16;
  device float *row = S + (ulong(t) * 128 + i) * 128;
  float committed[4];
  for (uint g = 0; g < 4; ++g) committed[g] = row[32 * g + lane];
  for (uint f = 0; f < step.fold; ++f)
    gdn_advance(committed, prevTape + ulong(step.folded[f]) * kGdnTapeStride, t, i, lane);
  if (step.fold)
    for (uint g = 0; g < 4; ++g) row[32 * g + lane] = committed[g];
  float s[4];
  for (uint g = 0; g < 4; ++g) s[g] = committed[g];
  int at = -1; // the row whose state s holds, -1 the committed state
  for (uint r = 0; r < step.rows; ++r) {
    const uint depth = step.depth[r];
    if ((depth ? int(step.path[r][depth - 1]) : -1) != at) {
      for (uint g = 0; g < 4; ++g) s[g] = committed[g];
      for (uint d = 0; d < depth; ++d) gdn_advance(s, tape + ulong(step.path[r][d]) * kGdnTapeStride, t, i, lane);
    }
    gdn_advance(s, tape + ulong(r) * kGdnTapeStride, t, i, lane);
    at = int(r);
    float part = 0.f;
    for (uint g = 0; g < 4; ++g) part += s[g] * q[ulong(r) * 2048 + h * 128 + 32 * g + lane];
    const float out = simd_sum(part);
    if (lane == 0) o[ulong(r) * 4096 + t * 128 + i] = bf16r(out);
  }
}

// Gated RMS norm per value head: h = bf16(bf16(o * inv * w) * sigmoid(z)). Grid: (rows, 32) simdgroups.
kernel void gdn_norm(device const float *o [[buffer(0)]], device const float *P [[buffer(1)]],
                     device const float *w [[buffer(2)]], device float *hOut [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, t = tg.y;
  float v[4], p[4];
  for (uint g = 0; g < 4; ++g) {
    v[g] = o[ulong(r) * 4096 + t * 128 + 32 * g + lane];
    p[g] = simd_sum(v[g] * v[g]);
  }
  const float inv = rsqrt((((p[0] + p[1]) + p[2]) + p[3]) / 128.f + kEps);
  for (uint g = 0; g < 4; ++g) {
    const uint d = 32 * g + lane;
    const float n = bf16r((v[g] * inv) * w[d]);
    const float z = P[ulong(r) * 12288 + 8192 + t * 128 + d];
    hOut[ulong(r) * 4096 + t * 128 + d] = bf16r(n / (1.f + fast::exp2(-kLog2e * z)));
  }
}

// ---- Attention ----
// R rows: q [rows][8192] (head qh: q at qh*512, gate at qh*512+256), k [rows][512], v [rows][512].
// KV cache per layer: codes [ctx][2][256] int8 for K and V, scales [ctx][2] float for each.

// q/k RMS norm + NeoX RoPE on the first 64 dims at the row's position (the
// committed tokens plus its depth); K and raw V stored as INT8 rows at slot
// position + row.
// Grid: (rows, 18) simdgroups: groups 0..15 are query heads, 16..17 KV heads.
kernel void attn_prepare(device const float *Q [[buffer(0)]], device const float *K [[buffer(1)]],
                         device const float *V [[buffer(2)]], device const float *qNorm [[buffer(3)]],
                         device const float *kNorm [[buffer(4)]], device const float *invFreq [[buffer(5)]],
                         device float *qOut [[buffer(6)]], device char *kCodes [[buffer(7)]],
                         device float *kScales [[buffer(8)]], device char *vCodes [[buffer(9)]],
                         device float *vScales [[buffer(10)]], constant StepTree &step [[buffer(11)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, head = tg.y;
  const uint pos = step.position + step.depth[r];
  const bool isQ = head < 16;
  device const float *src = isQ ? Q + ulong(r) * 8192 + head * 512 : K + ulong(r) * 512 + (head - 16) * 256;
  device const float *w = isQ ? qNorm : kNorm;
  float x[8];
  float ss = 0.f;
  for (uint j = 0; j < 8; ++j) x[j] = src[32 * j + lane], ss += x[j] * x[j];
  const float inv = rsqrt(simd_sum(ss) / 256.f + kEps);
  float nrm[8];
  for (uint j = 0; j < 8; ++j) nrm[j] = bf16r((x[j] * inv) * w[32 * j + lane]);
  // dims 0..31 are j = 0 (lane), 32..63 are j = 1 (lane): pair (lane, lane + 32).
  const float ang = float(pos) * invFreq[lane];
  const float cs = fast::cos(ang), sn = fast::sin(ang);
  float out[8];
  out[0] = bf16r(nrm[0] * cs - nrm[1] * sn);
  out[1] = bf16r(nrm[1] * cs + nrm[0] * sn);
  for (uint j = 2; j < 8; ++j) out[j] = nrm[j];
  if (isQ) {
    for (uint j = 0; j < 8; ++j) qOut[ulong(r) * 4096 + head * 256 + 32 * j + lane] = out[j];
    return;
  }
  const uint kh = head - 16;
  const ulong slot = ulong(step.position + r) * 2 + kh; // row r's slot until attn_commit moves it
  // K
  float mx = 0.f;
  for (uint j = 0; j < 8; ++j) mx = max(mx, fabs(out[j]));
  mx = simd_max(mx);
  for (uint j = 0; j < 8; ++j)
    kCodes[slot * 256 + 32 * j + lane] = char(mx == 0.f ? 0.f : clamp(rint(out[j] * 127.f / mx), -127.f, 127.f));
  if (lane == 0) kScales[slot] = mx == 0.f ? 0.f : mx / 127.f;
  // V, raw
  device const float *vs = V + ulong(r) * 512 + kh * 256;
  float vv[8], vm = 0.f;
  for (uint j = 0; j < 8; ++j) vv[j] = vs[32 * j + lane], vm = max(vm, fabs(vv[j]));
  vm = simd_max(vm);
  for (uint j = 0; j < 8; ++j)
    vCodes[slot * 256 + 32 * j + lane] = char(vm == 0.f ? 0.f : clamp(rint(vv[j] * 127.f / vm), -127.f, 127.f));
  if (lane == 0) vScales[slot] = vm == 0.f ? 0.f : vm / 127.f;
}

// One simdgroup per (row, query head, split): split s takes the row's tokens
// s * kAttnSplit up to the next split or the row's last token (committed
// tokens, then the row's path), in steps of 32 with an online softmax. Lane j
// scores token j of a step; for P.V each lane owns 8 of the 256 output dims.
// Writes the split's running max, sum and unnormalized outputs to part; splits
// past the row's last token write nothing. Grid: (rows, 16, splits).
kernel void attn_decode(device const float *qIn [[buffer(0)]], device const char *kCodes [[buffer(1)]],
                        device const float *kScales [[buffer(2)]], device const char *vCodes [[buffer(3)]],
                        device const float *vScales [[buffer(4)]], device float *part [[buffer(5)]],
                        constant StepTree &step [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, qh = tg.y, kh = qh / 8, first = tg.z * kAttnSplit;
  const uint last = step.position + step.depth[r]; // inclusive
  if (first > last) return;
  const uint end = min(last, first + kAttnSplit - 1);
  // The cache slot of the row's token at position p.
  const auto slotOf = [&](uint p) -> ulong {
    return p < step.position ? p : step.position + step.path[r][p - step.position];
  };
  threadgroup float qs[256];
  for (uint j = 0; j < 8; ++j) qs[32 * j + lane] = qIn[ulong(r) * 4096 + qh * 256 + 32 * j + lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY, l = 0.f;
  float O[8];
  for (uint j = 0; j < 8; ++j) O[j] = 0.f;
  for (uint base = first; base <= end; base += 32) {
    const uint tok = base + lane;
    const bool ok = tok <= end;
    float sc = -INFINITY;
    if (ok) {
      const ulong slot = slotOf(tok);
      device const char *kc = kCodes + (slot * 2 + kh) * 256;
      float dot = 0.f;
      for (uint d = 0; d < 256; ++d) dot += qs[d] * float(kc[d]);
      sc = dot * kScales[slot * 2 + kh] * 0.0625f;
    }
    const float mNew = max(m, simd_max(sc));
    const float p = ok ? fast::exp(sc - mNew) : 0.f;
    const float rs = (mNew == -INFINITY || mNew == m) ? 1.f : fast::exp(m - mNew);
    l = l * rs + simd_sum(p);
    for (uint j = 0; j < 8; ++j) O[j] *= rs;
    const float P = bf16r(p * (ok ? vScales[slotOf(tok) * 2 + kh] : 0.f));
    const uint n = min(32u, end + 1 - base);
    for (uint t = 0; t < n; ++t) {
      const float pt = simd_shuffle(P, t);
      device const char *vc = vCodes + (slotOf(base + t) * 2 + kh) * 256;
      for (uint j = 0; j < 8; ++j) O[j] += pt * float(vc[32 * j + lane]);
    }
    m = mNew;
  }
  device float *out = part + ((ulong(r) * 16 + qh) * kAttnSplits + tg.z) * kAttnPart;
  if (lane == 0) out[0] = m, out[1] = l;
  for (uint j = 0; j < 8; ++j) out[2 + 32 * j + lane] = O[j];
}

// Merges a row's attn_decode splits in split order and writes the gated output
// g = bf16(bf16(O / l) * sigmoid(gate)). One simdgroup per (row, query head);
// each lane owns 8 of the 256 dims. Grid: (rows, 16).
kernel void attn_combine(device const float *part [[buffer(0)]], device const float *Q [[buffer(1)]],
                         device float *gOut [[buffer(2)]], constant StepTree &step [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, qh = tg.y;
  const uint splits = (step.position + step.depth[r]) / kAttnSplit + 1;
  device const float *in = part + (ulong(r) * 16 + qh) * kAttnSplits * kAttnPart;
  float M = -INFINITY;
  for (uint s = 0; s < splits; ++s) M = max(M, in[s * kAttnPart]);
  float l = 0.f, O[8];
  for (uint j = 0; j < 8; ++j) O[j] = 0.f;
  for (uint s = 0; s < splits; ++s) {
    device const float *ps = in + s * kAttnPart;
    const float w = fast::exp(ps[0] - M);
    l += ps[1] * w;
    for (uint j = 0; j < 8; ++j) O[j] += ps[2 + 32 * j + lane] * w;
  }
  for (uint j = 0; j < 8; ++j) {
    const uint d = 32 * j + lane;
    const float att = bf16r(O[j] / l);
    const float gate = Q[ulong(r) * 8192 + qh * 512 + 256 + d];
    gOut[ulong(r) * 4096 + qh * 256 + d] = bf16r(att * sigm(gate));
  }
}

// Moves the previous step's committed rows from their slots (position of its
// root + row) to their positions (+ depth), in depth order, which never
// overwrites a slot still to be read. Grid: 512 threads, a byte of a slot's
// two heads each.
kernel void attn_commit(device char *kCodes [[buffer(0)]], device float *kScales [[buffer(1)]],
                        device char *vCodes [[buffer(2)]], device float *vScales [[buffer(3)]],
                        constant StepTree &step [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const uint start = step.position - step.fold;
  for (uint d = 0; d < step.fold; ++d) {
    const ulong from = start + step.folded[d], to = start + d;
    if (from == to) continue;
    kCodes[to * 512 + i] = kCodes[from * 512 + i];
    vCodes[to * 512 + i] = vCodes[from * 512 + i];
    if (i < 2) {
      kScales[to * 2 + i] = kScales[from * 2 + i];
      vScales[to * 2 + i] = vScales[from * 2 + i];
    }
  }
}

// ---- Head ----
// Argmax over the vocabulary per row, ties to the lowest id. One threadgroup of 1024 per row.
kernel void argmax_rows(device const float *logits [[buffer(0)]], device uint *out [[buffer(1)]],
                        constant uint &vocab [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  device const float *x = logits + ulong(row) * vocab;
  float best = -INFINITY;
  uint idx = 0xFFFFFFFFu;
  for (uint i = tid; i < vocab; i += 1024) {
    const float v = x[i];
    if (v > best) best = v, idx = i;
  }
  const float m = simd_max(best);
  const uint mi = simd_min(best == m ? idx : 0xFFFFFFFFu);
  if (tid % 32 == 0) bv[tid / 32] = m, bi[tid / 32] = mi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = bv[0];
    uint i = bi[0];
    for (uint k = 1; k < 32; ++k)
      if (bv[k] > b || (bv[k] == b && bi[k] < i)) b = bv[k], i = bi[k];
    out[row] = i;
  }
}
