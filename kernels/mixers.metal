// Gated full attention for a step whose rows form a tree (StepTree;
// docs/spec/gdn_attention.md): the queries, keys and values of the step's rows,
// and the commit of the rows that the previous step accepted. Values splash
// rounds to bf16 are rounded at the same points and kept in float buffers.
#include <metal_stdlib>
#include "kv_layout.h"
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr float kEps = 1e-6f;
inline float bf16r(float x) { return float(bfloat(x)); }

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
  const uint slotPos = step.position + r; // row r's slot until attn_commit moves it
  const ulong slot = ulong(slotPos) * 2 + kh;
  // K
  float mx = 0.f;
  for (uint j = 0; j < 8; ++j) mx = max(mx, fabs(out[j]));
  mx = simd_max(mx);
  for (uint j = 0; j < 8; ++j)
    kCodes[kv_blk_byte(slotPos, kh, 32 * j + lane)] =
        char(mx == 0.f ? 0.f : clamp(rint(out[j] * 127.f / mx), -127.f, 127.f));
  if (lane == 0) kScales[slot] = mx == 0.f ? 0.f : mx / 127.f;
  // V, raw
  device const float *vs = V + ulong(r) * 512 + kh * 256;
  float vv[8], vm = 0.f;
  for (uint j = 0; j < 8; ++j) vv[j] = vs[32 * j + lane], vm = max(vm, fabs(vv[j]));
  vm = simd_max(vm);
  for (uint j = 0; j < 8; ++j)
    vCodes[kv_blk_byte(slotPos, kh, 32 * j + lane)] =
        char(vm == 0.f ? 0.f : clamp(rint(vv[j] * 127.f / vm), -127.f, 127.f));
  if (lane == 0) vScales[slot] = vm == 0.f ? 0.f : vm / 127.f;
}

// Moves the previous step's committed rows from their slots (position of its
// root + row) to their positions (+ depth), in depth order, which never
// overwrites a slot still to be read. Grid: 512 threads, a byte of a slot's
// two heads each.
kernel void attn_commit(device char *kCodes [[buffer(0)]], device float *kScales [[buffer(1)]],
                        device char *vCodes [[buffer(2)]], device float *vScales [[buffer(3)]],
                        constant StepTree &step [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const uint start = step.position - step.fold;
  const uint kh = i >> 8;
  const uint dim = i & 255u;
  for (uint d = 0; d < step.fold; ++d) {
    const uint from = start + step.folded[d], to = start + d;
    if (from == to) continue;
    const ulong dstB = kv_blk_byte(to, kh, dim);
    const ulong srcB = kv_blk_byte(from, kh, dim);
    kCodes[dstB] = kCodes[srcB];
    vCodes[dstB] = vCodes[srcB];
    if (i < 2) {
      kScales[ulong(to) * 2 + i] = kScales[ulong(from) * 2 + i];
      vScales[ulong(to) * 2 + i] = vScales[ulong(from) * 2 + i];
    }
  }
}
