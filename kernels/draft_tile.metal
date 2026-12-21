// Tile-major streaming IQ4_NL & Q6_K draft kernels (exact same values as 030497a).
// Each 8-row x 128-value tile is packed in exact simdgroup lane order (from tile_lane):
//
// IQ4_NL tile (576 bytes = 64 + 512, 16-byte aligned):
//   [0..63]    half scales[32]         (one scale per lane = one 32-value sub-block)
//   [64..575]  uint qs[4][32]          (4 words per lane; word w has values 4w..4w+3 lo, 16+4w..19+4w hi)
//
// Q6_K tile (672 bytes = 64 + 128 + 256 + 224? Exact: 8 rows x 128 values):
//   Each 128-value slice is half of a 256-value Q6_K block:
//   [0..63]    half d[32]? Better: keep per-lane sc*d as half[64] (2 halves/lane: w=0..1, w=2..3) = 128 bytes!
//   [128..639] uint ql[4][32] (512 B: 4 bytes low nibble per value -> 4 bits/val x 32 = 16 bytes/lane)
//   [640..895] ushort qh[4][32] (256 B: 2 bits/val x 32 = 8 bytes/lane)
//   Total Q6_K tile = 128 + 512 + 256 = 896 bytes (128-byte aligned! Actually pack ql/qh into 640 B:
//   [0..127]    half sd0[32], sd1[32]   (precomputed float-exact? Wait: keep d[8] half + sc[64] char = 80 B?
//               No, 128 bytes is tiny: 161 MB -> 161 * (896 / 840) = 171 MB (+6% bytes, wait check if packed 6-bit is better).
//               Even better: 100% exact bytes with 0 bloat:
//   [0..15]     half d[8]        (1 per row of the 8-row tile, for this 256-block!)
//   [16..79]    char sc[64]      (2 chars per lane: w<2 and w>=2!)
//   [80..591]   uint ql[4][32]   (512 B: low 4 bits of all 32 values per lane, exact lane order!)
//   [592..847]  ushort qh[4][32] (256 B: high 2 bits of all 32 values per lane, wait: 16 bits/word = 8 vals!)
//   Total = 80 + 512 + 256 = 848 bytes (exact Q6_K is 840 bytes -> +0.9% bytes, 16-byte aligned!)
//   And even tighter: qh is 2 bits x 32 = 8 bytes = 2 uints per lane! -> 100% coalesced uint loads!
//   [0..15]     half d[8]        (16 B)
//   [16..79]    char sc[2][32]   (64 B, coalesced!)
//   [80..591]   uint ql[4][32]   (512 B, coalesced!) -> 4 bytes = 8 nibbles (4 lo + 4 hi)!
//   [592..847]  uint qh[2][32]   (256 B, coalesced!) -> 8 bytes = 32 x 2-bit codes!
//   WAIT: 848 bytes total (vs 840 bytes GGUF), 16-byte aligned, EVERY load is 128-byte coalesced!
#include <metal_stdlib>
#include "../src/quant_tables.h"

using namespace metal;

struct DraftTileArgs {
  uint K;
  uint N;
  uint batch;
  uint xStride;
  uint yStride;
  uint kSlices;
  uint splits;
};

inline uint2 dt_mma_lane(uint lane) {
  const uint qid = lane >> 2;
  return uint2((qid & 4) | ((lane >> 1) & 3), ((qid & 2) << 1) | ((lane & 1) << 1));
}

// Buffered tile-major IQ4_NL chain (float w[32], matching dense's #28 win).
inline void dt_iq4_buffered(device const uchar *W, uint rg, uint numSlices,
                            device const float *x0p, device const float *x1p,
                            uint sBegin, uint sEnd, uint lane, thread simdgroup_float8x8 &dacc) {
  for (uint s = sBegin; s < sEnd; ++s) {
    device const uchar *tile = W + (ulong(rg) * numSlices + s) * 576u;
    const float sc = float(((device const half *)tile)[lane]);
    device const uint *qs = (device const uint *)(tile + 64u);
    float w[32];
    for (uint wi = 0; wi < 4; ++wi) {
      const uint q = qs[wi * 32u + lane];
      w[4u * wi + 0] = sc * float(kIQ4NLValues[(q >>  0) & 0xFu]);
      w[4u * wi + 1] = sc * float(kIQ4NLValues[(q >>  8) & 0xFu]);
      w[4u * wi + 2] = sc * float(kIQ4NLValues[(q >> 16) & 0xFu]);
      w[4u * wi + 3] = sc * float(kIQ4NLValues[(q >> 24) & 0xFu]);
      w[16u + 4u * wi + 0] = sc * float(kIQ4NLValues[(q >>  4) & 0xFu]);
      w[16u + 4u * wi + 1] = sc * float(kIQ4NLValues[(q >> 12) & 0xFu]);
      w[16u + 4u * wi + 2] = sc * float(kIQ4NLValues[(q >> 20) & 0xFu]);
      w[16u + 4u * wi + 3] = sc * float(kIQ4NLValues[(q >> 28) & 0xFu]);
    }
    const uint k0 = s * 128u;
    for (uint j4 = 0; j4 < 16u; j4 += 4u) {
      const float4 x0 = float4(*(device const packed_float4 *)(x0p + k0 + j4));
      const float4 x1 = float4(*(device const packed_float4 *)(x1p + k0 + j4));
      for (uint jj = 0; jj < 4u; ++jj) {
        simdgroup_float8x8 m, xv;
        m.thread_elements()[0] = w[j4 + jj];
        m.thread_elements()[1] = w[j4 + jj + 16u];
        xv.thread_elements()[0] = x0[jj];
        xv.thread_elements()[1] = x1[jj];
        simdgroup_multiply_accumulate(dacc, m, xv, dacc);
      }
    }
  }
}

template <uint SG_PER_TG, uint SPLITS>
inline void draft_tile_iq4_impl(device const uchar *W, device const float *X, device float *Y,
                                DraftTileArgs a, threadgroup float *red,
                                uint tgX, uint simd, uint lane) {
  const uint2 f = dt_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint splitId = SPLITS > 1 ? (simd % SPLITS) : 0u;
  const uint rg = SPLITS > 1 ? (tgX * (SG_PER_TG / SPLITS) + (simd / SPLITS)) : (tgX * SG_PER_TG + simd);
  const uint row0 = rg * 8u;
  if (row0 >= a.N) return;
  const uint numSlices = a.K >> 7;
  const uint sBegin = SPLITS > 1 ? splitId * a.kSlices : 0u;
  const uint sEnd = SPLITS > 1 ? min(numSlices, sBegin + a.kSlices) : numSlices;

  device const float *x0p = X + ulong(min(fn, a.batch - 1u)) * a.xStride + 32u * (fm >> 1) + 16u * (fm & 1u);
  device const float *x1p = X + ulong(min(fn + 1u, a.batch - 1u)) * a.xStride + 32u * (fm >> 1) + 16u * (fm & 1u);

  simdgroup_float8x8 dacc;
  dacc.thread_elements()[0] = 0.f;
  dacc.thread_elements()[1] = 0.f;
  dt_iq4_buffered(W, rg, numSlices, x0p, x1p, sBegin, sEnd, lane, dacc);

  if (SPLITS == 1) {
    if (row0 + fm >= a.N) return;
    for (uint e = 0; e < 2; ++e) {
      const uint b = fn + e;
      if (b < a.batch) Y[ulong(b) * a.yStride + row0 + fm] = dacc.thread_elements()[e];
    }
    return;
  }

  const uint rgLocal = simd / SPLITS;
  const uint base = (rgLocal * SPLITS + splitId) * 64u + fm * 8u + fn;
  red[base] = dacc.thread_elements()[0];
  red[base + 1u] = dacc.thread_elements()[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (splitId != 0 || row0 + fm >= a.N) return;
  for (uint e = 0; e < 2; ++e) {
    const uint b = fn + e;
    if (b >= a.batch) continue;
    float sum = 0.f;
    for (uint sp = 0; sp < SPLITS; ++sp)
      sum += red[(rgLocal * SPLITS + sp) * 64u + fm * 8u + b];
    Y[ulong(b) * a.yStride + row0 + fm] = sum;
  }
}

#define DEF_DT_IQ4(NAME, SG, SP) \
  kernel void NAME(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]], \
                   device float *Y [[buffer(2)]], constant DraftTileArgs &a [[buffer(3)]], \
                   uint tgX [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
                   uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float red[SP > 1 ? SG * 64 : 1]; \
    draft_tile_iq4_impl<SG, SP>(W, X, Y, a, red, tgX, simd, lane); \
  }

DEF_DT_IQ4(draft_tile_iq4_s1, 4, 1)
DEF_DT_IQ4(draft_tile_iq4_s2, 2, 2)
DEF_DT_IQ4(draft_tile_iq4_s4, 4, 4)

// Fused gate + up + silu_mul with tile-major streaming IQ4_NL (zero float w[32] arrays!).
kernel void draft_tile_iq4_gate_up_silu(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]],
                                        device const float *X [[buffer(2)]], device float *Y [[buffer(3)]],
                                        constant DraftTileArgs &a [[buffer(4)]],
                                        uint tgX [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  const uint2 f = dt_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint rg = tgX * 4u + simd;
  const uint row0 = rg * 8u;
  if (row0 >= a.N) return;
  const uint numSlices = a.K >> 7;
  device const float *x0p = X + ulong(min(fn, a.batch - 1u)) * a.xStride + 32u * (fm >> 1) + 16u * (fm & 1u);
  device const float *x1p = X + ulong(min(fn + 1u, a.batch - 1u)) * a.xStride + 32u * (fm >> 1) + 16u * (fm & 1u);

  simdgroup_float8x8 dg, du;
  dg.thread_elements()[0] = 0.f; dg.thread_elements()[1] = 0.f;
  du.thread_elements()[0] = 0.f; du.thread_elements()[1] = 0.f;

  for (uint s = 0; s < numSlices; ++s) {
    const uint off = (rg * numSlices + s) * 576u;
    device const uchar *tg = Wg + off;
    device const uchar *tu = Wu + off;
    const float sg = float(((device const half *)tg)[lane]);
    const float su = float(((device const half *)tu)[lane]);
    device const uint *qg = (device const uint *)(tg + 64u);
    device const uint *qu = (device const uint *)(tu + 64u);
    const uint k0 = s * 128u;
    for (uint w = 0; w < 4; ++w) {
      const uint vg = qg[w * 32u + lane];
      const uint vu = qu[w * 32u + lane];
      const float4 x0 = float4(*(device const packed_float4 *)(x0p + k0 + 4u * w));
      const float4 x1 = float4(*(device const packed_float4 *)(x1p + k0 + 4u * w));
      for (uint jj = 0; jj < 4; ++jj) {
        simdgroup_float8x8 mg, mu, xv;
        mg.thread_elements()[0] = sg * float(kIQ4NLValues[(vg >> (8u * jj)) & 0xFu]);
        mg.thread_elements()[1] = sg * float(kIQ4NLValues[(vg >> (8u * jj + 4u)) & 0xFu]);
        mu.thread_elements()[0] = su * float(kIQ4NLValues[(vu >> (8u * jj)) & 0xFu]);
        mu.thread_elements()[1] = su * float(kIQ4NLValues[(vu >> (8u * jj + 4u)) & 0xFu]);
        xv.thread_elements()[0] = x0[jj];
        xv.thread_elements()[1] = x1[jj];
        simdgroup_multiply_accumulate(dg, mg, xv, dg);
        simdgroup_multiply_accumulate(du, mu, xv, du);
      }
    }
  }
  if (row0 + fm >= a.N) return;
  for (uint e = 0; e < 2; ++e) {
    const uint b = fn + e;
    if (b >= a.batch) continue;
    const float g = dg.thread_elements()[e];
    Y[ulong(b) * a.yStride + row0 + fm] = (g / (1.0f + exp(-g))) * du.thread_elements()[e];
  }
}

// Tile-major streaming Q6_K draft head (exact same values as target Q6_K head):
// Per 8-row x 128-value tile (848 bytes, 16-byte aligned):
//   [0..15]    half d[8]         (block scale for each of the 8 rows)
//   [16..79]   char sc[2][32]    (sub-block scale for w=0..1 and w=2..3 per lane)
//   [80..591]  uint ql[4][32]    (byte jj of word w has low 4 bits of val 4w+jj in lo nib, 16+4w+jj in hi nib)
//   [592..847] uint qh[2][32]    (word w/2, shift 8*jj+(w&1)*4 has 2-bit hi code of val 4w+jj in bits 0..1, +16 in 2..3)
kernel void draft_tile_q6k_head(device const uchar *W [[buffer(0)]], device const float *X [[buffer(1)]],
                                device float *Y [[buffer(2)]], constant DraftTileArgs &a [[buffer(3)]],
                                uint tgX [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint2 f = dt_mma_lane(lane);
  const uint fm = f.x, fn = f.y;
  const uint rg = tgX * 4u + simd;
  const uint row0 = rg * 8u;
  if (row0 >= a.N) return;
  const uint numSlices = a.K >> 7;
  device const float *x0p = X + ulong(min(fn, a.batch - 1u)) * a.xStride + 32u * (fm >> 1) + 16u * (fm & 1u);
  device const float *x1p = X + ulong(min(fn + 1u, a.batch - 1u)) * a.xStride + 32u * (fm >> 1) + 16u * (fm & 1u);

  simdgroup_float8x8 dacc;
  dacc.thread_elements()[0] = 0.f;
  dacc.thread_elements()[1] = 0.f;
  for (uint s = 0; s < numSlices; ++s) {
    device const uchar *tile = W + (ulong(rg) * numSlices + s) * 848u;
    const float d = float(((device const half *)tile)[fm]);
    const float s0 = d * float(((device const char *)(tile + 16u))[lane]);
    const float s1 = d * float(((device const char *)(tile + 48u))[lane]);
    device const uint *ql = (device const uint *)(tile + 80u);
    device const uint *qh = (device const uint *)(tile + 592u);
    const uint k0 = s * 128u;
    for (uint wi = 0; wi < 4u; ++wi) {
      const uint lw = ql[wi * 32u + lane];
      const uint hw = qh[(wi >> 1) * 32u + lane] >> ((wi & 1u) * 4u);
      const float4 x0 = float4(*(device const packed_float4 *)(x0p + k0 + 4u * wi));
      const float4 x1 = float4(*(device const packed_float4 *)(x1p + k0 + 4u * wi));
      for (uint jj = 0; jj < 4u; ++jj) {
        const uint lb = (lw >> (8u * jj)) & 0xFFu;
        const uint hb = (hw >> (8u * jj)) & 0xFu;
        const int v0 = int((lb & 0xFu) | ((hb & 3u) << 4)) - 32;
        const int v1 = int((lb >> 4) | ((hb >> 2) << 4)) - 32;
        simdgroup_float8x8 m, xv;
        m.thread_elements()[0] = s0 * float(v0);
        m.thread_elements()[1] = s1 * float(v1);
        xv.thread_elements()[0] = x0[jj];
        xv.thread_elements()[1] = x1[jj];
        simdgroup_multiply_accumulate(dacc, m, xv, dacc);
      }
    }
  }
  if (row0 + fm >= a.N) return;
  for (uint e = 0; e < 2; ++e) {
    const uint b = fn + e;
    if (b < a.batch) Y[ulong(b) * a.yStride + row0 + fm] = dacc.thread_elements()[e];
  }
}
