// Single-dispatch fused GDN decode kernel (conv+SiLU, q/k RMSNorm, gates,
// compact bfloat tape, lazy pending fold into fp32 state S, exact row-by-row
// delta recurrence along StepTree paths, and gated output RMSNorm).
//
// Design: 1 dispatch per GDN layer (30 vs 90), 32 threadgroups (1 per value head),
// double-buffered bfloat conv state, compact bfloat tape (zero extra RAM),
// threadgroup staging for q/k/v/pending/o, and vectorized float4/bfloat4
// 4-lanes-per-row quad_sum recurrence. Because every row advances fp32 state S
// through the exact same gdn_advance_f4 arithmetic as pending fold, multi-row
// verify trees are 100% bit-identical to 1-row greedy (spec == greedy).
//
// Rollback: the state and the conv history are stored as of the last committed
// row. A step first folds the rows the previous step accepted (from that step's
// tape), stores the result, and then runs its own rows into a new tape without
// storing them.
//
// P rows: [rows][12288] bf16 projection (qkv 8192 | z 4096); BA rows: [rows][64] (beta 32 | alpha 32).
#include <metal_stdlib>
#include "../src/kernel_args.h"
using namespace metal;

constant constexpr uint kGdnHeadDim = 128;
constant constexpr uint kGdnKeyHeads = 16;
constant constexpr uint kGdnValHeads = 32;
constant constexpr uint kGdnConvDim = 8192;
constant constexpr float kGdnEps = 1e-6f;
constant constexpr float kGdnLog2e = 1.44269504089f;

// Compact bfloat tape byte offsets inside st.tape[0/1]:
//   inputs: bfloat[16][8192]  @ 0         (262,144 B)
//   k:      bfloat[16][2048]  @ 262,144   ( 65,536 B)
//   v:      bfloat[16][4096]  @ 327,680   (131,072 B)
//   decay:  float[16][32]     @ 458,752   (  2,048 B)
//   beta:   bfloat[16][32]    @ 460,800   (  1,024 B)
constant constexpr ulong kTapeOffInputs = 0;
constant constexpr ulong kTapeOffK = 262144;
constant constexpr ulong kTapeOffV = 327680;
constant constexpr ulong kTapeOffDecay = 458752;
constant constexpr ulong kTapeOffBeta = 460800;
static_assert(kTapeOffBeta + 16 * kGdnValHeads * sizeof(bfloat) == kGdnTapeBytes, "the tape fills its buffer");

inline float gdn_sigm(float x) { return 1.f / (1.f + fast::exp2(-kGdnLog2e * x)); }
inline float gdn_silu(float x) { return x / (1.f + fast::exp2(-kGdnLog2e * x)); }

// 4-tap causal conv + bf16 round + SiLU + bf16 round for 4 contiguous channels.
inline bfloat4 gdn_conv4_silu(float4 x0, float4 x1, float4 x2, float4 cur,
                              device const float *w, uint cBase) {
#pragma clang fp reassociate(off)
  const float4 wt0 = ((device const float4 *)(w + (cBase + 0) * 4))[0];
  const float4 wt1 = ((device const float4 *)(w + (cBase + 1) * 4))[0];
  const float4 wt2 = ((device const float4 *)(w + (cBase + 2) * 4))[0];
  const float4 wt3 = ((device const float4 *)(w + (cBase + 3) * 4))[0];
  const float4 w0 = float4(wt0.x, wt1.x, wt2.x, wt3.x);
  const float4 w1 = float4(wt0.y, wt1.y, wt2.y, wt3.y);
  const float4 w2 = float4(wt0.z, wt1.z, wt2.z, wt3.z);
  const float4 w3 = float4(wt0.w, wt1.w, wt2.w, wt3.w);
  const float4 acc = ((x0 * w0 + x1 * w1) + x2 * w2) + cur * w3;
  return bfloat4(bfloat(gdn_silu(float(bfloat(acc.x)))), bfloat(gdn_silu(float(bfloat(acc.y)))),
                 bfloat(gdn_silu(float(bfloat(acc.z)))), bfloat(gdn_silu(float(bfloat(acc.w)))));
}

// Advances one 128-element fp32 state row (4 lanes per row, 8 float4s per lane
// at offsets j*16 + sl*4) by one token using bfloat4 keys staged in TG memory.
// Exact same arithmetic for both pending fold and current-step rows.
inline void gdn_advance_f4(thread float4 (&s)[8], threadgroup const bfloat4 *kp, float v, float d, float beta,
                           uint sl) {
#pragma clang fp reassociate(off)
  bfloat4 kk[8];
  float4 a0 = float4(0.f), a1 = float4(0.f);
  for (uint j = 0; j < 8; j += 2) {
    kk[j] = kp[j * 4 + sl];
    kk[j + 1] = kp[(j + 1) * 4 + sl];
    a0 = fma(s[j], float4(kk[j]), a0);
    a1 = fma(s[j + 1], float4(kk[j + 1]), a1);
  }
  const float4 a = a0 + a1;
  const float dl = fma(-d, quad_sum((a.x + a.y) + (a.z + a.w)), v) * beta;
  for (uint j = 0; j < 8; ++j) s[j] = fma(s[j], d, float4(kk[j]) * dl);
}

template <uint Rows, bool StagePrev = true>
struct GdnShared {
  bfloat queries[Rows * kGdnHeadDim];
  bfloat keys[Rows * kGdnHeadDim];
  bfloat values[Rows * kGdnHeadDim];
  bfloat rows[Rows * kGdnHeadDim];
  float decay[Rows];
  bfloat beta[Rows];
  bfloat pKeys[(StagePrev ? Rows : 1) * kGdnHeadDim];
  bfloat pValues[(StagePrev ? Rows : 1) * kGdnHeadDim];
  float pDecay[StagePrev ? Rows : 1];
  bfloat pBeta[StagePrev ? Rows : 1];
};

template <uint Rows, uint Simdgroups, bool StagePrev = true>
inline void gdn_fused_impl(device float *S, device const bfloat *convIn, device bfloat *convOut,
                           device const uchar *prevTape, device uchar *stepTape, device const float *P,
                           device const float *BA, device const float *ssmConv, device const float *ssmA,
                           device const float *dtBias, device const float *ssmNorm, device float *hOut,
                           device bfloat *hOutBf, constant StepTree &step, uint tv, uint sg, uint lane,
                           threadgroup GdnShared<Rows, StagePrev> &sh) {
  static_assert((Rows == 8 || Rows == 16) && Simdgroups == 8, "8 simdgroups per threadgroup");

  const uint h = tv & 15;
  const bool sharedWriter = tv < kGdnKeyHeads;
  const uint qBase = h * kGdnHeadDim;
  const uint kBase = 2048 + h * kGdnHeadDim;
  const uint vBase = 4096 + tv * kGdnHeadDim;

  device const bfloat *prevInputs = reinterpret_cast<device const bfloat *>(prevTape + kTapeOffInputs);
  device const bfloat *prevK = reinterpret_cast<device const bfloat *>(prevTape + kTapeOffK);
  device const bfloat *prevV = reinterpret_cast<device const bfloat *>(prevTape + kTapeOffV);
  device const float *prevDecay = reinterpret_cast<device const float *>(prevTape + kTapeOffDecay);
  device const bfloat *prevBeta = reinterpret_cast<device const bfloat *>(prevTape + kTapeOffBeta);

  device bfloat *stepInputs = reinterpret_cast<device bfloat *>(stepTape + kTapeOffInputs);
  device bfloat *stepK = reinterpret_cast<device bfloat *>(stepTape + kTapeOffK);
  device bfloat *stepV = reinterpret_cast<device bfloat *>(stepTape + kTapeOffV);
  device float *stepDecay = reinterpret_cast<device float *>(stepTape + kTapeOffDecay);
  device bfloat *stepBeta = reinterpret_cast<device bfloat *>(stepTape + kTapeOffBeta);

  // 3 carried conv history rows after folding step.fold rows from prevTape.
  device const bfloat *histPtr[3];
  for (uint j = 0; j < 3; ++j) {
    const uint src = step.fold + j;
    histPtr[j] = src < 3 ? (convIn + ulong(src) * kGdnConvDim)
                         : (prevInputs + ulong(step.folded[src - 3]) * kGdnConvDim);
  }

  // Write carried conv state to disjoint convOut buffer.
  if (sg < 3) {
    const ulong dstOff = ulong(sg) * kGdnConvDim;
    ((device bfloat4 *)(convOut + dstOff + vBase))[lane] = ((device const bfloat4 *)(histPtr[sg] + vBase))[lane];
    if (sharedWriter) {
      ((device bfloat4 *)(convOut + dstOff + qBase))[lane] = ((device const bfloat4 *)(histPtr[sg] + qBase))[lane];
      ((device bfloat4 *)(convOut + dstOff + kBase))[lane] = ((device const bfloat4 *)(histPtr[sg] + kBase))[lane];
    }
  }

  // Phase 1a: Load pending accepted rows from prevTape into threadgroup memory (when StagePrev).
  if constexpr (StagePrev) {
    if (sg < step.fold) {
      const uint prow = step.folded[sg];
      ((threadgroup bfloat4 *)(sh.pKeys + sg * kGdnHeadDim))[lane] =
          ((device const bfloat4 *)(prevK + ulong(prow) * 2048 + h * kGdnHeadDim))[lane];
      ((threadgroup bfloat4 *)(sh.pValues + sg * kGdnHeadDim))[lane] =
          ((device const bfloat4 *)(prevV + ulong(prow) * 4096 + tv * kGdnHeadDim))[lane];
      if (lane == 0) {
        sh.pDecay[sg] = prevDecay[prow * kGdnValHeads + tv];
        sh.pBeta[sg] = prevBeta[prow * kGdnValHeads + tv];
      }
    }
  }

  // Phase 1b: Conv+SiLU, q/k RMSNorm, gates, stepTape write for current step's rows.
  for (uint tok = sg; tok < step.rows; tok += Simdgroups) {
    const auto loadTap = [&](int b, uint chanBase) -> float4 {
      if (b >= 0) return ((device const float4 *)(P + ulong(b) * 12288 + chanBase))[lane];
      return float4(((device const bfloat4 *)(histPtr[uint(3 + b)] + chanBase))[lane]);
    };

    const int b1 = tree_back(step, tok, 1);
    const int b2 = tree_back(step, tok, 2);
    const int b3 = tree_back(step, tok, 3);

    // Q conv + RMSNorm
    {
      const float4 qCur = ((device const float4 *)(P + ulong(tok) * 12288 + qBase))[lane];
      if (sharedWriter)
        ((device bfloat4 *)(stepInputs + ulong(tok) * kGdnConvDim + qBase))[lane] = bfloat4(qCur);
      const bfloat4 qConv = gdn_conv4_silu(loadTap(b3, qBase), loadTap(b2, qBase), loadTap(b1, qBase), qCur,
                                           ssmConv, qBase + lane * 4);
      const float4 qf = float4(qConv);
      const float qInv = rsqrt(simd_sum(dot(qf, qf)) / 128.f + kGdnEps);
      const bfloat4 qNorm = bfloat4(bfloat(float(bfloat(qf.x * qInv)) * 0.0078125f),
                                    bfloat(float(bfloat(qf.y * qInv)) * 0.0078125f),
                                    bfloat(float(bfloat(qf.z * qInv)) * 0.0078125f),
                                    bfloat(float(bfloat(qf.w * qInv)) * 0.0078125f));
      ((threadgroup bfloat4 *)(sh.queries + tok * kGdnHeadDim))[lane] = qNorm;
    }

    // K conv + RMSNorm
    {
      const float4 kCur = ((device const float4 *)(P + ulong(tok) * 12288 + kBase))[lane];
      if (sharedWriter)
        ((device bfloat4 *)(stepInputs + ulong(tok) * kGdnConvDim + kBase))[lane] = bfloat4(kCur);
      const bfloat4 kConv = gdn_conv4_silu(loadTap(b3, kBase), loadTap(b2, kBase), loadTap(b1, kBase), kCur,
                                           ssmConv, kBase + lane * 4);
      const float4 kf = float4(kConv);
      const float kInv = rsqrt(simd_sum(dot(kf, kf)) / 128.f + kGdnEps);
      const bfloat4 kNorm = bfloat4(bfloat(float(bfloat(kf.x * kInv)) * 0.08838834765f),
                                    bfloat(float(bfloat(kf.y * kInv)) * 0.08838834765f),
                                    bfloat(float(bfloat(kf.z * kInv)) * 0.08838834765f),
                                    bfloat(float(bfloat(kf.w * kInv)) * 0.08838834765f));
      ((threadgroup bfloat4 *)(sh.keys + tok * kGdnHeadDim))[lane] = kNorm;
      if (sharedWriter) ((device bfloat4 *)(stepK + ulong(tok) * 2048 + h * kGdnHeadDim))[lane] = kNorm;
    }

    // V conv
    {
      const float4 vCur = ((device const float4 *)(P + ulong(tok) * 12288 + vBase))[lane];
      ((device bfloat4 *)(stepInputs + ulong(tok) * kGdnConvDim + vBase))[lane] = bfloat4(vCur);
      const bfloat4 vConv = gdn_conv4_silu(loadTap(b3, vBase), loadTap(b2, vBase), loadTap(b1, vBase), vCur,
                                           ssmConv, vBase + lane * 4);
      ((device bfloat4 *)(stepV + ulong(tok) * 4096 + tv * kGdnHeadDim))[lane] = vConv;
      ((threadgroup bfloat4 *)(sh.values + tok * kGdnHeadDim))[lane] = vConv;
    }

    if (lane == 0) {
      const float b = BA[tok * 64 + tv];
      const float al = BA[tok * 64 + 32 + tv];
      const bfloat bet = bfloat(gdn_sigm(b));
      const float xa = float(bfloat(al + dtBias[tv]));
      const float sp =
          float(bfloat(max(xa, 0.f) + fast::log2(1.f + fast::exp2(-kGdnLog2e * fabs(xa))) * 0.69314718056f));
      const float dec = fast::exp(ssmA[tv] * sp);
      sh.beta[tok] = bet;
      sh.decay[tok] = dec;
      stepBeta[tok * kGdnValHeads + tv] = bet;
      stepDecay[tok * kGdnValHeads + tv] = dec;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: Exact row-by-row fp32 recurrence (4 lanes per state row, 8 rows/simdgroup).
  {
    constexpr uint Batches = 16 / Simdgroups;
    const uint sub = lane >> 2;
    const uint sl = lane & 3;
    const uint sHeadBase = tv * (kGdnHeadDim * kGdnHeadDim);
    const uint kHeadBase = h * kGdnHeadDim;
    const uint vHeadBase = tv * kGdnHeadDim;
    for (uint batch = 0; batch < Batches; ++batch) {
      const uint i = (batch * Simdgroups + sg) * 8 + sub;
      device float4 *row4 = (device float4 *)(S + (sHeadBase + i * kGdnHeadDim));
      float4 s[8];
      for (uint j = 0; j < 8; ++j) s[j] = row4[j * 4 + sl];

      if (step.fold > 0) {
        for (uint f = 0; f < step.fold; ++f) {
          if constexpr (StagePrev) {
            threadgroup const bfloat4 *kp = (threadgroup const bfloat4 *)(sh.pKeys + f * kGdnHeadDim);
            gdn_advance_f4(s, kp, float(sh.pValues[f * kGdnHeadDim + i]), sh.pDecay[f], float(sh.pBeta[f]), sl);
          } else {
            const uint prow = step.folded[f];
            device const bfloat4 *kp = (device const bfloat4 *)(prevK + (prow * 2048u + kHeadBase));
            const float v = float(prevV[prow * 4096u + vHeadBase + i]);
            const float d = prevDecay[prow * kGdnValHeads + tv];
            const float beta = float(prevBeta[prow * kGdnValHeads + tv]);
            {
#pragma clang fp reassociate(off)
              bfloat4 kk[8];
              float4 a0 = float4(0.f), a1 = float4(0.f);
              for (uint j = 0; j < 8; j += 2) {
                kk[j] = kp[j * 4 + sl];
                kk[j + 1] = kp[(j + 1) * 4 + sl];
                a0 = fma(s[j], float4(kk[j]), a0);
                a1 = fma(s[j + 1], float4(kk[j + 1]), a1);
              }
              const float4 a = a0 + a1;
              const float dl = fma(-d, quad_sum((a.x + a.y) + (a.z + a.w)), v) * beta;
              for (uint j = 0; j < 8; ++j) s[j] = fma(s[j], d, float4(kk[j]) * dl);
            }
          }
        }
        for (uint j = 0; j < 8; ++j) row4[j * 4 + sl] = s[j];
      }

      int at = -1;
      for (uint r = 0; r < step.rows; ++r) {
        const uint depth = step.depth[r];
        if ((depth ? int(step.path[r][depth - 1]) : -1) != at) {
          for (uint j = 0; j < 8; ++j) s[j] = row4[j * 4 + sl];
          for (uint pd = 0; pd < depth; ++pd) {
            const uint prow = step.path[r][pd];
            threadgroup const bfloat4 *kp = (threadgroup const bfloat4 *)(sh.keys + prow * kGdnHeadDim);
            gdn_advance_f4(s, kp, float(sh.values[prow * kGdnHeadDim + i]), sh.decay[prow], float(sh.beta[prow]), sl);
          }
        }
        {
          threadgroup const bfloat4 *kp = (threadgroup const bfloat4 *)(sh.keys + r * kGdnHeadDim);
          gdn_advance_f4(s, kp, float(sh.values[r * kGdnHeadDim + i]), sh.decay[r], float(sh.beta[r]), sl);
        }
        at = int(r);
        threadgroup const bfloat4 *qp = (threadgroup const bfloat4 *)(sh.queries + r * kGdnHeadDim);
        float4 oa0 = float4(0.f), oa1 = float4(0.f);
        for (uint j = 0; j < 8; j += 2) {
          oa0 = fma(s[j], float4(qp[j * 4 + sl]), oa0);
          oa1 = fma(s[j + 1], float4(qp[(j + 1) * 4 + sl]), oa1);
        }
        const float4 oa = oa0 + oa1;
        const float out = quad_sum((oa.x + oa.y) + (oa.z + oa.w));
        if (sl == 0) sh.rows[r * kGdnHeadDim + i] = bfloat(out);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: Gated RMSNorm per value head -> hOut [rows][4096].
  for (uint r = sg; r < step.rows; r += Simdgroups) {
#pragma clang fp reassociate(off)
    const float4 nw = ((device const float4 *)ssmNorm)[lane];
    const float4 v = float4(((threadgroup const bfloat4 *)(sh.rows + r * kGdnHeadDim))[lane]);
    const float inv = rsqrt(simd_sum(dot(v, v)) / 128.f + kGdnEps);
    const float4 z = ((device const float4 *)(P + ulong(r) * 12288 + 8192 + tv * kGdnHeadDim))[lane];
    const float n0 = float(bfloat((v.x * inv) * nw.x));
    const float n1 = float(bfloat((v.y * inv) * nw.y));
    const float n2 = float(bfloat((v.z * inv) * nw.z));
    const float n3 = float(bfloat((v.w * inv) * nw.w));
    const bfloat4 outBf = bfloat4(bfloat(n0 / (1.f + fast::exp2(-kGdnLog2e * z.x))),
                                  bfloat(n1 / (1.f + fast::exp2(-kGdnLog2e * z.y))),
                                  bfloat(n2 / (1.f + fast::exp2(-kGdnLog2e * z.z))),
                                  bfloat(n3 / (1.f + fast::exp2(-kGdnLog2e * z.w))));
    ((device float4 *)(hOut + ulong(r) * 4096 + tv * kGdnHeadDim))[lane] = float4(outBf);
    ((device bfloat4 *)(hOutBf + ulong(r) * 4096 + tv * kGdnHeadDim))[lane] = outBf;
  }
}

#define GDN_FUSED_KERNEL(Name, Rows, Simdgroups, StagePrev) \
  kernel void Name(device float *S [[buffer(0)]], device const bfloat *convIn [[buffer(1)]], \
                   device bfloat *convOut [[buffer(2)]], device const uchar *prevTape [[buffer(3)]], \
                   device uchar *stepTape [[buffer(4)]], device const float *P [[buffer(5)]], \
                   device const float *BA [[buffer(6)]], device const float *ssmConv [[buffer(7)]], \
                   device const float *ssmA [[buffer(8)]], device const float *dtBias [[buffer(9)]], \
                   device const float *ssmNorm [[buffer(10)]], device float *hOut [[buffer(11)]], \
                   device bfloat *hOutBf [[buffer(12)]], constant StepTree &step [[buffer(13)]], \
                   uint tv [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                   uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup GdnShared<Rows, StagePrev> sh; \
    gdn_fused_impl<Rows, Simdgroups, StagePrev>(S, convIn, convOut, prevTape, stepTape, P, BA, ssmConv, ssmA, \
                                                dtBias, ssmNorm, hOut, hOutBf, step, tv, sg, lane, sh); \
  }

GDN_FUSED_KERNEL(gdn_fused_r8, 8, 8, true)
GDN_FUSED_KERNEL(gdn_fused_r16, 16, 8, false)
