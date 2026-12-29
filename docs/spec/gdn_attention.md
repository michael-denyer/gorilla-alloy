# Qwen4-35B-A3B (`qwen4exp`): GDN, full attention, QSA and KV, as splash computes them

Source: `~/src/splash-pr` at `5ec5eb71` (read only, nothing run on the GPU).
Paths are relative to `runtime/` unless they start with `docs/`, `server/` or `Makefile`.
"GGUF" means the Ora 3.5bpw shards in the HF cache; the tensor types and norm statistics in
this file come from parsing their headers and the small F32 tensors (`/tmp/q4e-tools/gguf_probe.py`).

## 0. Corrections to the brief (read these first)

1. **The default KV format is INT8, not NVFP4.** `kvFormats` lists the formats a family
   *accepts* (`model/QwenHybridLayout.hpp:224-227`). Qwen4-35B-A3B accepts INT8, BF16 and NVFP4
   (`model/Qwen4Exp.hpp:219-223`). The default is INT8 in the engine (`engine/NativeArguments.hpp:57`)
   and in the server (`server/serve_options.py:808-818`, `docs/server.md:227`). No code promotes
   NVFP4 to a per-family default: a grep for `Format::Nvfp4` finds only the layout, the
   kernel-compile list (`ops/PagedAttention.cpp:105`) and the format table.
   The reference server runs `splash serve-native ... --ple-memory off --idle-release 1800`
   (from `ps`), so it uses INT8 KV, an fp32 GDN state and int8 cached states. Its model folder
   has a `draft/` directory. Inference, not checked in the engine: decode therefore runs
   speculative verify blocks (section 7).
2. **This model's attention always runs the sparse-tile kernel.** `kvLayout()` sets
   `reads = SelectedBlocks` whenever the model has an indexer (`model/QwenHybridLayout.hpp:386-396`).
   `PagedAttention::plan` takes `sparse` from that (`ops/PagedAttention.cpp:30,352`). Below the QSA
   threshold the tile runs with no block list, which means every history block
   (`model/Qwen4ExpTarget.cpp:534-541`, `metal/kernels/common/sparse_attention_tile.h:87,389`).
   The kernel to replicate is therefore `sparse_attention_tile.h`, not the dense page loop in
   `paged_attention_tile.h`; only the split reduce is shared.
3. **`attentionNormMean` (1.490) is not part of the forward pass.** Only the safetensors loader reads
   it, to tell whether a checkpoint stores norms as `w` or as `w-1` (`model/SafetensorsImage.cpp:1337-1364`).
   The GGUF path loads `attn_q_norm` and `attn_k_norm` with factor 1.0, as stored
   (`model/GgufImage.cpp:211-219,700`). The GGUF values are already the multipliers: the
   per-layer means are 1.297/1.289 for layer 3 q/k and 1.510/1.566 for layer 39
   (measured). Use them directly as the norm weights.
4. ShortConvolution (`ops/ShortConvolution.*`, `short_convolution_row.h`) and DenseAttention are
   not on this model's GDN or attention path. The GDN convolution is `gdn_conv_silu`
   (`metal/kernels/common/gdn_primitives.h:64-72`). ShortConvolution's callers are Inkling 2, `MoE.cpp`
   and `BlockResidualMix.cpp`; the only caller of `MoE::addCombineConvolution` is `Inkling2LoopTarget.cpp`,
   and no `Qwen4*`/`QwenTarget*` file names ShortConvolution or BlockResidual (grep). DenseAttention's
   callers are the vision towers. I did not trace the MoE path itself here.

## 1. Notation and global conventions

- `bf16(x)`: fp32 to bfloat16, round to nearest even. `GDN.hpp:60-63` states this for the state;
  RNE is assumed for every other `bfloat(...)` cast. `f32(b)` widens exactly.
- All arithmetic is fp32 unless stated otherwise. **Kernels build with Metal fast math**: the
  production flags are `-std=metal4.0 -O3` with no `-fno-fast-math` (`Makefile:64`), and
  `metal/kernels/common/kv_nvfp4.h:22-26` says so. So `exp`, `exp2`, `log2`, `rsqrt`, `/`, `cos`
  and `sin` are the fast variants, and `a*b+c` may be contracted to FMA, except inside the
  blocks marked `#pragma clang fp reassociate(off)`.
- `sigmoid(x) = 1 / (1 + exp2(-1.44269504089 * x))` and
  `silu(x) = x / (1 + exp2(-1.44269504089 * x))` (`metal/kernels/common/activation.h:8-16`).
- RMS epsilon: `eps = 1e-6` (`metal/abi/ExecutionGeometry.h:105`, `rms_inverse.h:6`). The GGUF states
  `layer_norm_rms_epsilon = 9.99999997e-07` (measured).
- Layer `l` is full attention iff `(l+1) % 4 == 0`: layers 3, 7, ..., 39 (`QwenHybridLayout.hpp:236-238`).
  The other 30 layers are GDN.
- Each mixer reads its input row `x[2048]` (bf16) from the hyper-connection mix before it, and its output
  projection writes a bf16 branch row `y[2048]`, which the combine adds into the fp32 streams in the Splash
  reference (and decode; gorilla-alloy chunked prefill uses BF16 residual streams, matching Splash `auto`)
  (`model/Qwen4ExpTarget.cpp:273-289,367`; branch is 2 bytes per element, `model/Qwen4Steps.cpp:113`).
  The HC mix, PLE and MoE are out of scope here.
- Projections (`attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`, `attn_q/k/v`, `attn_output`) take bf16
  activations, use dequantized GGUF weights and accumulate in fp32. They write bf16 unless a projection
  is marked fp32 (`ops/Weights.hpp:142-147`). Only the indexer projections are marked fp32 here
  (`model/Qwen4Exp.cpp:54-56`).
  GGUF weight types (measured): `attn_qkv_gate` IQ4_XS, `ssm_beta_alpha` Q8_0, `ssm_out` Q5_K,
  `attn_q` IQ4_XS, `attn_k` Q5_K, `attn_v` Q6_K, `attn_output` Q5_K, `indexer.q_proj`/`k_proj` BF16.
  Every small vector (`ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, all norms) is F32.
- Activations stay bf16 for this model: `.activations = Int8Activations::Off` (`model/Qwen4Exp.hpp:216-218`),
  and the INT8-query attention path is disabled twice over (`ops/PagedAttention.cpp:452`: `!sparse && ...On`).

## 2. GDN layer, decode of one token

Shapes: `Hk = 16` key heads, `Hv = 32` value heads, `D = 128`, `C = 8192 = (2*16+32)*128`.

### 2.1 Weights as loaded (GGUF order vs splash's internal order)

- llama.cpp's GGUF stores value heads **tiled**: GGUF value head `t` (0..31) belongs to key head
  `t % 16`. Splash regroups rows on load into **grouped** order, `g = kh*2 + j` with GGUF head
  `t = j*16 + kh`. It applies this to the v part of `attn_qkv_gate`, the z part, beta, alpha, the
  value channels of `ssm_conv1d`, `ssm_a` and `ssm_dt.bias` (`model/GgufImage.cpp:555-557,711-718`;
  permutation `model/GgufPreparation.cpp:34-53`, `model/GgufImage.hpp:34-45`). It writes the GDN
  output back in tiled order (`model/QwenTargetLoader.hpp:43`, flag `GDN_TILED_HEADS` `ops/GDN.cpp:22-24`,
  position `gdn_primitives.h:102-106`), so `ssm_out`'s input columns are used as stored.
  **A re-implementation that works in GGUF order needs no permutation: value head `t` uses
  q/k head `t % 16`, and every per-value-head tensor and output slot is indexed by `t`.**
  The rest of this section uses GGUF order.
- `attn_qkv_gate` [12288 out x 2048 in] is a fused tensor. Rows 0..8191 are the conv input `qkv`, rows
  8192..12287 are `z` (`model/GgufImage.cpp:236-246,708-712`). Within `qkv`, `q` is rows 0..2047 (key
  head `h` at `h*128`), `k` is rows 2048..4095, and `v` is rows 4096..8191 (value head `t` at `4096+t*128`).
- `ssm_beta_alpha` [64 x 2048]: rows 0..31 are beta logits and rows 32..63 are alpha logits, per value head
  (`model/GgufImage.cpp:375-420,713-715`). Both halves are Q8_0, so they go through the quantized
  projection like the other rows, with bf16 output.
- Splash packs one projection row of width 12544: `[qkv 8192 | z 4096 | b 32 | a 32 | pad]`
  (`model/QwenTargetLoader.cpp:8-22,40`; offsets `metal/kernels/common/gdn_decode.h:159-160`,
  `ops/GDN.cpp:93-97`). **All of `qkv`, `z`, `b` and `a` are rounded to bf16 in that row.**
- `ssm_conv1d` [4 taps x 8192 channels], `w[c][tap]` at `c*4+tap`. Tap 3 is the current token
  (`gdn_primitives.h:65-72`, `gdn_decode.h:209-213`). It is loaded as bf16, which the loader requires to be
  exact (`model/GgufImage.cpp:425-430`, `model/GgufPreparation.cpp:734-742`). The GGUF values are bf16-exact (measured).
- `ssm_dt.bias[32]`: bf16, also required exact (`GgufImage.cpp:718`). Measured exact.
- `ssm_a[32]`: F32 as stored (`GgufImage.cpp:717`). It already holds `-exp(A_log)` and is negative
  (measured −237.2 to −0.0048 in layer 0), and the kernel multiplies it straight into the exponent.
- `ssm_norm[128]`: F32, shared by all value heads, used as stored (`GgufImage.cpp:719`; no +1: measured
  means 0.95 in layer 0 and 1.30 in layer 38, bf16-exact).
- `ssm_out` [2048 out x 4096 in], used as stored (`GgufImage.cpp:720`).

### 2.2 Persistent state per GDN layer (per sequence)

```text
conv_state : bf16[3][8192]     # raw packed conv inputs (qkv part, pre-conv) of tokens t-3, t-2, t-1; row 0 oldest
S          : fp32[32][128][128] # S[t][i][j]: value head t, value dim i (row), key dim j (column)
```

`model/QwenHybridLayout.hpp:399-407`, `ops/GDN.cpp:79-84`, cell indexing `gdn_decode.h:420-422`.
Default fp32; `--state-format bf16` stores bf16 (RNE on store, fp32 math; `ops/GDN.hpp:60-64`,
`server/serve_options.py:821-831`). A fresh sequence starts with zeros (the prefill's input cells).
The UNKNOWN list records that I did not read the zero-fill site.

Splash stores the state *before* a step's rows plus a "tape" of the rows, and the next step folds the
accepted rows in first (`gdn_decode.h:40-46`, `gdn_decode.h:413-437`). The fold uses the same
`advance` arithmetic as below, so with an fp32 state this is bit-identical to storing `S_t` after every
token. With a bf16 state, `S` is rounded to bf16 once per stored step.

### 2.3 Per-token computation

The input is `P = bf16(x @ W_packed^T)`, one row of 12352 used values. Let
`pq = P[0:2048]`, `pk = P[2048:4096]`, `pv = P[4096:8192]`, `z = P[8192:12288]`, `b = P[12288:12320]`,
`a = P[12320:12352]`.

**(a) Causal conv + SiLU, per channel `c` of 8192** (`gdn_primitives.h:65-72`, used at `gdn_decode.h:213-220`):

```text
hist = [conv_state[0], conv_state[1], conv_state[2], P[0:8192]]      # tap 0..3, oldest first
acc  = 0.0f; for tap in 0..3: acc += f32(hist[tap][c]) * f32(w[c][tap])   # tap order; no reassociate(off) here, so fast math may contract/reorder
u[c] = bf16( silu( f32(bf16(acc)) ) )                                       # two bf16 roundings
conv_state <- [conv_state[1], conv_state[2], P[0:8192]]                     # next step's history
```

q, k and v all go through this step (`u` = `uq | uk | uv`).

**(b) q/k normalisation, per key head `h` (128 dims)** (`gdn_decode.h:225-236`). This is RMS, not a plain
L2 norm:

```text
sq = sum_d uq[h][d]^2          # four simd_sum of 32 lanes, the four partials added g=0..3
qs = rsqrt(sq/128 + 1e-6)
q[h][d] = bf16( f32(bf16(uq[h][d]*qs)) * 0.0078125 )        # 1/128
ks = rsqrt(sum_d uk[h][d]^2 /128 + 1e-6)
k[h][d] = bf16( f32(bf16(uk[h][d]*ks)) * 0.08838834765 )    # 1/sqrt(128)
```

This equals `l2norm(q)/sqrt(128)` and `l2norm(k)` up to the epsilon: in L2 terms the epsilon is
`128*1e-6` on the squared norm. I did not check what any reference implementation uses.

**(c) Gates, per value head `t`** (`gdn_primitives.h:74-97`):

```text
beta[t]  = bf16( sigmoid( f32(b[t]) ) )
xa       = bf16( f32(a[t]) + f32(dt_bias[t]) )
sp       = bf16( max(xa,0) + log2(1 + exp2(-1.44269504089*|xa|)) * 0.69314718056 )   # softplus, rounded to bf16
decay[t] = exp( ssm_a[t] * f32(sp) )          # fp32, fast exp; ssm_a < 0, so decay is in (0,1]
```

`g = ssm_a * softplus(a + dt_bias)`; `decay = exp(g)`; `beta = sigmoid(b)`.

**(d) Delta-rule update and read, per value head `t`, key head `h = t % 16` (GGUF order)**
(`gdn_decode.h:329-342,356-368`, the direct path for a lone row or a chain of at most 4 rows, `:283,607`):

```text
for each value row i in 0..127:
    v_i    = f32(uv[t][i])                       # bf16 value
    dot    = rowdot(S[t][i][:], k[h][:])         # order below
    delta  = fma(-decay[t], dot, v_i) * f32(beta[t])     # (v - d*S k) * beta, using undecayed S
    for j: S[t][i][j] = fma(S[t][i][j], decay[t], f32(k[h][j]) * delta)   # k*delta rounded, then fused
    o[t][i] = bf16( rowdot(S_new[t][i][:], q[h][:]) )   # read after the update
```

This is `S = d*S + beta*(v - d*S*k) k^T`, then `o = S q`, with one rounding of the state per element
(`gdn_decode.h:329-334`). The comment there notes that rounding `d*S` instead was 1.4 to 2.9 times worse.

`rowdot(s, x)` (`gdn_decode.h:302-327`, lane map `metal/kernels/common/sgmatrix.h:15-21`) runs with
`reassociate(off)` and has a fixed order. For `f in {0,2,4,6}` and `p in {0,1,2,3}`:
`A[f][p] = fma-chain over s=0,1,2,3 (start 0.0) of s_[8(p+4s)+f]*x_[8(p+4s)+f]`, and `B[f][p]` is the
same chain for column `+1`. Then `X_f = (A[f][0]+A[f][1]) + (A[f][2]+A[f][3])`,
`Y_f` is formed the same way from `B`, and `v_f = X_f + Y_f`.
The result is `(v_0 + v_2) + (v_4 + v_6)`.

**(e) Gated RMSNorm, per value head `t`** (`gdn_decode.h:517-552`; prefill equivalent `gdn_primitives.h:113-139`):

```text
tot  = sum over g=0..3 of simd_sum_{32 lanes}( f32(o[t][32g+lane])^2 )
inv  = rsqrt(tot/128 + 1e-6)
n[d] = bf16( (f32(o[t][d]) * inv) * ssm_norm[d] )           # F32 weight
h_out[t*128 + d] = bf16( f32(n[d]) / (1 + exp2(-1.44269504089 * f32(z[t*128+d]))) )   # sigmoid gate (gdnSigmoidGate)
```

The gate is `sigmoid(z)` for Qwen4 (`model/QwenHybridLayout.hpp:61-63`, `model/Qwen4Exp.hpp:184`;
Qwen3.5 uses `silu(z)`). The output slot is GGUF value head `t` (tiled, section 2.1).

**(f) Output:** `y = bf16(h_out[4096] @ W_ssm_out^T)` (`model/QwenTarget.cpp:356-359`).

## 3. Full-attention layer, decode of one token at position `p`

Shapes: 16 query heads, 2 KV heads (GQA group of 8: query head `qh` uses KV head `qh/8`,
`metal/kernels/common/attention_qkv_prepare.h:85`), head dim 256, 64 rotated dims (32 pairs).

### 3.1 Projections and packed layout

`R = bf16(x @ [W_q; W_k; W_v]^T)` is a 9216-wide row (`model/QwenTargetLoader.cpp:24-33`). `attn_q` is
loaded as stored with 8192 rows (`model/GgufImage.cpp:696`). The gate is **interleaved per head**
(`attentionGatesAfterQueries = false`, `QwenHybridLayout.hpp:68-76`):

```text
R[qh*512 + 0..255]   = q of head qh       R[qh*512 + 256..511] = gate of head qh      (qh = 0..15)
R[8192 + kh*256 + d] = k of KV head kh    R[8704 + kh*256 + d] = v of KV head kh
```

(`attention_qkv_prepare.h:41-43,58-64`, gate read `metal/kernels/common/attention_gate.h:31-35`).

### 3.2 q/k RMSNorm and RoPE, per head (`attention_qkv_prepare.h:63-82`)

```text
inv   = rsqrt( (sum of 8 per-simdgroup simd_sums, added in order) / 256 + 1e-6 )   # rms_inverse.h:28-43
nrm[d]= bf16( (f32(src[d]) * inv) * w[d] )        # w = attn_q_norm or attn_k_norm (F32, as stored)
for i in 0..31:                                   # NeoX half-split over the first 64 dims
    out[i]    = bf16( f32(nrm[i])*cos_i - f32(nrm[i+32])*sin_i )
    out[i+32] = bf16( f32(nrm[i+32])*cos_i + f32(nrm[i])*sin_i )
out[64..255] = nrm[64..255]                       # not rotated
```

V is **not** normalised or rotated: the raw bf16 `R` value is stored (`attention_qkv_prepare.h:64,93`).
K is stored post-norm and post-RoPE. The current token's K/V are written to the cache before the
attention reads it, so the token attends to itself (`attention_qkv_prepare.h:20-24`).

RoPE tables (`metal/kernels/common/target_rope.h:12-16`, `metal/kernels/shared/rope.metal:56-79`):

```text
inv_freq[i] = 1.0f / f32( pow((double)1e7f, (double)(f32(i)/32.0f)) )   i = 0..31   # model/RopeScaling.hpp:74-79
angle_i     = f32(pos[i % 3]) * inv_freq[i]          # interleaved M-RoPE: pair i takes axis i%3
cos_i, sin_i = cos(angle_i), sin(angle_i)            # fp32, Metal fast-math cos/sin; times scale 1 (no YaRN)
```

The power is computed in double and rounded once, because `pow` in fp32 is not correctly rounded
(`model/RopeScaling.hpp:39-50`). For text, `pos = (p, p, p)`, where `p` is the 0-based token index
(`model/Runtime.cpp:1006-1030`; decode tree rows use `anchor + depth`, `rope.metal:74`). All three axes are
equal, so the GGUF's `dimension_sections [11,11,10,0]` has no effect on text. Images are out of scope.
No YaRN for this family (`yarnContextTokens = 0`, `model/Qwen4Exp.hpp:172`).

### 3.3 Attention (sparse tile, no list below the QSA threshold)

`sparse_attention_tile.h:330-508`, for one KV head and its 8 fused query rows (one token x 8 heads):

```text
history blocks: nb = ceil((p+1)/4)          # 4-token blocks 0..nb-1, entries in block order  (:78-81,389)
splits (:61-71, constants metal/abi/PagedAttention.h:94-96; cap = planner's splits, device-calibrated):
    units = ceil(nb/8); used = clamp(max(ceil(nb/48), min(32, units)), 1, cap)
    per_split = roundup8(ceil(nb/used)); split s takes entries [s*per_split, (s+1)*per_split)
for each split s, for each step of 8 blocks (32 tokens) in order:
    sc_j = f32(q_bf16 . K_j)                 # MPP matmul2d, fp32 result; K_j staged as int8 codes / bf16
    INT8: sc_j *= key_scale_j                # (:259)
    sc_j = allowed_j ? sc_j * 0.0625 : -inf  # 1/sqrt(256) (:260; paged_attention_tile.h:163); allowed = j <= p
    m_new = max(m, max_j sc_j)               # over the step's 32 tokens
    p_j   = allowed ? exp(sc_j - m_new) : 0  # fast exp (:275)
    r     = (m_new == -inf || m_new == m) ? 1 : exp(m - m_new)
    l     = l*r + sum_j p_j                  # each lane sums 8 tokens, then 4 lanes combine as (l0+l1)+(l2+l3) (:276-290)
    if any row's r != 1: O *= r              # (:484-491)
    P_j   = bf16(p_j * value_scale_j)  [INT8]  or  bf16(p_j)  [BF16/NVFP4]     (:292-296)
    O    += P . V                            # MPP, fp32 accumulate; V int8 codes / bf16 (:496)
    m = m_new
partials per split: (O_s[256], m_s, l_s)
```

Split reduce (`paged_attention_tile.h:571-599`, sparse reduce entry `metal/kernels/shared/sparse_attention.metal:268-275`):

```text
if one split:  a[d] = bf16( O_0[d] / l_0 )
else:          M = max_s m_s;  w_s = exp(m_s - M)
               num = sum_s w_s*O_s[d];  den = sum_s w_s*l_s      # sequential, split order
               a[d] = bf16( num / den )
```

Note: the denominator sums the **unrounded** fp32 `p_j`, while the numerator uses the bf16 `P_j`
(with the value scale folded in for INT8).

### 3.4 Output gate and projection

```text
g[qh*256+d] = bf16( f32(a[qh][d]) * sigmoid( f32(R[qh*512 + 256 + d]) ) )   # attention_gate.h:31-35,39
y = bf16( g[4096] @ W_attn_output^T )                                       # model/QwenTarget.cpp:439-442
```

## 4. QSA indexer (block-sparse attention)

**When it is active.** A row at 0-based position `p` has `complete = (p+1) / 4` complete blocks
(`metal/kernels/shared/block_indexer.metal:951,989`, `ops/BlockIndexer.hpp:122-129`). With
`complete <= 512` the row attends to blocks `0..complete`, which is plain causal attention
(`block_indexer.metal:844-851`). It goes sparse only when `complete > 512`, that is **p >= 2051**
(context of 2052 tokens or more including the current token). The decode step switches the selection
kernels on when any lane's `committed + laneCap` crosses that line (`model/Qwen4ExpTarget.cpp:513-516`).
**Prompts plus output under 2052 tokens never select.** They still pay for the indexer's
bookkeeping (below), which does not change any output. The GGUF states `attention.indexer.top_k = 2048`
tokens, that is 512 blocks of 4 (measured; checked at `model/GgufImage.cpp:798`).

**What runs even while dense** (`Qwen4ExpTarget.cpp:534-541`, needed for the index once past 2051):

- `kraw = bf16(x @ W_kproj^T)` (fp32 projection, BF16 weights [128 x 2048]) (`block_indexer.metal:136-150`).
- At each completed block `b` (tokens `4b..4b+3`), the block's pooled key is
  `kmean = (sum of the 4 f32(kraw) in token order)/4`, then `bf16(rope(rmsnorm(kmean)*k_norm))`, where the
  RoPE is the target's table at the block's first token, on the first 64 dims, NeoX half-split
  (`block_indexer.metal:153-205`, rotate `:77-87`, rms `:64-72`). It is stored in the page's index plane.
- The raw keys of the open block's first 1 to 3 tokens persist in the sequence state
  (`model/QwenHybridLayout.hpp:331-339`).

**Scoring and selection, once sparse.**

- `qi = x @ W_qproj^T` (fp32, [4 heads x 128]). Each head gets `bf16(rope(rmsnorm(qi_h)*q_norm))`, using the
  same table as the attention q (`block_indexer.metal:94-112`).
- `score(b) = (sum_{h=0..3} relu(qi_h . K_b)) / sqrt(128)`, with fp32 products (MPP)
  (`block_indexer.metal:480-512`).
- The row keeps the top 512 complete blocks by score, breaking ties toward the earlier block, and always
  keeps the tail block `complete` (radix select over the score bits, `block_indexer.metal:676-690,840-937`).
- A block that the row itself completes counts as complete and is scored, not forced in.
- The attention then reads only the listed blocks, with the same tile math as section 3.3 and a causal
  mask inside them (`sparse_attention_tile.h:212-252`).

## 5. KV cache formats

Pages hold 32 tokens (`SPLASH_TARGET_KV_BLOCK_TOKENS`, `metal/abi/ExecutionGeometry.h:60`). Each
(token, KV head) row has 256 dims, and values are stored token-major for this model
(`QwenHybridLayout.hpp:392`). The flag is `--kv-format int8|bf16|nvfp4`, default `int8`
(`server/serve_options.py:808-818`, `main.mm:155`). It is chosen once per runtime, at restart.
Each format changes the numbers attention sees, so each can change greedy tokens
(`docs/server.md:962-967`). The DFlash2 draft's own KV is always BF16 (`docs/server.md:977`).

### 5.1 INT8 (default) (`metal/kernels/common/attention_store.h:35-58,96-108`)

Applied per (token, KV head) row, separately to K (post-RoPE bf16) and to V (raw bf16):

```text
mx    = max_d |f32(x[d])|                                   # exact
code  = (mx == 0) ? 0 : clamp( rint( f32(x[d]) * 127.0f / mx ), -127, 127 )   # rint = ties-to-even; int8
scale = (mx == 0) ? 0.0f : mx / 127.0f                      # fp32, one per row
```

On read (section 3.3), keys enter the dot product as integer codes and the fp32 score is then multiplied
by `scale_k`. Values: `P_j = bf16(p_j * scale_v_j)` multiplies the integer codes. The effective value is
`code * mx/127`, but it is never materialised as bf16.
Caveat: `127.0f / mx` and `mx / 127.0f` are fast-math divisions (section 7B).

### 5.2 BF16 (`--kv-format bf16`)

K and V are stored as their bf16 bits (`attention_store.h:96-99`). In the tile, `sc_j` gets no key scale
and `P_j = bf16(p_j)`. This removes the quantisation, so outputs differ from INT8.

### 5.3 NVFP4 (`--kv-format nvfp4`, opt-in, the format the model was trained with) (`metal/kernels/common/kv_nvfp4.h`)

Each block of 16 consecutive dims of a (token, KV head) row, K or V, gets 16 E2M1 codes (two per byte,
dim `2j` in the low nibble) and one E4M3 scale byte. There is no global scale (`kv_nvfp4.h:7-21`).

```text
amax  = max |f32(x)| over the 16 values (simd_shuffle_xor max over 16 lanes)       # :66-77
y     = clamp(amax * (1.0f/6.0f), 2^-9, 448.0f)
E     = max(biased_exp(y), 121) - 3;  quantum = 2^(E-127)
scale = rint(y / quantum) * quantum                       # E4M3 RNE, subnormal quantum 2^-9   (:39-44)
byte  = bits(half(scale/256)) >> 7                        # E4M3 byte (:48-50); NaN/Inf in block -> 0x7F
mag   = |f32(x)|;  mid = [0.25,0.75,1.25,1.75,2.5,3.5,5.0]
code  = sum_{m=0..6} ( m odd ? mag >= mid[m]*scale : mag > mid[m]*scale )   # ties to even code (:54-60)
code |= 8 if code != 0 and sign bit of x set              # -0 -> 0
decode: value = sign * E2M1[code&7] * scale,  E2M1 = {0,0.5,1,1.5,2,3,4,6}   # exact in bf16 (:91-120)
```

The tile stages the decoded bf16 values and then runs the BF16 math (no token scales;
`sparse_attention_tile.h:431-433,464-467`).

## 6. State that persists between decode tokens (per sequence)

| What | Shape / type | Cite |
|---|---|---|
| GDN conv history, each GDN layer | bf16 `[3][8192]` raw `qkv` projection rows | `QwenHybridLayout.hpp:401-402`, `gdn_decode.h:264-272` |
| GDN recurrent state, each GDN layer | fp32 `[32][128][128]` (bf16 with `--state-format bf16`) | `QwenHybridLayout.hpp:403-405`, `GDN.hpp:60-64` |
| KV, each attention layer | per token: INT8 K, V `[2][256]` plus fp32 scale per (token, head) | section 5 |
| QSA index, each attention layer | bf16 [128] pooled key per complete block | section 4 |
| QSA pending keys, each attention layer | bf16 `[<=3][128]` raw keys of the open block | `QwenHybridLayout.hpp:331-339` |
| (outside this file) PLE conv history, HC streams | — | `QwenHybridLayout.hpp:320-328` |

Prefix-cache reuse: cached GDN states are stored as **int8 codes** by default (`--cached-states int8`;
`server/serve_options.py:835-848`, codec `metal/kernels/common/state_codec.h:3-9`). A request served from
the cache therefore need not reproduce a cold run. Use `--cached-states exact` and compare cold runs.

## 7. Precision: what can be replicated and what cannot

### 7A. Rounding points to replicate (each `bf16(...)` above)

1. Every projection output is bf16: the packed GDN row (`qkv`, `z`, beta/alpha logits), the attention
   row (q, gate, k, v), and the `ssm_out`/`attn_output` outputs. The two indexer projections are fp32.
2. GDN: conv sum → bf16 → silu → bf16. q/k: RMS-scaled → bf16 → times 1/128 or 1/sqrt(128) → bf16.
   beta → bf16. `a+dt_bias` → bf16 → softplus → bf16. `decay` stays fp32. State fp32. Read `o` → bf16.
   Normed → bf16. Gated → bf16.
3. Attention: normed q/k → bf16. RoPE output → bf16. Probabilities (times value scale) → bf16 before PV.
   Combined output → bf16. Gated output → bf16.
4. RoPE inverse frequencies computed in double then rounded to fp32, and angles as the fp32 product
   `f32(p) * inv_freq`.
5. GGUF small tensors: conv weights and dt_bias are bf16-exact F32, `ssm_a`/norms are F32 as stored.

### 7B. What source cannot pin (expect last-bit drift; treat as UNKNOWN for bit-exactness)

- **Fast math:** `exp`, `exp2`, `log2`, `rsqrt`, division, `cos`/`sin` use Metal's fast variants with
  undocumented ulp error (`Makefile:64`). This covers the gates, the softmax, the RoPE tables and the
  INT8 code division.
- **Reduction order of `simd_sum`/`simd_max`** in the GDN q/k norm, the gated norm and the attention q/k
  norm (32-lane hardware reduction). The 4- or 8-way partial order *is* fixed in source.
- **MPP `matmul2d` accumulation order** for QK and PV in the attention and for the indexer scores. The
  projection tile kernels also order their accumulation by tile; see the projections spec.
- **Attention split count:** device calibration sets it (`ops/PagedAttention.cpp:375-400,448-470`, decode
  splits listed on the device). It decides which running max each bf16 probability is rounded against
  and how the partials combine. That is more than last-bit fp32 noise.
- **Verify blocks:** the reference runs with a DFlash2 draft. A lane's chain of up to 4 rows advances
  the GDN state row by row, with the same arithmetic as single-token decode (`gdn_decode.h:283,356-368,607`).
  Longer chains and trees read through `gdn_decode_transform` (`gdn_decode.h:447-504`), which rounds
  differently (some 2^-24). Attention and projections at more rows run other kernels
  (`docs/server.md:254`). Splash's own `--verify-rows auto` lets greedy output differ run to run.
  To repeat output, the docs say to run one request at a time and compare cold runs with a fresh
  `cache_salt` (`server/serve_options.py:1252-1270`).
- **INT8 KV ties:** `rint(x*127/mx)` depends on the fast division at .5 boundaries.

## 8. Open items (UNKNOWN)

- Exact ulp behaviour of Metal fast `exp`/`exp2`/`log2`/`rsqrt`/`cos`/`sin`/division on Apple GPUs.
  Not in source. Checked `Makefile:64`, `kv_nvfp4.h:22-26`.
- `simd_sum` internal order and MPP `matmul2d` accumulation order. These are hardware/framework internals.
- The split count a given Mac picks for a decode step's attention. It comes from calibration
  (`ops/PagedAttention.cpp:375-400,448-470`); I did not trace the calibration values.
- Whether the block-list path (selection on but a row keeping every block, laneCap rows past 2051)
  is bit-identical to the no-list path: the list adds the empty tail entry, which can move the split
  partition (`sparse_attention_tile.h:61-71,87`). Not checked.
- Whether float→bfloat casts outside the GDN state store are RNE. Assumed from `GDN.hpp:61-63`; not
  separately confirmed for `bfloat(...)` in other kernels.
- Where a fresh sequence's GDN state and conv history are zeroed. I assumed zero initial state and did not
  read the allocation and clear site.
- How MPP `matmul2d` converts and multiplies bf16 queries by int8 key codes, and bf16 probabilities by
  int8 value codes (exact in fp32 or not), and its accumulation order. Framework internals.
- GGUF block dequantisation (IQ4_XS, Q5_K, Q6_K, Q8_0) and the projection tiles' order: out of scope.

## 9. Provenance of the kernel formulas

Re-read at `5ec5eb71` while writing this file: `gdn_primitives.h:64-106` (conv, gates, output head),
`gdn_decode.h:156-160,205-236,262-273,296-368,403-437,512-553,600-610` (prologue, row product, advance,
fold, chain read, scan, gated norm, direct/transform switch), `activation.h:8-16`,
`sparse_attention_tile.h:61-90,212-297`, `paged_attention_tile.h:560-599`,
`attention_qkv_prepare.h:12-40` plus the grep anchors cited in section 3.2, the `attention_store.h` and
`kv_nvfp4.h` anchors in section 5, `block_indexer.metal:64-199,476-512,676-680,840-852`, the GGUF loader
lines in section 2.1, and `RopeScaling.hpp:39-79`.
From earlier reads, not re-read at this commit: the body of `gdn_decode_transform`
(`gdn_decode.h:447-504`; only its 2^-24 comment at `:457` was re-checked), the indexer's radix select
(`block_indexer.metal:853-937`), the tile's PV loop (`sparse_attention_tile.h:330-508` apart from the
cited lines), `rope.metal:9-46` and `attention_gate.h` beyond lines 31-39.
