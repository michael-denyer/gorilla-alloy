# Splash spec extract: GGUF quants, DFlash2 draft, tree verification

Source: splash at `~/src/splash-pr`, commit `5ec5eb71` (clean tree),
Apache-2.0. Paths below are relative to that root unless absolute. The model is
`oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw` (rev `9ec7eff2`) with draft
`incoai/Qwen4-35B-A3B-DFlash2` (rev `c5a91526`). Everything was read only: no
GPU work, no server contact. Where splash's dequant semantics are llama.cpp's
`dequantize_row_*`, the notice is in `THIRD_PARTY_NOTICES`. The best single
executable reference for every formula below is splash's CPU test decoder
`dev/tests/engine/GgufFormatReference.hpp` (cited as **REF**).

## 0. The formats this GGUF actually holds

I parsed the GGUF headers only (CPU, read-only), using
`/tmp/q4e-spec-tools/gguf_types.py` and `/tmp/q4e-spec-tools/gguf_q4k.py`.
Shard 1 holds 911 tensors and shard 2 holds 1. `block_count` is 41: 40 target
layers plus `blk.40`, a nextn/MTP block.

| ggml id | type | where (blocks) | used for |
|---|---|---|---|
| 0 | F32 | 0..40, `output_hc_norm` | norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `ffn_gate_inp` (router), `ffn_gate_inp_shexp` |
| 8 | Q8_0 | 0..39 | `attn_v` (most), `hc_*_up`/`hc_*_down_inject`, `ssm_beta_alpha` |
| 12 | Q4_K | **40 only** | MTP block tensors |
| 13 | Q5_K | 0..39 | `attn_q/k/output`, `attn_qkv_gate` (GDN), `ssm_out`, shexp |
| 14 | Q6_K | 3..39, `output.weight` | `attn_k/v/output`, `ssm_out`, shexp, **LM head [2048 x 248320]** |
| 17 | IQ2_XS | 0..4 | routed experts |
| 18 | IQ3_XXS | 26 blocks in 0..39 | routed experts |
| 20 | IQ4_NL | shard 2 | `per_layer_token_embd` [128, 160003584] (PLE n-gram table, a gather) |
| 21 | IQ3_S | 15..34 | routed experts |
| 22 | IQ2_S | 25 blocks in 0..39 | routed experts |
| 23 | IQ4_XS | 22 blocks in 0..39 | `attn_q`, `attn_qkv_gate`, `ffn_up_shexp` |
| 30 | BF16 | 1..40, `token_embd`, `output_hc_up/down` | token table [2048 x 248320], indexer q/k proj, PLE key/value/conv |

**The target never runs `blk.40`.** Splash plans only the target's layers and
lists the nextn blocks as unused without reading them (`runtime/model/GgufImage.cpp:132-138`,
`:941-942`; block_count check `:1322`). So Q4_K is not needed to reproduce
splash's target output, but it is specified below for completeness.

## 1. Quant formats

### 1.1 Native GGUF block layouts and dequant (what a reimplementation reads)

Conventions: `f16(x)` is a little-endian IEEE half. A 256-element block is 8
groups `j = 0..7` of 32 elements `k = 0..31` (element `32j + k`). Values are
fp32. Block sizes are from `runtime/model/GgufFile.hpp:46-58`; image formats
from `runtime/metal/abi/QuantFormat.h:211-256`.

**F32 (0)**: 1 element, 4 bytes. **BF16 (30)**: 1 element, 2 bytes;
`value = float(bits << 16)`. In splash's image BF16 is 256-element blocks
with `g = 1` (`QuantFormat.h:256`; REF:620-627).

**Q8_0 (8)**: 32 elements, 34 bytes. Layout: `d:f16 | qs[32]:int8`.
`x[k] = f16(d) * qs[k]` (REF:549-554; kernel `FmtQ80`, `runtime/metal/kernels/common/quant_formats.h:229`).

**Q4_K (12)**: 256 elements, 144 bytes. Layout: `d:f16 | dmin:f16 | scales[12] | qs[128]`.
`scale_min_k4(j)` (REF:420-423) unpacks the 6-bit scale and min:

```text
if j < 4:  sc = scales[j] & 63;  mn = scales[j+4] & 63
else:      sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
           mn = (scales[j+4] >> 4)  | ((scales[j]   >> 6) << 4)
q = (qs[(j/2)*32 + k] >> (4*(j%2))) & 15
x = f16(d)*sc*q - f16(dmin)*mn
```

REF:466-477. The kernel folds this into `s = d*sc`, `m = -dmin*mn`
(`quant_formats.h:104-121`, `FmtQ4K` at `:131`).

**Q5_K (13)**: 256 elements, 176 bytes. Layout: `d:f16 | dmin:f16 | scales[12] | qh[32] | qs[128]`.
Scales are as in Q4_K.

```text
l4 = (qs[(j/2)*32 + k] >> (4*(j%2))) & 15      # qs starts at byte 48
h1 = (qh[k] >> j) & 1                          # qh starts at byte 16
x  = f16(d)*sc*(l4 + 16*h1) - f16(dmin)*mn
```

REF:501-513. Kernel `FmtQ5K` at `quant_formats.h:142`.

**Q6_K (14)**: 256 elements, 210 bytes. Layout: `ql[128] | qh[64] | scales[16]:int8 | d:f16`.
The scales sit at byte 192 and `d` at byte 208 (REF:100).

```text
n = j/4; r = j%4
l4 = (ql[64n + k + 32*(r&1)] >> (4*(r>>1))) & 15
h2 = (qh[32n + k] >> (2r)) & 3
x  = f16(d) * scales[8n + 2r + k/16] * ((l4 | h2<<4) - 32)
```

REF:514-528. Kernel `FmtQ6K` at `quant_formats.h:156` (Zero = 32).

**IQ4_NL (20)**: 32 elements, 18 bytes. Layout: `d:f16 | qs[16]`.
`code = k<16 ? qs[k]&15 : qs[k-16]>>4`, then `x = f16(d) * kIQ4NLValues[code]` (REF:490-500).

**IQ4_XS (23)**: 256 elements, 136 bytes. Layout: `d:f16 | scales_h:u16 | scales_l[4] | qs[128]`.

```text
ls = ((scales_l[j/2] >> 4*(j%2)) & 0xF) | (((scales_h >> 2j) & 3) << 4)
code from qs[16j ..] as IQ4_NL (low nibbles k<16, high nibbles k>=16)
x = f16(d) * (ls - 32) * kIQ4NLValues[code]
```

REF:478-489. Kernel `FmtIQ4XS` at `quant_formats.h:201`.

**IQ3_XXS (18)**: 256 elements, 98 bytes. Layout: `d:f16 | qs[64] (grid idx) | sas[8]:u32 (sign+scale words)`.

```text
aux = u32 at byte 66 + 4j
db  = f16(d) * (0.5 + (aux >> 28)) * 0.5
for l in 0..3:
  s  = ksigns((aux >> 7l) & 127)
  g1 = bytes(kIQ3XXSGrid[qs[8j+2l]]); g2 = bytes(kIQ3XXSGrid[qs[8j+2l+1]])   # 4 bytes each
  x[8l+i]   = db * g1[i] * (s bit i     ? -1 : 1)   i=0..3
  x[8l+4+i] = db * g2[i] * (s bit 4+i   ? -1 : 1)
```

REF:652-666. Kernel `FmtIQ3XXS` at `quant_formats.h:291` uses `d*(1+2*scale)*0.25`,
which is the same quantity.

`ksigns(idx)` is `idx | (popcount(idx) & 1) << 7` (REF:441; `quant_formats.h:271`).
Splash computes it and keeps no `ksigns_iq2xs` table.

**IQ3_S (21)**: 256 elements, 110 bytes. Layout: `d:f16 | qs[64] | qh[8] | signs[32] | scales[4]`.

```text
qs at 2+8j, qh[j] at 66+j, signs at 74+4j, sc = (scales[j/2] >> 4*(j%2)) & 0xF  (scales at 106)
db = f16(d) * (1 + 2*sc)
for l in 0..3:
  i1 = qs[2l]   | ((qh[j] << (8-2l)) & 256)
  i2 = qs[2l+1] | ((qh[j] << (7-2l)) & 256)
  x[8l+i]   = db * bytes(kIQ3SGrid[i1])[i] * (signs[l] bit i   ? -1 : 1)
  x[8l+4+i] = db * bytes(kIQ3SGrid[i2])[i] * (signs[l] bit 4+i ? -1 : 1)
```

REF:555-567. Kernel `FmtIQ3S` at `quant_formats.h:241`.

**IQ2_XS (17)**: 256 elements, 74 bytes. Layout: `d:f16 | qs[32]:u16 | scales[8]`.

```text
sc = scales[j]   (byte 66+j)
db0 = f16(d)*(0.5+(sc&0xF))*0.25  (l=0,1);  db1 = f16(d)*(0.5+(sc>>4))*0.25  (l=2,3)
for l in 0..3:
  w = u16 at 2 + 8j + 2l
  g = bytes(kIQ2XSGrid[w & 511]) (8 bytes); s = ksigns(w >> 9)
  x[8l+i] = db[l/2] * g[i] * (s bit i ? -1 : 1)   i=0..7
```

REF:678-692. Kernel `FmtIQ2XS` at `quant_formats.h:328`.

**IQ2_S (22)**: 256 elements, 82 bytes. Layout: `d:f16 | qs[32] (idx low) | signs[32] | qh[8] | scales[8]`.

```text
qs8 = 2+4j (4 bytes), signs = 34+4j (4 bytes), qh = byte 66+j, sc = byte 74+j
db as IQ2_XS
for l in 0..3:
  idx = qs8[l] | ((qh << (8-2l)) & 0x300)                 # 10-bit
  x[8l+i] = db[l/2] * bytes(kIQ2SGrid[idx])[i] * (signs[l] bit i ? -1 : 1)
```

REF:678-692. Kernel `FmtIQ2S` at `quant_formats.h:346`.

### 1.2 Lookup tables, all in `runtime/metal/abi/QuantTables.h`

These are llama.cpp's tables, byte-identical by intent (comments at `:15-18`, `:87-95`).

| table | line range | entry |
|---|---|---|
| `kIQ4NLValues[16]` int8 | 19 | {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} |
| `kIQ3SGrid[512]` u32 | 20-85 | 4 magnitudes, bytes 0..3 |
| `kIQ3XXSGrid[256]` u32 | 96-129 | 4 magnitudes |
| `kIQ2XXSGrid[256]` u64 | 130-195 | 8 magnitudes (not used by this GGUF) |
| `kIQ2XSGrid[512]` u64 | 196-325 | 8 magnitudes |
| `kIQ2SGrid[1024]` u64 | 326-583 | 8 magnitudes |
| `kIQ1SGrid[2048]`, `kFP4Values[16]` | 584-841, 842 | (not used) |

### 1.3 Load-time repack: yes

Splash never runs native GGUF blocks on the GPU. At load it writes an
**MDGG0001 image** (`runtime/model/GgufImageLayout.hpp:25`; docs
`runtime/metal/abi/QuantFormat.h:3-100`): plane0 (low code bits), an optional
plane1 (high bits: Q5_K/Q6_K/IQ3_XXS/IQ2_*) and a meta plane (one native
block's scales per meta unit), with sizes in `kQuantFormats` (`:211-256`).
Rows are tiled by `QUANT_TILE_ROWS = 64` (`:378`, `:425`). Within each group
of 32, element `e` goes to slot `quant_slot(e) = 8*((e>>2)&3) + 4*(e>>4) + (e&3)`
(`:374`), so chunk `c` holds elements `4c..4c+3` and `16+4c..16+4c+3`, with
4-bit codes pair-interleaved (REF:424-439). IQ3_XXS and IQ2_* keep the group's
native bytes (REF:651). The repack is the GPU kernel `gguf_repack`
(`runtime/metal/kernels/shared/gguf_repack.metal:267`; params
`runtime/metal/abi/GgufRepack.h:10-17`; host `runtime/model/GgufPreparation.cpp`).
This layout is a performance choice and the values are identical, so a
reimplementation can dequantise native blocks directly.

Other load-time weight transforms:

- **`--weights original`** (the default; `server/serve_options.py:792-806`)
  keeps BF16/F16 projections as stored. `--weights auto` converts them to Q8_0
  using `quantize_row_q8_0_ref` (`GgufImage.cpp:1017-1034`; REF:209-228).
- **F32 tensors whose values are exactly representable in BF16** may be
  stored as BF16 (lossless; `GgufImage.cpp:1036-1042`). Norms and the MoE
  router stay F32 and run in fp32 (`docs/internals.md:637-643`;
  `GgufImage.cpp:63-98`).
- **The DFlash2 draft's projections** are quantised from BF16 to `af4g64`
  (MLX affine, 4-bit, groups of 64) at load (section 2.4).

### 1.4 Matmul precision and activations

Splash has two GEMM tiles for GGUF formats.

- **Register tile** (`runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal`).
  It feeds the integer codes to bf16 simdgroup matrix ops. Each chain of 32
  inputs (16 for formats with 16-input scales) is closed by its fp32 scale,
  and the output is "the bf16 rounding of its fp32-accumulated sum"
  (`docs/internals.md:1334-1343`). A min/zero term is added once per group.
  Grid formats (IQ3_XXS, IQ2_*) run on the staged tile instead (`:1363-1366`).
- **Staged tile** (`runtime/metal/kernels/shared/gguf_linear.metal`). It
  dequantises each weight once to **half** in threadgroup memory and runs MPP
  `matmul2d` on **bf16 activations** (`docs/internals.md:1376-1378`). The
  accumulator is fp32: sums are read back as `float` (`gguf_linear.metal:97-111`).
- **Split-K** partials are fp32 and added in fixed split order
  (`gguf_linear.metal:19-21`, `:40`).

**Activations are not quantised for this model by default.** The Qwen4-35B
layout sets `activations = ops::Int8Activations::Off`
(`runtime/model/Qwen4Exp.hpp:218`), and `docs/api.md:393-394` says
Qwen4-35B-A3B defaults to `--activations bf16`. Under `--activations auto` an int8-activation
path exists: int8 `matmul2d` accumulating in int32 per block, then folded in
float (`gguf_linear.metal:521`, `:574-583`, `:597`, `:637`). Projection inputs
and outputs are bf16, and logits are fp32. The draft's own projections always
keep bf16 activations (`runtime/model/DFlashDraft.cpp:390-396`).

**UNKNOWN:** the exact fp32 summation order inside the register-tile chains
(per lane, then `simd_sum`) for a bitwise match. Bitwise parity with splash is
not expected anyway (see reference_setup.md section 3).

## 2. DFlash2 draft

### 2.1 Config and tensors

The config is at
`~/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a91526.../config.json`.
Shapes in this section are `[rows, cols]` (safetensors order). The GGUF shapes
in section 0 are ggml order, inner dimension first: `[2048 x 248320]` is 248320
rows of 2048. Splash's parsed form is `DFlashDraftLayout` (`runtime/model/DFlashDraft.hpp:79-129`,
`draftLayout` at `DFlashDraft.cpp:47-87`).

- **Shape.** 5 layers. Hidden 2048, the target's. 16 query heads and 2 KV
  heads of dim 128. Intermediate 6144. `rope_theta` 1e7. Sliding window 2048
  (`SPLASH_DRAFT_SLIDING_WINDOW`). `is_causal` true. RMS eps 1e-6
  (`SPLASH_RMS_EPSILON`).
- **`dflash_config`.** `block_size` 8, `target_layer_ids` [19, 23, 27, 31, 35],
  `mask_token_id` 248077 (config names it `<|MASK|>`; `tokenizer.json` has
  no token there, its added tokens end at 248076). `conv_kernel_size` 2,
  `conv_group_size` 16, `selector_rank` 256, `selector_top_k` 16.
  `output_multiplier` 1.0. `final_logit_softcapping` null, so there is no
  softcap (`ModelDescriptor.mm:1267-1274`).
- **No own embedding and no lm_head.** The draft uses the target's BF16
  `token_embd` rows as stored (`draftEmbeddingNorm` is false for Qwen4,
  `QwenHybridLayout.hpp:164`) and the target's Q6_K `output.weight`.

Tensors loaded (`runtime/model/DraftCheckpoint.cpp:72-108`; BF16 required, `:58-66`):

- **Model:** `fc` [2048, 10240], `hidden_norm` [2048], `norm` [2048],
  `candidate_selector.hidden_projection` [256, 2048],
  `candidate_selector.predecessor_codebook` [248320, 256],
  `candidate_selector.successor_codebook` [248320, 256], and an optional
  `mask_embedding` [2048].
- **Per layer:** `input_layernorm`, `attention_conv.base_kernel` [2,2,2048]
  (stage, tap, channel), `attention_conv.kernel_projection` [512, 2048],
  `self_attn.{q[2048,2048], k[256,2048], v[256,2048]}` (packed as one qkv
  projection), `q_norm`/`k_norm` [128], `o_proj` [2048,2048],
  `post_attention_layernorm`, `mlp_conv.{base_kernel, kernel_projection}`,
  `mlp.gate/up` [6144,2048], `mlp.down` [2048,6144].

### 2.2 Target hidden states it reads (`draftReadsNextMix`)

`kQwen4_35BLayout.draftReadsNextMix = true` (`runtime/model/Qwen4Exp.hpp:200`,
comment `:164-169`). Qwen4 has 4 hyper-connection streams. For each id
`L` in {19, 23, 27, 31, 35}, the draft reads the 2048-wide row that layer
`L+1`'s hyper-connection mix writes as **layer L+1's mixer input**, not
layer L's stream output. The capture happens in `Qwen4ExpTarget.cpp:273-281`:
`addMix(layer.mixerHyper → b.normalized)`, then
`addDraftCapture(step, index-1, b.normalized)`.

The mix is `HyperConnection::addNorm` over the streams, then the hyper `down`
projection, the low step, the `up` projection and `addMix`
(`Qwen4ExpTarget.cpp:179-215`). Mapping these to `hc_attn_norm`,
`hc_attn_down_inject` and `hc_attn_up` is my inference from the tensor
shapes. The target spec owns that math.

Captures are taken for every target row: prompt rows during prefill, and every
verify row during decode (`docs/internals.md:780-781`). The 5 rows per position
are concatenated in layer order into the 10240-wide context feature. Docs:
`docs/models.md:1158-1166`, `:1442-1453`.

### 2.3 Forward pass

**Context.** This runs per target position, for prompt rows and for each
cycle's retained path rows (`DFlashDraft.cpp:223-251`, `:269-295`, `:431-474`).

```text
f   = concat(capture[19], capture[23], capture[27], capture[31], capture[35])   # 10240, bf16
hc  = RMS(fc(f); hidden_norm)                                                     # 2048
for each draft layer ℓ:
  kv = rows [2048, 2048+512) of layer ℓ's packed qkv projection applied to hc    # contextKvRows, DFlashDraft.cpp:35-43
  k  = RoPE(RMS_head(k; k_norm), pos);  v as is
  ring_ℓ[pos mod 2048] = (k, v)                                                    # sliding window of 2048
window[pos] = hc  (stored 4-bit, 64-groups, fp16 scale+min; used only to rebuild rings, DraftAttention.hpp:159-185)
```

The context K/V comes straight from `hc`, with no input norm and no
convolution.

**Block.** This runs per cycle per lane, with 8 rows
(`SPLASH_DRAFT_QUERY_ROWS 8`, `runtime/metal/abi/ExecutionGeometry.h`).

- **Row 0** is the anchor: the last retained token, whose target features are
  not yet known.
- **Rows 1..7** are the mask token: the `token_embd` row of 248077, or
  `mask_embedding` when the release ships it (`DFlashDraft.cpp:425-429`).
- **Positions** are `anchor_pos + i` (`ops::DraftAttention::addAhead`,
  `DraftAttention.hpp:123-134`).

Per layer (`DFlashDraft.cpp:297-368`; conv kernel `runtime/metal/kernels/decode/draft.metal:7-43`):

```text
x    = RMS(h; input_layernorm)
dyn  = attention_conv.kernel_projection(x)              # [8, 512] = 2 stages x 2 taps x 128 groups
conv(stage s, in, res):                                  # g = ch/16
   out[r,ch] = in[r,ch]*(base[s,0,ch] + dyn[r, (2s+0)*128+g])
             + (r>0 ? in[r-1,ch]*(base[s,1,ch] + dyn[r,(2s+1)*128+g]) : 0)
             + (s==1 ? res[r,ch] : 0)                    # fp32 math, bf16 out
c    = conv(0, x, -)
q,k,v = qkv_proj(c); q,k = RoPE(RMS_head(.; q_norm/k_norm, eps 1e-6))  # rotate-half on pairs (i, i+64), draft.metal:89-104
a    = attention(q over [ring window (cache_length) ; block rows 0..r (causal)])   # GQA 8:1, online softmax fp32, draft.metal:201-209
h1   = conv(1, o_proj(a), res=h)                         # same dyn as above
x2   = RMS(h1; post_attention_layernorm)
dyn2 = mlp_conv.kernel_projection(x2)
c2   = conv(0, x2, -)                                    # with mlp_conv base/dyn2
m    = down(act(gate(c2)) * up(c2))                      # Linear::addGateUp
h    = conv(1, m, res=h1)
```

The convolution's "previous row" is the previous block row only, so row 0 has
no second tap. **UNKNOWN (not re-checked):** whether `act` is SiLU. It is the
standard Qwen MLP and `addGateUp` is shared with the target, so SiLU is very
likely.

**Head.** `DFlashDraft.cpp:370-423`.

1. Take block rows 1..7, the 7 proposal rows (`SPLASH_DRAFT_PROPOSAL_TOKENS 7`).
   The anchor row gets no logits.
2. Apply `RMS(.; norm)`.
3. Run the **target's** LM head (Q6_K) on the target's decode plans. This
   gives fp32 draft logits.
4. Compute `s = hidden_projection(normed)`, the 256-wide selector state.

### 2.4 Draft quantisation

Every draft projection is quantised at load from BF16 into `af4g64`, MLX
affine 4-bit with groups of 64 (`DraftCheckpoint.cpp:34-48`;
`GgufPreparation.cpp:245-288` `quantizeGroup`; `GgufImage.hpp:106-108`;
`docs/models.md:1456-1460`). The projections are `fc`, qkv, `o`, gate, up,
down, `kernel_projection` and `hidden_projection`. Norms, base kernels and
codebooks are copied as BF16. Pre-quantised draft releases are refused
(`DraftCheckpoint.cpp:53-63`).

So a reimplementation running the draft in BF16 will propose slightly
differently from splash. That changes speed only, not greedy output (section 3).

### 2.5 Vocabulary subsets

`ops::DraftVocabulary{leading, trailing}` defines `holds(t) = t < leading || t >= trailing`
(`runtime/ops/DraftSelector.hpp:98-119`).

- **Subset:** `kQwenDraftVocabulary{148288, 248000}`, ids [0, 148288) plus
  [248000, 248320) (`runtime/model/QwenHybridLayout.hpp:32`).
- **Narrow:** `kQwenNarrowDraftVocabulary{95744, 248000}` (`:37`).
- **Whole:** the third vocabulary.

A lane uses the narrowest vocabulary that holds its anchor and its last 63
tokens (`kVocabularyWindow = 64`; `DFlashDraft.cpp:174-197`,
`DFlashDraft.hpp:277-284`, `:314`). The head runs as row views of the target
head per vocabulary (`DFlashDraft.cpp:137-172`). This is speed only: the target
always verifies over its full head (`docs/models.md:1489-1491`).

### 2.6 Proposal: a candidate lattice, then a best-first tree

**Per proposal position `p` (0..6).** Take the top 16 candidates by draft logit
as the unary scores, merged across shards (`draft_select_edges`,
`runtime/metal/kernels/decode/sampling.metal:1328-1409`).

The edge from predecessor candidate `a` (from position `p-1`, or the anchor
alone for `p = 0`) to candidate `b` is

```text
edge[p][a][b] = Σ_d pred_cb[tok_a][d] * s_p[d] * succ_cb[tok_b][d]    (d < 256)
```

The probabilities (`sampling.metal:1702-1727`) are

```text
score = unary[p][b] + edge[p][a][b]   (softcap: none for this draft)
q[p][a][b] = softmax_b(score)
```

The tree keeps each predecessor's `SPLASH_TREE_CHILDREN = 4` most likely
children (`runtime/metal/abi/Sampling.h:259-271`).

**Tree growth** (`draft_select_tree`, `sampling.metal:1411-1515`, `:1671`;
params `Sampling.h:273-330`):

- Entries are taken best first by an estimate that the target accepts the
  path: `sigmoid(slope*logit(q) + intercept[p])`, capped and calibrated online
  (`DraftCalibration`, `DraftSelector.hpp:73-94`).
- Ties go to the earliest pushed entry.
- A greedy lane takes its most likely candidates, and its tree holds no
  stop-token rows at all. A sampled lane takes no row past a stop token
  (`DraftSelector.hpp:145-155`; `Sampling.h:273-330`).
- A prompt-lookup "host chain" may add rows (`SPLASH_TREE_CHAIN_TOKENS 15`;
  `runtime/model/LookupProposals.cpp`, not read in detail).
- The tree is capped at `SPLASH_TARGET_VERIFY_ROWS = 16` rows per lane,
  including the anchor.
- A greedy tree with one child per row and no chain is the draft's most
  likely chain (`DraftSelector.hpp:145-155`).

`draft_verify_rows` (`sampling.metal:1889`) then lays out the step's rows. The
row count per lane depends on `--verify-rows` (section 3.1).

## 3. Verification

### 3.1 Rows verified per step

The target forward of a decode step is the prefill forward over the lanes'
packed tree rows (`docs/internals.md:768-800`). A lane verifies its anchor plus
up to 15 proposed rows, at most 16 (`docs/internals.md:802-812`).

- **`--verify-rows auto`** (the default) picks rows per cycle by measured cost
  and learned acceptance.
- **`--verify-rows all`** "verifies every eligible row of each lane's draft
  block" (`server/serve_options.py:1252-1269`). That is a draft's block, 8
  rows a lane: the anchor plus 7 tree rows, as far as the selector fills
  them. The output cap limits only what is retained, not what is verified
  (`docs/models.md:1292-1297`, `:1322-1324`, `:1438-1440`;
  `docs/api.md:1197`).
- **Under `auto`** a lane holds 8 rows, or 16 when the step's measured costs
  favour more (`docs/models.md:1294-1298`).
- `runtime/ops/VerifyBudget.cpp` was not read, so the 8-row reading for `all`
  rests on the docs.

A tree row is `SplashTreeRow {ancestors: u32 bitmask including itself and
row 0, parent, depth}`, and `SplashLaneRows {first, rows}`
(`runtime/metal/abi/VerifyTree.h:3-45`). Row 0 is the anchor, at depth 0.

**Target-side tree handling** (`docs/internals.md:786-800`, `:832-842`):

- **RoPE position** is `anchor_pos + depth` (`rope_build_tree_tables`).
- **Attention.** A row attends to the history window at its position plus its
  ancestors and itself in the block. K/V is written at the row's own slot
  (`committed + row`), so siblings never collide.
- **Qwen4 sparse indexer.** The block indexer keeps each row to its path.
- **PLE n-gram convolution.** It runs along each row's tree path
  (`Qwen4ExpTarget.cpp:258-268`).
- **GDN layers.** Covered in 3.3.

### 3.2 Greedy acceptance rule

**Selection.** Each verify row's selection is the argmax over the target's
fp32 logits. Ties go to the lowest token id (`argmax_shard`,
`sampling.metal:2008-2047`; reduce `:2065-2118`; `docs/api.md:307-385`).
Penalties, if any, rewrite the logits first and count the draft tokens on the
row's path (`docs/api.md:326-334`). A thinking-budget cutoff may override a
row's selection by depth (`sampling.metal:2120-2168`).

**Acceptance.** `decode_accept_tree`, one thread per lane (`sampling.metal:2173-2214`):

```text
path = [0]; accepted = 0; row = 0
loop:
  tok  = selected[row]
  next = first child c > row with parent[c] == row and input_token[c] == tok
  if none: break
  path.append(next); accepted += 1; row = next
kept = min(accepted + 1, remaining[lane])           # output-length cap
for i in 0..kept-1:
  out[i] = selected[path[i]]
  if out[i] is a stop token (248044, 248046) or the thinking close / also-ends token: kept = i+1
accepted_count = min(accepted, kept); retained = kept
retained_rows  = ancestors[path[kept-1]]            # mask of the path's rows
```

This is plain greedy tree speculative decoding. The emitted tokens are the
target's selections along the longest path whose draft tokens match, plus one
bonus token. For sampled lanes, the rejection-sampling rule is documented at
`runtime/metal/abi/Sampling.h:12-31`.

### 3.3 GDN recurrent and conv state: commit and rollback

The design keeps no per-row state snapshots. It double-buffers state and
records a tape.

- **Cells and tapes.** Each lane has two state cells (parities). Each cell
  carries a **tape** after its state, for every GDN layer and up to 16 rows.
  The tape holds conv inputs `[conv_dim]` bf16, `k|v` rows bf16, decay
  `[value_heads]` fp32, and beta `[value_heads]` bf16
  (`runtime/metal/abi/GDN.h:110-139`; `runtime/model/QwenState.hpp:22-37`).
- **Decode step.** Read the lane's current cell. First **fold the pending path**,
  the row mask accepted last cycle: apply those tape rows to the state in path
  order. Then run this step's block rows into the other cell's tape
  (`GDNDecodeBatchParams.pending_path`, `GDN.h:145-155`;
  `runtime/ops/GDN.hpp:171-231`; `docs/internals.md:812-831`).
- **Within a step.** A chain of 4 rows or fewer advances the state row by row.
  A longer chain, and every tree, has each row read the state from before the
  block along its own path:
  `out = S·z + Σ_{path rows} value_row * coef_row`. The GDN short conv of each
  row reads its path's tokens (`docs/internals.md:814-819`).
- **Commit.** Acceptance calls `swapDecodeParity(path)`, which flips the parity
  and sets `pendingPath = retained_rows`. The path must include bit 0 and fit
  in 16 rows (`runtime/model/QwenState.cpp:560-573`; `QwenState.hpp:107-118`).
  Rejected rows are never folded, so rollback is free. After a prefill the
  pending path is empty.
- **Conv state.** The GDN short-conv window (`ssm_conv1d`, 4 taps) after a
  commit is the conv inputs along the accepted path, taken from the tape's
  conv-input rows. `addFold`'s doc says the fold leaves "the convolution rows
  they leave as they are" beside the folded recurrent state
  (`runtime/ops/GDN.hpp:220-231`). That `addDecode`'s pending-path fold does
  the same is implied by `docs/internals.md:819-821`. The decode kernel
  (`verify_gdn_fused`) was not read.

### 3.4 KV commit

After acceptance, `PagedAttention::addPathCommit` moves the path row at depth
`k` from slot `committed + row` to slot `committed + k` in every attention layer
(`runtime/metal/kernels/common/kv_path_commit.h:7-66`;
`docs/internals.md:837-840`). A pure chain path moves nothing. The draft's
context commit then writes the retained rows' captures into its window and
rings at `start + i` (`DFlashDraft.cpp:431-474`; `DraftAttention.hpp:144-157`).
The next anchor is `out[kept-1]`.

### 3.5 What splash counts

`docs/api.md:583-594`: `draft_n` counts draft tokens the cycles verified,
`draft_n_accepted` those accepted (sum of `accepted_count`), and
`metrics.speculation.cycles` the decode cycles where the draft proposed.
**Tokens per step** is `1 + draft_n_accepted / cycles` (bonus plus accepted
drafts), not `retained` and not per verified row.

## 4. Open UNKNOWNs (and what was checked)

1. **Rows under `--verify-rows all`**: docs say 8 a lane (3.1); `runtime/ops/VerifyBudget.cpp` not read.
2. **Draft MLP activation**: `DFlashDraft.cpp:356-359` calls `addGateUp`; its activation not read.
3. **Register-tile summation order** (bitwise parity): docs only.
4. **Hyper-connection mix math** of the captures: cited `Qwen4ExpTarget.cpp:179-215`, not extracted.
5. **Host-chain proposals**: `LookupProposals.cpp` not read; speed only.
6. **GDN conv window on the decode fold**: docs and `addFold` doc only (3.3); `verify_gdn_fused` not read.
