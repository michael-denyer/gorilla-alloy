# Qwen4-35B-A3B (`qwen4exp`): hyper-connections, PLE n-gram embedding, MoE and head

What splash does in the decode path (one new token per lane) for the
hyper-connection residual, the PLE n-gram embedding, the MoE FFN and the LM head.
The GDN and attention mixers and the QSA indexer are out of scope. They appear
here only as `Mixer_L(x) -> branch`.

Source: `~/src/splash-pr` at `5ec5eb71`. Every `file:line` below is
relative to that root. GGUF facts come from reading the header of
`Qwen4-35B-A3B-Ora-3.5bpw-0000{1,2}-of-00002.gguf` in the HF cache
(snapshot `9ec7eff2`). I read the header only and never the tensor data. The
script is `/tmp/q4e-tools/gguf_header.py`.

Notation: `bf16(x)` means rounding an fp32 value to bfloat16 (Metal's `bfloat(x)`
conversion). `f32(x)` means widening exactly. `σ(x) = 1/(1+exp2(-1.44269504089·x))`
and `silu(x) = x/(1+exp2(-1.44269504089·x))`, both using Metal `fast::exp2`
(`runtime/metal/kernels/common/activation.h:8-16`). `rms_eps = 1e-6f`
(`runtime/metal/kernels/common/rms_inverse.h:6`, `runtime/metal/abi/ExecutionGeometry.h:105`).
S = 4 streams, H = 2048 hidden, W = S·H = 8192, R = 256 hyper rank.

---

## 0. Layout facts and GGUF tensor map

- 40 layers run. The GGUF says `block_count = 41` with `nextn_predict_layers = 1`.
  `blk.40.*` is the MTP/nextn layer (`nextn.eh_proj`, `nextn.hc_head_*`, ...),
  which the target does not run (`runtime/model/GgufImage.cpp:134`, `:1322`).
  Do not run 41 layers.
- Full-attention layers are those with `(L+1) % 4 == 0`, i.e. 3, 7, ..., 39
  (`runtime/model/QwenHybridLayout.hpp:236-238`, period 4 at `runtime/model/Qwen4Exp.hpp:194`).
  The rest are GDN. The PLE layer is L = 1, a GDN layer (`Qwen4Exp.hpp:211`, checked at
  `runtime/model/Qwen4Exp.cpp:66-71`).
- Sizes come from `kQwen4_35BLayout` (`runtime/model/Qwen4Exp.hpp:170-224`): experts 256, top-k 8,
  expert intermediate 512, S = 4, R = 256, pleNgram 3, pleHeadsPerNgram 8, pleHeadDimension 128,
  pleConvolutionTaps 4, vocab 248320, `activations = Off` (bf16 activations, no int8 path, `:216-218`).
- MoE routing defaults from `runtime/model/QwenHybridLayout.hpp:185-194`: `moeRouter = Softmax`,
  `sharedExpertSlices = 1`, `sharedExpertGate = true`, `expertSelectionBias = false`,
  `expertRoutedScale = 1`, `expertGateSoftcap = expertUpSoftcap = 0`. The 35B layout overrides none of them.
- Head finish defaults: `logitSoftcap = 0`, `vocabularyTokens = 0` (`QwenHybridLayout.hpp:142-143`).

The ggml `ne0` dimension is contiguous. A tensor `ne=(K, N)` is N rows of K inputs,
and `out[n] = Σ_k W[n][k]·x[k]`.

| tensor (per layer unless noted) | ne | type (Ora 3.5bpw) | role in splash |
|---|---|---|---|
| `token_embd.weight` | (2048, 248320) | BF16 | token rows |
| `blk.L.hc_attn_norm.weight` / `hc_ffn_norm` | (8192,) | F32 | per-element RMS multiplier, index `s·H+d` |
| `blk.L.hc_attn_down_inject.weight` / `hc_ffn_*` | (8192, 260) | Q8_0 (blk.40: Q4_K) | **260 rows**, not columns: rows 0-255 = down `[R][W]`, rows 256-259 = inject `[S][W]` |
| `blk.L.hc_attn_up.weight` / `hc_ffn_up` | (256, 8192) | Q8_0 | up `[W][R]` |
| `output_hc_norm.weight` | (8192,) | F32 | final mix norm |
| `output_hc_down.weight` | (8192, 256) | BF16 | final down `[R][W]`, no inject rows |
| `output_hc_up.weight` | (256, 8192) | BF16 | final up `[W][R]` |
| `output.weight` | (2048, 248320) | Q6_K | LM head `[V][H]` |
| `blk.L.ffn_gate_inp.weight` | (2048, 256) | F32 | router `[E][H]` |
| `blk.L.ffn_gate_inp_shexp.weight` | (2048,) | F32 | shared-expert scalar gate vector |
| `blk.L.ffn_{gate,up}_exps.weight` | (2048, 512, 256) | IQ2_XS / IQ2_S (varies per layer) | expert e: `[512][2048]` |
| `blk.L.ffn_down_exps.weight` | (512, 2048, 256) | IQ3_XXS / IQ2_S (varies) | expert e: `[2048][512]` |
| `blk.L.ffn_{gate,up}_shexp.weight` | (2048, 512) | Q5_K / IQ4_XS | shared `[512][2048]` |
| `blk.L.ffn_down_shexp.weight` | (512, 2048) | Q5_K | shared `[2048][512]` |
| `per_layer_token_embd.weight` (shard 2) | (128, 160003584) | IQ4_NL | PLE table, 128-wide rows |
| `blk.1.ple_key.weight` | (2048, 8192) | BF16 | key `[W][2048]` |
| `blk.1.ple_value.weight` | (2048, 2048) | BF16 | value `[H][2048]` |
| `blk.1.ple_norm_{key,query,conv}.weight` | (8192,) | F32 | per-element multipliers |
| `blk.1.ple_conv1d.weight` | (4, 8192) | BF16 | taps `[c][k]`, k contiguous, widened to F32 |

The split of the fused tensor is in `runtime/model/GgufImage.cpp:746-757` (hyperImage).
`b.sources(stem+"_down_inject", stem+"_down", R, stem+"_inject", S)` takes rows `[0,R)` and then the S rows
after them (`GgufImage.cpp:244-249`). The down rows load as a quantized projection
(`b.quantized(down, R, W)`, `:754`). The inject rows load as F32 rows (`b.floatRows(injection, S, W)`, `:756`).
A quantized type decodes to F32 on the GPU (`:529-541`, Conversion::DequantizeToFloat32). For Q8_0 the
decode is `f32(d_half)·f32(q_int8)`, which is exact (`runtime/metal/kernels/common/gguf_embedding_formats.h:63-68`,
used via `runtime/model/GgufPreparation.cpp:1033-1056`). Norm vectors and `ple_conv1d` are `floatNorm`: F32 as
stored, and BF16 widened exactly, factor 1 (`GgufImage.cpp:204-219`). No `+1` is added at load. The kernel
multiplies by the stored value, "the GGUF stores 1 + w" (`runtime/metal/kernels/shared/hyper_connection.metal:28`).
Load order and roles: `runtime/model/Qwen4Exp.cpp:28-38` (readHyper) and `:239-269`. The final mix has
`inject=false` (`:264`). The logits projection writes F32 (`:265-266`).

---

## 1. Embedding and stream initialisation

```text
e[H]       = bf16( decode_f32(token_embd[tok]) )      # token >= vocab -> row 0
streams[S][H] (F32) : streams[s][d] = f32(e[d])       # for every s; no scaling
```

- The gather decodes each element to F32 and rounds it once to the destination type
  (`runtime/metal/kernels/shared/embedding.metal:9-17`). Out-of-range tokens read row 0 (`:14`).
  The destination is bf16 because `residualElement()` is BFloat16 when `ffnEndsOnResidual` is true (default)
  (`runtime/model/QwenHybridLayout.hpp:307-309`, `:173`; `runtime/model/QwenTarget.cpp:125-131`).
  token_embd is BF16 here, so the gather is exact.
- The init kernel copies `f32(e)` into all four streams (`hyper_connection.metal:334-345`). It is issued at the
  begin of the step (`runtime/model/Qwen4ExpTarget.cpp:217-220`, `runtime/ops/HyperConnection.cpp:52-59`).
- Image rows: `hidden[0]` holds the vision tower's embeddings at image positions
  (`runtime/model/QwenTarget.hpp:279`). Not covered here.

The streams are the residual. They stay F32 `[rows][S][H]` for the whole step in the Splash reference
(`runtime/model/Qwen4Steps.cpp:106`). *(Note: gorilla-alloy's decode path keeps F32 streams; its chunked
prefill uses BF16 residual streams, matching Splash's `auto` mode.)*

---

## 2. Hyper-connection mix (before each mixer, each FFN, and the head)

### 2.1 One mix, for one row: `Mix(streams, P, combine_branch?, combine_w?) -> (x_in[H] bf16, w_new[S] F32)`

`P` holds `norm[W]` F32, `down[R][W]` (Q8_0), `up[W][R]` (Q8_0), and optionally `inject[S][W]` F32.

```text
# (a) optional fused combine of the previous block's output (see 2.2)
if combine: for s,d: streams[s][d] = streams[s][d] + f32(branch[d]) * w_prev[s]   # stored back

# (b) per-stream RMS norm, F32, eps 1e-6, weight F32 applied after the scale
for s: scale_s = rsqrt( (Σ_d streams[s][d]^2) / H + 1e-6 )
v[s][d]      = (streams[s][d] * scale_s) * norm[s*H + d]          # F32, unrounded
n[s][d]      = bf16(v[s][d])                                       # "normalized", W bf16 values

# (c) injection weights (only for mixes with inject: every hc_attn / hc_ffn mix, not output_hc)
for j in 0..3: dot_j = Σ_{c<W} inject[j][c] * v_flat[c]           # v (F32), NOT n (bf16)
w_new[j]     = 2 * σ( dot_j / 4 )                                  # F32

# (d) low-rank gate
low_acc[R]   = down · n_flat                                       # F32 accumulate, bf16 inputs
low[r]       = bf16( silu( f32(bf16(low_acc[r])) / 4 ) )           # divide by S=4, then silu
gate_acc[W]  = up · low                                            # F32 accumulate
g[c]         = bf16(gate_acc[c])

# (e) stream average into the block input
x_in[d]      = bf16( ( Σ_{s=0..3, in order} f32(n[s][d]) * σ(f32(g[s*H+d])) ) / 4 )
```

Citations:

- (b): `hyper_connection.metal:152-170` (decode kernel `hyper_norm_stream_rows`), formula at `:166` and `:169`,
  bf16 store at `:170`. Loaded (>64 rows) kernel: `:79-93`. The host requires an F32 norm and the default epsilon
  (`runtime/ops/HyperConnection.cpp:66-69`).
- (c): dots from `v` at `:171-172`, weight `2σ(dot/kStreams)` at `:195`, with `kStreams = 4`
  (`runtime/metal/kernels/common/hyper_streams.h:15`). The streams' parts are added in stream order
  (`:190-196`, `runtime/metal/kernels/common/split_reduce.h:59-65`). Loaded kernel: `:94-100`.
- (d): `hyper_connection_low` computes `bf16(silu(f32(low)/streams))` (`hyper_connection.metal:245-252`).
  The fused down epilogue computes the same value: `EpHyperLow: silu(float(bfloat(v)) / 4)` rounded to bf16
  (`runtime/metal/kernels/common/gguf_tile.h:14-19`). The choice between them is made at
  `runtime/model/Qwen4ExpTarget.cpp:194-201`. The up projection writes `g` as bf16 (`:211-212`).
- (e): `hyper_connection_mix` (`hyper_connection.metal:272-287`). The fused up+mix epilogue takes
  "sigmoid(bf16(v))" and the mean over streams (`gguf_tile.h:30-40`; `runtime/ops/Linear.hpp:93-98`;
  used at `Qwen4ExpTarget.cpp:202-210`). The table variant writes the same bf16 values (`hyper_connection.metal:292-317`).

Shapes of the projections: down `[256 x 8192]` and up `[8192 x 256]`, from
`runtime/model/Qwen4Exp.cpp:33-34`. The stream-major index `c = s·H + d` comes from
`hyper_connection.metal:91`, `:132`, `:285`.

### 2.2 Injection back into the streams

After a block (mixer or FFN) writes `branch[H]` (bf16), every stream gets

```text
streams[s][d] = streams[s][d] + f32(branch[d]) * w[s]     # w = that block's mix's w_new (F32)
```

(`hyper_connection.metal:51`, the combine kernel at `:319-332`, the fused form in the next norm at `:141-151`.)
Each threadgroup reads the previous weights before the mix overwrites them with its own (`:146`, `:192-196`).
There is no separate "post" scaling. The mixer and the MoE write `branch` with no residual: the mixer gets
`BlockOutput{h.branch, {}}` (`Qwen4ExpTarget.cpp:283-286`, `runtime/model/QwenTarget.hpp:724-727`), and the MoE
residual is a zero row (`Qwen4ExpTarget.cpp:162-165`, zeroed at `runtime/model/Qwen4Steps.cpp:243-248`).

### 2.3 Order per layer in decode (rows ≤ 64)

The decode step runs through the same layer loop as prefill (`QwenTarget.hpp:759-800`; `Qwen4ExpTarget.cpp:130-177`).
`defersCombine(L)` is true for a decode step unless layer L+1 reads the streams directly (the PLE layer or a loop
layer) (`Qwen4ExpTarget.cpp:226-233`). With `draftReadsNextMix = true` (`Qwen4Exp.hpp:200`), this means: the FFN
combine of layer 0 is a separate kernel, and every other FFN combine is fused into the next mix's norm.

```text
streams = init(e)                                                # §1
for L in 0..39:
  if L == 1: PLE(streams)                                        # §4, adds into streams
  (x, w_attn) = Mix(streams, hc_attn[L], combine = (L>=2), branch=branch_ffn[L-1], w_prev=w_ffn[L-1])
  branch_mix  = Mixer_L(x)                                       # GDN or attention (+QSA), bf16 [H]
  (y, w_ffn[L]) = Mix(streams, hc_ffn[L], combine = true, branch=branch_mix, w_prev=w_attn)
  branch_ffn[L] = MoE_L(y)                                       # §5, bf16 [H]
  if L == 0: streams[s] += f32(branch_ffn[0]) * w_ffn[0][s]      # hyper_connection_combine kernel
(h_final, _) = Mix(streams, output_hc, combine = true, branch=branch_ffn[39], w_prev=w_ffn[39], no inject)
logits = output.weight · h_final                                 # §3
```

Citations: PLE then mixer mix at `Qwen4ExpTarget.cpp:247-288`. The mixer mix combines iff `index &&
defersCombine(index-1)` (`:276`). The FFN mix always combines (`:289`). The separate combine happens when not
deferred (`:366-367`). The final mix is at `:385-396`, with `combines = defersCombine(39)`, which is true.
The final mix has no inject (`Qwen4Exp.cpp:264`), so it reads `w_ffn[39]` and writes no weights
(`hyper_connection.metal:175`).

For a single-row step the norm kernel is `hyper_connection_{combine_}norm_streams1_2048` or `_streams2_2048`:
one threadgroup per stream (`runtime/ops/HyperConnection.cpp:87-102`, `:47-50`). The source says groups of one
and two give the same bits (`hyper_connection.metal:117-119`).

---

## 3. Final mix and LM head

- The final mix is §2.1 with `output_hc_{norm,down,up}` (BF16 projections), with combine and without inject.
  Its output `h_final[H]` is bf16 (`Qwen4ExpTarget.cpp:385-393`).
- `logits[V] = output.weight · h_final`. The weights are Q6_K, the output is F32
  (`Qwen4Exp.cpp:265-266`; `runtime/model/QwenTarget.cpp:522-527`).
- **No logit finish.** `LogitFinish` runs only if `finishesLogits()`, which is `softcap != 0 || tokens() != vocabularySize`
  (`QwenTarget.cpp:528-529`, `QwenHybridLayout.hpp:246-253`). For this layout softcap is 0 and tokens is 248320,
  so it is skipped. There is no scaling and no softcap. The op would compute `c·tanh(l/c)` and set padding rows
  to -inf (`runtime/ops/LogitFinish.hpp:24-29`).
- Greedy: argmax, and the lowest id among equal logits (`runtime/ops/Sampling.hpp:101-104`).

---

## 4. PLE n-gram embedding (layer 1 only)

### 4.1 Hash: 16 table rows per token

Metadata comes from `qwen4exp.ple.*` (`runtime/model/Qwen4Exp.cpp:103-127`; checks at `:81-98`):

```text
m = layer_multipliers = [23703573157769, 20109073645365, 8052911324071]
O = head_offsets      = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                         80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
V = head_vocab_sizes  = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                         10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
eos = ple.eos_token_id = 248044       (layout pleEosToken = stopTokens[0], Qwen4Exp.hpp:58,196; must match, Qwen4Exp.cpp:121-125)
image_token_id = 248056               (only checked against the layout; never used in the hash)
table rows = 160003584                (rows of per_layer_token_embd)
```

For a token at absolute position `p`:

```text
c[0] = tok[p]                                   # the current token is never replaced, even if it is EOS
cut = false
for back in 1..2:
    prev = (p >= back) ? tok[p-back] : NONE     # NONE before the sequence start
    cut  = cut || prev == NONE || prev == eos   # only 248044 cuts; the other stop token, 248046, does not
    c[back] = cut ? eos : prev                  # once cut, this and all older slots are eos
# uint64 arithmetic; every c*m < 2^63 (Qwen4Exp.cpp:81-88), so the unsigned and signed hashes agree
h2 = (c[0]*m[0]) XOR (c[1]*m[1])
h3 = h2 XOR (c[2]*m[2])
for g in 0..7: idx[g]     = (h2 % V[g])     + O[g]       # heads 0-7: 2-gram
for g in 0..7: idx[8+g]   = (h3 % V[8+g])   + O[8+g]     # heads 8-15: 3-gram
```

At the sequence start the first token hashes `[t0, eos, eos]` and the second `[t1, t0, eos]`.
The CPU version runs for prefill (`runtime/model/Qwen4Steps.cpp:473-498`, start cut at `:483-486`).
The GPU version runs for decode (`runtime/metal/kernels/shared/ngram_embedding.metal:208-249`) and reads the
two preceding tokens from `before[]`, which `prepareVerifyLane` writes with `NGRAM_EMBEDDING_NONE` before
the start (`Qwen4Steps.cpp:376-380`; `runtime/metal/abi/NgramEmbedding.h:61-74`). A verify row deeper in a
draft tree takes its parents first (`ngram_embedding.metal:229-239`). Head order is `(gram-2)·8 + g`
(`Qwen4Steps.cpp:489-495`). An image position carries `<|image_pad|>` = 248056 and hashes as an ordinary token
(`Qwen4Exp.hpp:54-59`; no other use of `pleImageToken` in `runtime/`).
`qwen4PleMultipliers` (`Qwen4Exp.cpp:196-212`) is a splitmix64 derivation used only for checkpoints that lack
the buffers. The GGUF path uses the metadata values above.

### 4.2 Gather, key and value

```text
rows[16][128] = bf16( decode_f32(per_layer_token_embd[idx[h]]) )   # IQ4_NL: f32(d)*f32(kIQ4NLValues[q]), then bf16
r[2048]       = concat_h rows[h]                                    # head-major: r[h*128 + i]
k[W]   = bf16( ple_key   · r )      # [8192 x 2048] BF16 weights, stream-major k[s*H+d]
val[H] = bf16( ple_value · r )      # [2048 x 2048] BF16 weights
```

Gather: `Qwen4ExpTarget.cpp:626-640` (Embedding::add with `count = rows·16`, 128-wide rows). The IQ4_NL decode
is at `gguf_embedding_formats.h:133-139`. The projections are at `Qwen4ExpTarget.cpp:254-255` and their shapes at
`Qwen4Exp.cpp:250-251` and `GgufImage.cpp:828-829`. A streamed table (`--ple-memory` on) stages the same rows
and gathers them through the same kernel (`Qwen4ExpTarget.cpp:631-639`). The running server uses
`--ple-memory off`, so the table is loaded whole.

### 4.3 Gate (`ngram_embedding_gate`, `ngram_embedding.metal:17-86`)

`x = streams` (F32, the raw residual after layer 0's FFN combine, not normalized):

```text
for s in 0..3:
  ks = rsqrt( Σ_d f32(k[s][d])^2 / H + 1e-6 )
  qs = rsqrt( Σ_d x[s][d]^2     / H + 1e-6 )
  dot_s   = Σ_d ( f32(k[s][d])*ks*key_norm[s*H+d] ) * ( x[s][d]*qs*query_norm[s*H+d] )
  score_s = dot_s / sqrt(2048)
  gate_s  = σ( sign(score_s) * sqrt( max(|score_s|, 1e-6) ) )         # signed square root, floor 1e-6
vss = Σ_d f32(val[d])^2
for s, d:
  gv          = f32(val[d]) * gate_s                                    # F32
  gated[s][d] = gv                                                      # F32 [W]
  cs          = rsqrt( gate_s*gate_s*vss / H + 1e-6 )                   # RMS of gv, computed analytically
  cin[s][d]   = bf16( gv * cs * conv_norm[s*H+d] )                      # bf16 [W] convolution input
```

Lines: norms `:44-55`, dot `:58`, score and gate `:64-65`, value norm `:68-78`, outputs `:82-83`. The three norm
vectors are F32 with the default epsilon (`runtime/ops/NgramEmbedding.cpp:71-74`).

### 4.4 Dilated depthwise causal conv and the add into the streams (`ngram_embedding.metal:88-140`)

`NgramShape{hidden=2048, streams=4, taps=4, dilation=pleNgram=3}` (`Qwen4ExpTarget.cpp:25-27`;
`runtime/ops/NgramEmbedding.hpp:23-32`). History = (taps-1)·dilation = **9 rows**
(`QwenHybridLayout.hpp:320-328`).

```text
# per channel c in [0, 8192), taps[c][k] F32 (ple_conv1d widened), k = 0..3
# hist[0..8][W] bf16: the 9 previous rows' cin, hist[8] = the previous token's
in(t) = t >= 0 ? cin_row(t) : hist[9 + t]
sum   = Σ_{k=0..3, in order} taps[c][k] * f32(in( -(3-k)*3 ))    # k=0: 9 back, 1: 6 back, 2: 3 back, 3: current row
streams[s][d] += gated[s][d] + silu(sum)                          # c = s*H + d; F32; no extra scale
```

Tap indexing: `taps[c·taps + k]` reads `(taps-1-k)·dilation` rows back (`:91-93`, `:128-131`). The add is at
`:133`. It reaches all four streams of layer 1 before layer 1's mixer mix (`Qwen4ExpTarget.cpp:247-276`), and
the layer-1 mixer mix runs without a combine, because the layer-0 combine already ran (§2.3).

### 4.5 Per-sequence state

- PLE conv history: 9 × 8192 bf16 (147,456 bytes), holding the **bf16 convolution inputs `cin`**. It does not
  hold `gated` or the streams. It lives in the GDN state cell's auxiliary bytes before the QSA pending keys
  (`QwenHybridLayout.hpp:326-328`, `:397-407`; `runtime/model/Qwen4Steps.cpp:423-426`).
- At the start it is zero. A cold-start lane memsets its whole current state cell
  (`runtime/model/QwenState.cpp:38-41`, `:446-452`). By inference, the cell spans `cellBytes()`, which includes
  `alignUp(auxiliaryBytes)` (`runtime/model/StateLayout.hpp:68-69`). I did not trace the buffer size to `cellBytes()`.
- Update after a single-token step: shift by one and append the current row:
  `hist'[j] = hist[j+1]` for j < 8, and `hist'[8] = cin(current)`. For a verify tree, the history follows the
  accepted path (`ngram_embedding.metal:146-160`, `:181-198`; `runtime/ops/NgramEmbedding.cpp:135-143`;
  `Qwen4ExpTarget.cpp:575-587`). Prefill writes the history after its rows (`ngram_embedding.metal:134-139`).
- The hash also needs the two preceding token ids from the token history (`Qwen4Steps.cpp:376-380`).

---

## 5. MoE FFN (every layer)

Input `y[H]` bf16 is the FFN mix output (`Qwen4ExpTarget.cpp:162`).

### 5.1 Router, selection, weights (`moe_route_select_f32`, `runtime/metal/kernels/shared/moe.metal:38-139`, `:205`)

```text
logit[e] = Σ_k f32(y[k]) * W_router[e][k]       # e < 256, F32 weights, F32 accumulation, F32 output
sel[0..7] = top-8 of logit: rank r takes the highest remaining score; ties go to the LOWER expert id
l_max = logit[sel[0]]
w_r   = exp2((logit[sel[r]] - l_max)*1.44269504089) / Σ_{q<8} exp2((logit[sel[q]] - l_max)*1.44269504089)
```

- The router is a fp32 float projection (`runtime/ops/MoE.cpp:569-578`). The kernel uses simdgroup 8×8 MMA with
  exact operands: bf16 activations widened, weights F32, so results differ from fp64 only by fp32 accumulation
  (`runtime/metal/kernels/shared/gguf_float.metal:1-9`). F32 weights that are all BF16-exact may load as BF16,
  which gives the same values (`GgufImage.cpp:513-520`, `:661-680`).
- Selection is `moe.metal:94-119` (`simd_max`, then `simd_min` on the id). The source states the tie-break in the
  comment at `:14-15` and in `runtime/ops/MoE.hpp:23-28`.
- The softmax covers **only the 8 selected logits**. That equals a full softmax followed by top-8 and
  renormalisation. There is no bias, no scaling factor (routed scale 1), and no `1e-20` term: those belong to the
  sigmoid router (`moe.metal:121-137`). The exp is `fast::exp2`. Weights are F32 and summed in rank order.
- **Shared-expert gate:** `w_shared = σ( Σ_k f32(y[k]) * gate_inp_shexp[k] )`. The sum is F32: thread t takes
  dims t, t+256, ..., then `simd_sum`, then 8 simdgroup partials in order (`moe.metal:62-88`). The shared expert is
  route 8 of the row, with expert id 256 (`:76-88`; `runtime/ops/MoE.hpp:73-78`).

### 5.2 Expert SwiGLU (every routed expert and the shared one; intermediate 512)

```text
gate_e[512] = bf16( scale_g * (Wg_e · y) )            # F32 accumulate
up_e[512]   = bf16( scale_u * (Wu_e · y) )
act[n]      = bf16( f32(up_e[n]) * silu(f32(gate_e[n])) )      # silu(g) = g/(1+exp2(-g*log2e)), then times up
out_e[2048] = bf16( scale_d * (Wd_e · act) )
```

- The activation is `MoeSiluGate::value(up, gate) = up * splash_silu(gate)` on the bf16 gate and up values
  (`runtime/metal/kernels/shared/moe_gguf.metal:175-182`, `:250-255`, `:302-308`). The down projection writes bf16
  (`:59-77`, `:120`, `:127`).
- **No softcap.** `softcapped_swiglu.h` is the third compiled routing (`_sigmoid_biased_s0`, caps 4/25), which is
  only for a sigmoid router with no shared expert (`runtime/ops/MoE.hpp:52-61`). This layout's caps are 0
  (`QwenHybridLayout.hpp:193-194`), so it compiles to routing 1: Softmax, 1 shared slice, gated.
- The per-expert scales are 1. Neither GGUF shard has any tensor whose name contains `scale` (header scan), and absent ones become 1s
  (`GgufImage.cpp:352-362`).

### 5.3 Combine

```text
branch[d] = bf16( 0 + Σ_{slot=0..8 in route order: ranks 0..7, then shared} w_slot * f32(out_slot[d]) )
```

`moe_combine_value` and `moe_combine` (`moe.metal:440-474`), or `moe_combine_vec`, which keeps the same order
(`:476-510`). The residual is the zero row. `branch` then enters the streams through §2.2.

---

## 6. Precision: what the source fixes and what it leaves open

### 6.1 Formats between ops (fixed by the source)

| value | format | where |
|---|---|---|
| streams | F32, never rounded *(gorilla-alloy prefill uses BF16)* | `Qwen4Steps.cpp:106`; `hyper_connection.metal:15` |
| HC normalized `n` | bf16 | `hyper_connection.metal:170` |
| HC injection weights `w` | F32, from unrounded `v` and F32 inject rows | `:171-172`, `:195` |
| HC low | bf16(silu(bf16(acc)/4)) | `gguf_tile.h:17`; `hyper_connection.metal:251` |
| HC gate `g` | bf16 | `Qwen4ExpTarget.cpp:211` (projection default bf16 output) |
| mixer / FFN input `x_in` | bf16 | `hyper_connection.metal:286` |
| block outputs `branch` (mixer, MoE) | bf16 | `moe.metal:472-473`; `Qwen4Steps.cpp:113` |
| router logits, routing weights, shared gate | F32 | `moe.metal:16-19`; `MoE.cpp:578` |
| expert gate/up/act/out | bf16 at each step | `moe_gguf.metal:250-255`, `:120` |
| PLE rows, k (in the `gate` scratch), val, cin | bf16 | `Qwen4Steps.cpp:109`, `:116-117`, `:119` |
| PLE gated | F32 | `ngram_embedding.metal:82` |
| logits | F32 | `Qwen4Exp.cpp:266` |
| activations into projections | bf16 (no int8: layout `activations = Off`) | `Qwen4Exp.hpp:216-218` |

The weight form depends on the run's flags. With `--weights original` (the `splash serve` default,
`server/serve_options.py:792-806`), the BF16 projections `ple_key`, `ple_value`, `output_hc_down` and
`output_hc_up` load as stored. With `--weights auto` they are requantised to Q8_0 (`quantize_row_q8_0_ref`), which
changes those projections (`runtime/model/GgufImage.hpp:296-302`, `GgufImage.cpp:1012`). The running server's
command line (`ps`) is `splash serve-native <dir> auto auto --ple-memory off --idle-release 1800.0`. The two
`auto` values are the positionals MAX_CONTEXT and MAX_MEMORY_BYTES (`runtime/engine/NativeArguments.cpp:130-132`),
not precision settings. It passes no `--weights`, `--activations` or `--kv-format` flag. So the weights are as
stored, the activations bf16 (the layout default), and the KV int8 (the serve default). The KV format is outside
this spec but affects tokens.

### 6.2 Inside the quantized GEMVs (only partly fixed)

- The column tile, which splash uses for decode projections of at most `GGUF_COLUMN_ROWS` rows and for MoE expert
  tiles, decodes each 32-weight group to **half (F16)** and multiplies it by the bf16 inputs. Each product is exact
  in fp32. Each group of 32 is summed as one fp32 chain in element order, then added to the row's sum
  (`runtime/metal/kernels/common/gguf_column_tile.h:8-23`, `:40-67`). For Q8_0 the weight is
  `half(half(q)·half(d))`, rounded in half (`runtime/metal/kernels/common/gguf_staged.h:39-42`;
  `runtime/metal/kernels/common/quant_formats.h:228-237`). BF16 planes are `half(f32(bf16)·g)` with g = 1
  (`gguf_staged.h:48-51`; `quant_formats.h:533-549`). That loses range below about 6e-5 and above 65504.
- Other tiles exist: the Apple9 register `sgmatrix` tile takes the weights into a bf16 matmul
  (`runtime/metal/abi/QuantFormat.h:322-328`), and there are staged and matrix tiles and split-K plans. Splash
  picks one per GPU and row count by calibration. **UNKNOWN:** which tile runs each projection on the target Mac,
  and the summation order inside its dot products. I did not trace plan selection (`runtime/ops/LinearGguf.cpp`).
- **UNKNOWN:** the internal order of the router's 8×8 MMA (`gguf_float.metal`). Its operands are exact, so only the
  fp32 accumulation order is open.

### 6.3 Reductions and transcendental functions (only partly fixed)

- HC norm in decode: `#pragma clang fp reassociate(off) contract(off)` (`hyper_connection.metal:126`). Thread t
  holds `d = t + 256·i` for i = 0..7 and sums them sequentially (`:153-155`). Then `simd_sum` across 32 lanes, then
  8 simdgroup partials in order (`:156-166`). The injection dot is built the same way per stream, and the 4 streams'
  parts are added in stream order (`:180-195`). **UNKNOWN:** the internal tree order of `simd_sum`.
- `rsqrt`, `sqrt` and `fast::exp2` (in σ, silu and softmax) are Metal fast-math. **UNKNOWN:** their exact ULP
  behaviour. They are not guaranteed to be correctly rounded.
- These kernels have no `reassociate(off)`, so the compiler may reorder or fuse multiply-adds into FMA:
  `hyper_connection_mix` (the fused epilogue matches it with `reassociate(on)`, `gguf_tile.h:30-36`),
  `hyper_connection_combine` (layer 0's separate combine, `hyper_connection.metal:319-332`),
  `ngram_embedding_gate` and `_conv`, `moe_route_select`, and `moe_combine`. **UNKNOWN:** whether FMAs are emitted.
  A reimplementation should expect last-bit differences there.
- The fused combine `x + b·w` lives in the inline helper `hyper_combined` (`hyper_connection.metal:51`), which is
  outside the `contract(off)` pragma at `:126`. The source says it intends both norm groupings to keep source
  order and rounding (`:116-119`). **UNKNOWN:** whether that pragma covers the inlined helper, i.e. whether `x + b·w`
  is ever an FMA.
- **Prefill and decode round differently.** A mix of more than 64 rows uses `hyper_norm_loaded_row`. It adds each
  thread's values of all streams before the threadgroup sum and has no `contract(off)`, so its injection weights
  "differ from its by rounding" (`hyper_connection.metal:53-56`, `:114-116`; `HyperConnection.hpp:71-74`). A
  prompt processed in chunks of more than 64 rows therefore does not give the same streams bit for bit as
  token-by-token decode. A prefill of several chunks also does not defer combines: they run as the separate
  `hyper_connection_combine` kernel (`Qwen4ExpTarget.cpp:227-229`). The prompt's state comes from that path.

---

## 7. Open UNKNOWNs (summary)

1. Which GEMV tile (column, sgmatrix register, staged, matrix or split-K) splash runs per projection on the target
   GPU at one row, and therefore whether weights pass through half, and the order of the dot products. Plan
   selection was not traced.
2. The internal order of `simd_sum` and of the router's MMA, and the ULP behaviour of Metal fast-math
   `rsqrt`, `sqrt` and `exp2`.
3. Whether the compiler emits FMA in the kernels without `contract(off)` (§6.3 list).
4. Inferred, not traced: the zeroed cold-start cell buffer covers the PLE history bytes.
5. Not covered here: the GDN and attention mixers, the QSA indexer, and the KV format (int8 by default).
