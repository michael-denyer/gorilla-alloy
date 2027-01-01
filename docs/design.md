# Design

## Goal

Decode Qwen4-35B-A3B from `oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw` at 300 tok/s on short prompts on an M5 Pro (64 GB), with the GGUF's target weights unchanged and greedy output that differs from splash 1.9.0's only at near-ties of the top two logits, using hand-written Metal kernels. The program does not need llama.cpp, MLX or splash. [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES) lists the tables and the parts of its source that are adapted from them.

## Model facts (from the GGUF header, `tools/` dump)

- 40 layers. Layers 3, 7, ..., 39 are gated full attention (16 query heads, 2 KV heads, head dim 256, partial M-RoPE). The other 30 are gated delta net (GDN) layers with a 4-tap causal convolution.
- The residual is 4 hyper-connection streams of 2048 values (8192 floats). Every mixer and FFN reads a gated mix of the streams and injects its output back into each stream. Each of these mixes normalises the streams first (`hc_attn_norm`, `hc_ffn_norm`), and so does the last mix, which feeds the LM head (`output_hc_norm`).
- Every FFN is a 256-expert MoE (8 routed, intermediate 512) plus a shared expert.
- Layer 1 adds a hashed 2/3-gram embedding (PLE): 16 heads gather rows of a 160M-row IQ4_NL table (11.5 GB). The CPU copies the rows a step needs (`Engine::pleLookUp`), because Metal keeps every buffer a step uses in memory as a whole.
- Full-attention layers carry a QSA sparse-attention indexer. It only selects blocks once the context passes 512 blocks of 4 tokens.
- `blk.40` is an MTP (next-n) head. The default speculative drafter is `RedHatAI/Qwen4-35B-A3B-speculator.dflash2` (BF16, 885 MB, `head_dim = 256`, non-causal block); `incoai/Qwen4-35B-A3B-DFlash2` (BF16, 790 MB, `head_dim = 128`, causal block) is also supported via sibling `config.json`.
- Weight types: IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S for experts; IQ4_XS, Q4_K, Q5_K, Q6_K and Q8_0 for dense matrices; BF16 and F32 for small tensors.

## Bytes read per step

`tools/active_bytes.py` sums the weights one decode step reads:

| Part | MB per step |
| --- | ---: |
| Dense matrices (projections, hyper-connection gates, router, shared expert) | 1,446 |
| LM head (Q6_K, 2048 x 248,320) | 417 |
| Routed experts, one token (8 of 256, 40 layers) | 376 |
| Total, one token | 2,239 |

A greedy step reads 291 MB of the LM head instead of 417 (see [The output head](#the-output-head)).

With speculation, one verify step of T positions reads the dense 1.86 GB once, plus the union of the experts the T positions route to, plus the draft. The default `RedHatAI` draft's five layers hold 293.7M parameters (about 165 MB at 4 bits with group scales; 442.3M total with projections and codebooks), and `incoai`'s five layers hold 246.5M parameters (about 140 MB; 395.2M total); its head is the target's, which splash narrows to 96,064 rows (161 MB). The union of experts is what grows with T: each expert matrix triple is 1.17 MB on average, and with independent routing T = 16 positions would touch about 102 of 256 experts per layer (4.8 GB). Correlated routing between neighbouring tokens shrinks that; `tools/expert_union.py` counts it from a CPU target dump, and `tools/step_profile.mm` prints it for the last step that it times at each number of rows.

Splash's bench (`bench/bench.py` in `/tmp/glimmer-bench`, run `20261220-012612`, greedy, thinking off, 3 rounds, `max_tokens` 512) scores "Decode, all short prompts" as the median over rounds of each round's mean of the six prompts' server-reported decode rates: 259.2 tok/s. Splash's cycles take 20.6 ms (median of 18 requests, range 19.5 to 22.2 ms) on every prompt. What varies is the yield: 2.8 tokens a cycle on prose to 7.9 on edit, from a best-first tree of about 10 draft rows (16 at most) over the DFlash2 draft's lattice, with prompt-lookup chains merged in. At splash's yields, a mean of 300 tok/s needs cycles of about 17.8 ms. A policy that yields 30% less, such as a single chain, needs about 12.5 ms. The GPU's streaming bandwidth (`gorilla-alloy bandwidth` measures it on an idle GPU) sets the floor: cycle time >= bytes per cycle / bandwidth.

[GLOSSARY.md](GLOSSARY.md) defines the words of speculative decoding. The engine's verify rows (`buildVerify`, `src/verify_tree.cpp`) are the anchor and a best-first tree of up to 15 rows. Two sources compete for the rows, and the likeliest token always comes next. The tree ends early where that token has less than a 15% chance (`TreePolicy::leastEstimate`), because checking it takes more time than it saves. Sampled replies accept fewer rows than these chances say, and a step of more than 8 rows runs the slower kernels for 16. Their rows past the eighth therefore stay only if their chances exceed that 15% by at least half a token in all (`TreePolicy::leastWideGain`). The draft's candidates count with splash's prior. The tokens of a prompt-lookup chain (`LookupIndex::proposals`, `src/lookup.cpp`) count with the rate at which such chains were right before: `LookupAcceptance` starts from splash's table and learns from every cycle. The chain may take all of the rows, and `--lookup-rows` can lower that. Where both sources propose the same token after the same row, they share a row. `gorilla-alloy replay` runs such a policy over saved dumps of the target and the draft, without a GPU.

## Weight formats and numerics

The engine stores target weights in its own tile-of-64 layouts without requantizing them. Changes fall into three kinds, which differ in what they cost the correctness check:

- **Lossless on target weights (numerics contract).** Target GGUF weights (Ora 3.5 bpw) are unchanged on disk and decoded losslessly. Metal 4 `matmul2d` kernels (non-router dense projections, LM head, hyper-connection projections, and routed + shared experts) round decoded weights to `half` (FP16, 11-bit mantissa) in the right-hand cooperative tensor before multiplying against `bfloat` activations with `float` accumulation, as splash 1.9.0 and llama.cpp's Metal backend do. Routed IQ kernels in both decode (`moe_m2d.metal`) and prefill (`prefill_moe.metal`) round the block scale to `half` first before scaling integer grid entries. Two sensitive paths stay off half-rounded tiles: the **router (`ffn_gate_inp`)** remains exact BF16->FP32 (`simdgroup_float8x8` in decode, Metal 4 BF16->FP32 `matmul2d` in prefill), and the **GDN runtime state `S`** stays `fp32`. Correctness is enforced by four gates: `layer_check bits:0..39` (40/40 batch/tree invariance) and `layer_check head`, `spec==greedy` (`sample_check`, on three prompts), `pinned_check` (the first 30 positions of `LICENSE` against the CPU reference under GPU routing, with limits on the relative L2 error of the captures and the logits, and the same top token at every position), and `layer_check 0..39` against the FP32-weight CPU reference, where every output of a block must stay under a relative L2 limit for its kind of block and within 2% of its largest value. Greedy output stays comparable with splash token for token up to near-ties of the top two logits.
- **Draft-only.** The draft's weights, its copy of the LM head and its vocabulary subset change which tokens are proposed, not which are accepted. They can be lossy; the cost shows up as measured acceptance. The engine uses `AF4G64` 4-bit affine draft body weights and an `AF4G32` (5.0 bpw) 96,064-row draft head on `matmul2d`.
- **Lossy on the target.** Requantizing a target tensor changes the model. Output is then checked against the CPU reference of the requantized model plus a quality measure, not against splash. Not used on `main`.

## The output head

A greedy step needs only each row's best token, so it does not compute all 248,320 logits. The packer keeps the upper 4 bits of the head's 6-bit codes apart from the lower 2. With `x` a row's hidden state, `w` a token's weights and `u` the same weights from the upper bits alone, a logit is at most `x·u + |x| |w - u|`. The packer computes each token's `|w - u|` once. The step computes that limit for all tokens from the upper bits, then the exact logits of the tile of 32 tokens that looks best to each row. Only a tile whose limit reaches those logits can hold a better token. The step computes the exact logits of these tiles too, on average 116 of 7,760 a cycle on the benchmark's prompts, and takes the best. Text that the model finds hard to predict needs more. In raw documentation text, 8 rows need 21% of the tiles, and the step then reads 88% of the head's bytes. It would read more bytes than the full head if it needed over a third of the tiles.

The GPU rounds decoded weights to half precision and sums dot products in float32. The packer therefore decodes both `w` and `u` to IEEE-754 binary16 first, matching subnormal half scales too, and adds `sqrt(|w|^2 + |u|^2) / 2048` to `|w - u|` to cover float32 accumulation rounding across 2,048 dimensions. For a state whose squared norm sums below `1e-12`, the step sets a `1e30` norm bound and computes the exact logits of all tiles.

The result is the token that all logits would give, ties included. `tools/head_test.mm` compares the two for the states of a text, for tiny states, and for states that point along `w - u` of a token, where the logit comes within 3% of its limit. Sampling reads the logits, so it computes all of them.

## Why the engine does not use the Neural Engine

The whole model runs on the GPU. The Neural Engine and the GPU read the same DRAM, so work that is limited by bandwidth gains nothing from a move to the Neural Engine. The draft was the candidate, because its pass could overlap the verify step. At the draft's shapes, though, the Neural Engine reads weights at about 94 GB/s, which makes the draft slower there than on the GPU ([results.md](results.md#neural-engine)).

`src/ane.mm` remains as a way to try other work there. It runs MIL programs through the `AppleNeuralEngine` framework, with IOSurface-backed buffers that Metal can share, the way splash's `runtime/ane/Program.mm` does. Only `tools/ane_test.mm` uses it, and `make test` runs that check.

## Long context

`--max-context N` (default `Engine::kDefaultMaxContext = 32768`, validated against `qwen4exp.context_length` and available RAM) sizes the INT8 KV cache (256 `int8` codes and a `float` scale for each token and KV head, ~10 KB/token, the codes in blocks of 4 tokens as `kernels/kv_layout.h` describes) and QSA index buffers (`qsaIndex` `bfloat[maxQsaBlocks][128]`, ping-ponged `qsaPending` `bfloat[2][3][128]`, `qsaKeyTape[2]`). Attention splits scale up to `kAttnMaxSplits = 64` (`kAttnSplit = 64`, `kAttnPart = 258`).

Below position `p = 2051` (`complete = (p + 1) / 4 <= 512` complete blocks of 4 tokens), attention runs the dense GQA-8 kernels bit-identically to short-context decoding while `qsa_proj_k_commit_s8_r8` (or `_r16` above 8 rows) maintains the pooled block keys and pending open-block keys. From `p >= 2051`, `kernels/qsa.metal` runs the exact QSA indexer per `docs/spec/gdn_attention.md` §4: BF16->FP32 indexer q/k projections without half rounding (`qsa_proj_qk_m2d_s4_r8` and `_r16`, `qsa_prep_commit_s4_r8` and `_r16`), `matmul2d` scoring (`qsa_score_r8` and `_r16`), radix top-512 block selection with earliest-block tie-break plus the open tail block and ascending compaction (`qsa_select_compact`), and sparse GQA-8 `matmul2d(8,64,256)` attention (`attn_decode_qsa_m2d_b16` with 64-token / 16-block tiles + `attn_combine_qsa_f4`, `bps = 64`). `src/reference.cpp` mirrors the indexer so `LAYER_CHECK_LONG=3000`/`8000` covers it directly.

A step runs one of the two for all its rows. They sum in a different order, so the same row gets slightly different logits from each. `Speculator::generate` therefore keeps a verify tree on one side of position 2051. Plain decoding changes over at the same token, and the text stays the same with and without speculation.

Chunked prefill (`src/prefill.{hpp,mm}`, `kernels/prefill_*.metal`, `kMaxChunk = 2048`, zero extra weight RAM) populates the INT8 KV cache, pooled keys `0..(N/4)-1` in `qsaIndex`, and open-block raw keys `0..(N%4)-1` in `qsaPending`, then hands off to decode through `engine.setPrefillPosition(tokens, N)`. At default `--max-context 32768`, KV (340.8 MB), QSA state (21.1 MB), and split/QSA scratch (9.1 MB) add `349.7 MB` (`333.5 MiB`) over the 2K layout without QSA.

## Sampling

`src/sampling.{hpp,mm}` and `kernels/sampling.metal` implement stochastic decoding behind `--temperature`, `--top-k`, `--top-p`, `--min-p`, and `--seed` on `gorilla-alloy greedy`, `spec` and `bench`, and behind the matching request fields of `serve`. When `--temperature 0` (the default) or `--top-k 1`, the `Sampler` is not allocated. The step itself finds the best token of each row ([The output head](#the-output-head)), and the draft gets its [head start](GLOSSARY.md).

When `--temperature > 0` and `--top-k != 1`, the canonical filter order is `top-k -> min-p -> top-p` (always preserving top-1), seeded by a deterministic 64-bit `SplitMix64` PRNG (`SamplingRng`). Three vocab-split GPU kernels (`sampling_pass1_max`, `sampling_pass2_sum_extract`, `sampling_pass3_finish`; `kSampleSplits = 8`, `fast::exp2` with `kExpSkip = -36`) run directly inside the verify command buffer using identical split boundaries for single-row plain and multi-row speculative decoding. Pure temperature and `min-p` sample all verify rows on GPU into `target_.s.argmax`, enabling the draft's [head start](GLOSSARY.md) overlap; `top-k` and `top-p` pre-extract candidates (up to `kMaxExtract = 4096` per row, with exact CPU fallback on overflow) inside the verify command buffer before CPU tree-walking with a sandwich-bound cutoff.

Speculative verification preserves the exact target distribution over any verify tree. The walk starts at row 0. Each node draws its token exactly as plain sampling does, then moves to the child that is that token, or ends with it as the bonus token. The draw never looks at the tree, so a seed gives the same text with or without speculation, whatever earlier requests taught `LookupAcceptance`. `tools/sample_check.mm` validates GPU/CPU/tree synthetic cases (chi-square with Bonferroni correction and TV distance), seed determinism, and speculation against plain decoding token for token: at `T=0`, and for `--n` seeds with each of three sampling settings, on three short prompts and on one whose reply changes from dense to sparse attention.

## Correctness plan

1. CPU dequantization matches libggml bit for bit (`make test`, `tools/dequant_test.cpp`).
2. The reference kernels in `kernels/matmul.metal`, which no step of the engine runs, match the CPU to F32 rounding for every type (`tools/matmul_test.mm`). The shared routed IQ `half4` decoders in `kernels/iq_entry.h` (used by `moe_m2d.metal` and `prefill_moe.metal`) match `half(half(s) * g)` exactly for the first and last experts of each type (`tools/moe_decode_test.mm`).
3. The tokenizer matches HF `tokenizers` (`tools/tok_test.cpp`).
4. A slow CPU forward pass, built from the spec in `docs/spec/`, checks the GPU forward layer by layer.
5. Greedy tokens against splash on the bench prompts, with the logit margin reported at any divergence.
6. Speculative output must equal non-speculative greedy output, because verify kernels compute each row independently.
7. The lookup chain matches its definition, a search over every suffix length and start (`tools/lookup_test.cpp`).
8. The draft's proposals match a CPU draft with the same 4-bit weights to a few percent, and are the same bits with and without the head start (`tools/draft_check.mm`). A wrong proposal costs only speed, so no other check would show it. In every reply, the path that the GPU found has to be the one that the CPU finds; otherwise the reply ends with an error.

Over a whole sequence, the GPU and the CPU reference cannot stay token-identical: their bf16 results differ in the last bit here and there, and that is enough to flip a near-tie among the router's top 8 at almost every position (`tools/greedy_trace.mm` on the code prompt: 243 of 246 positions, the GPU's logit gap at the first flipped layer at most 0.056, median 0.004). Each flip swaps a low-weight expert, and the difference carries forward through the attention and GDN state. Fed the reference's tokens, the GPU picks the reference's token at 157 of 160 generated positions; at the other 3 the reference's token is the GPU's second choice, 0.15 to 0.31 below its first. A comparison with splash, whose kernels round differently again, is read the same way: identical up to a divergence at a near-tie, with the margin reported.
