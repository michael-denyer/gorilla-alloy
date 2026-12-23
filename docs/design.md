# Design

## Goal

Decode Qwen4-35B-A3B from `oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw` at 300 tok/s on short prompts on an M5 Pro (64 GB), with the GGUF's target weights unchanged and greedy output that differs from splash 1.9.0's only at near-ties of the top two logits, using hand-written Metal kernels and the Neural Engine. No llama.cpp, MLX or splash code runs at runtime.

## Model facts (from the GGUF header, `tools/` dump)

- 40 layers. Layers 3, 7, ..., 39 are gated full attention (16 query heads, 2 KV heads, head dim 256, partial M-RoPE). The other 30 are gated delta net (GDN) layers with a 4-tap causal convolution.
- The residual is 4 hyper-connection streams of 2048 values (8192 floats). Every mixer and FFN reads a gated mix of the streams and injects its output back into each stream. There is no other norm and no output norm.
- Every FFN is a 256-expert MoE (8 routed, intermediate 512) plus a shared expert.
- Layer 1 adds a hashed 2/3-gram embedding (PLE): 16 heads gather rows of a 160M-row IQ4_NL table (11.5 GB).
- Full-attention layers carry a QSA sparse-attention indexer. It only selects blocks once the context passes 512 blocks of 4 tokens.
- `blk.40` is an MTP (next-n) head. The DFlash2 draft (`incoai/Qwen4-35B-A3B-DFlash2`, BF16, 790 MB) is the speculative drafter splash uses.
- Weight types: IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S for experts; IQ4_XS, Q4_K, Q5_K, Q6_K and Q8_0 for dense matrices; BF16 and F32 for small tensors.

## Bytes read per step

`tools/active_bytes.py` sums the weights one decode step reads:

| Part | MB per step |
| --- | ---: |
| Dense matrices (projections, hyper-connection gates, router, shared expert) | 1,446 |
| LM head (Q6_K, 2048 x 248,320) | 417 |
| Routed experts, one token (8 of 256, 40 layers) | 376 |
| Total, one token | 2,239 |

With speculation, one verify step of T positions reads the dense 1.86 GB once, plus the union of the experts the T positions route to, plus the draft. The draft's five layers hold 246.5M parameters (about 140 MB at 4 bits with group scales); its head is the target's, which splash narrows to 96,064 rows (161 MB). The union of experts is what grows with T: each expert matrix triple is 1.17 MB on average, and with independent routing T = 16 positions would touch about 102 of 256 experts per layer (4.8 GB). Correlated routing between neighbouring tokens shrinks that; `tools/expert_union.py` counts it from a CPU target dump, and the engine logs the measured union.

Splash's bench (`bench/bench.py` in `/tmp/glimmer-bench`, run `20261220-012612`, greedy, thinking off, 3 rounds, `max_tokens` 512) scores "Decode, all short prompts" as the median over rounds of each round's mean of the six prompts' server-reported decode rates: 259.2 tok/s. Splash's cycles take 20.6 ms (median of 18 requests, range 19.5 to 22.2 ms) on every prompt. What varies is the yield: 2.8 tokens a cycle on prose to 7.9 on edit, from a best-first tree of about 10 draft rows (16 at most) over the DFlash2 draft's lattice, with prompt-lookup chains merged in. At splash's yields, a mean of 300 tok/s needs cycles of about 17.8 ms. A policy that yields 30% less, such as a single chain, needs about 12.5 ms. The GPU's streaming bandwidth (measured with `q4e bandwidth` once the GPU is free) sets the floor: cycle time >= bytes per cycle / bandwidth.

[GLOSSARY.md](GLOSSARY.md) defines the words of speculative decoding. The engine's verify rows (`buildVerify`, `src/speculate.mm`) are a best-first tree of 7 draft rows under splash's prior (7 measured fastest on the GPU, `docs/results.md`; the replays below used 10), of which a prompt-lookup chain (`lookupChain`, `src/lookup.cpp`) may take up to 2 rows where it proposes. The chain follows the tree's rows where its tokens match, and its own rows replace the tree's latest. Offline replays (`q4e replay` over the CPU reference's greedy continuations of the code, prose and edit prompts: 160, 160 and 102 tokens) give 4.85, 2.89 and 7.85 tokens a cycle, against 4.85, 2.89 and 7.29 without the chain. Adding the chain's rows beside the tree gives the same yields at more rows, and a chain of up to 5 rows inside the budget loses on code (4.57).

## Weight formats and numerics

The engine stores target weights in its own tile-of-64 layouts without requantizing them. Changes fall into three kinds, which differ in what they cost the correctness check:

- **Lossless on target weights (numerics contract).** Target GGUF weights (Ora 3.5 bpw) are unchanged on disk and decoded losslessly. Metal 4 `matmul2d` kernels (non-router dense projections, LM head, hyper-connection projections, and routed + shared experts) round decoded weights to `half` (FP16, 11-bit mantissa) in the right-hand cooperative tensor before multiplying against `bfloat` activations with `float` accumulation — matching splash 1.9.0 and llama.cpp's Metal backend. Two sensitive paths stay off half-rounded tiles: the **router (`ffn_gate_inp`)** remains exact BF16->FP32 (`simdgroup_float8x8`), and the **GDN runtime state `S`** stays `fp32`. Correctness is enforced by five gates: `layer_check bits:0..39` (40/40 batch/tree invariance) and `layer_check head`, `spec==greedy` (12/12 across `--rows 7/10/15`), `pinned_check` (the first 30 positions of `LICENSE` against the CPU reference under GPU routing, with limits on the relative L2 error of the captures and the logits, and the same top token at every position), direct matmul checks against FP64 CPU with `__fp16`-rounded weights (`< 1e-5`), and `layer_check 0..39` against the FP32-weight CPU reference, where every output of a block must stay under a relative L2 limit for its kind of block and within 2% of its largest value. Greedy output stays comparable with splash token for token up to near-ties of the top two logits.
- **Draft-only.** The draft's weights, its copy of the LM head and its vocabulary subset change which tokens are proposed, not which are accepted. They can be lossy; the cost shows up as measured acceptance. The engine uses `AF4G64` 4-bit affine draft body weights and an `AF4G32` (5.0 bpw) 96,064-row draft head on `matmul2d`.
- **Lossy on the target.** Requantizing a target tensor changes the model. Output is then checked against the CPU reference of the requantized model plus a quality measure, not against splash. Not used on `main`.

## Where the Neural Engine helps

The ANE and the GPU read the same DRAM, so moving bandwidth-bound work to the ANE does not create bandwidth. It helps where the GPU leaves bandwidth or time unused:

1. Draft pipelining. The draft's forward runs on the ANE for block t+1 while the GPU verifies block t, assuming block t is accepted in full; on a partial acceptance the draft re-runs from the accepted prefix. This takes the draft's time off the critical path when acceptance is high.
2. Prefill. Dense prefill work is compute-bound, which is where the ANE adds throughput (splash measured this for dense models). Candidates: the shared expert, the hyper-connection gates and the mixer projections of prompt chunks.

Both are measured against the GPU alone; a split that loses is switched off. The ANE runs MIL programs through the `AppleNeuralEngine` framework with IOSurface-backed buffers shared with Metal, the way splash's `runtime/ane/Program.mm` does on this OS, or through Core ML if that proves too fragile.

## Long context

`--max-context N` (default `Engine::kDefaultMaxContext = 32768`, validated against `qwen4exp.context_length` and available RAM) sizes the INT8 KV cache (`int8[maxContext][2][256]` codes + `float[maxContext][2]` scales, ~10 KB/token) and QSA index buffers (`qsaIndex` `bfloat[maxQsaBlocks][128]`, ping-ponged `qsaPending` `bfloat[2][3][128]`, `qsaKeyTape[2]`). Attention splits scale up to `kAttnMaxSplits = 64` (`kAttnSplit = 64`, `kAttnPart = 258`).

Below position `p = 2051` (`complete = (p + 1) / 4 <= 512` complete blocks of 4 tokens), attention runs the dense GQA-8 kernels bit-identically to short-context decoding while `qsa_proj_k_commit_s8_r8` maintains the pooled block keys and pending open-block keys. From `p >= 2051`, `kernels/qsa.metal` runs the exact QSA indexer per `docs/spec/gdn_attention.md` §4: BF16->FP32 indexer q/k projections without half rounding (`qsa_proj_qk_m2d_s4_r8`, `qsa_prep_commit_s4_r8`), `matmul2d` scoring (`qsa_score_r8`), radix top-512 block selection with earliest-block tie-break plus the open tail block and ascending compaction (`qsa_select_compact`), and sparse GQA-8 `matmul2d(8,64,256)` attention (`attn_decode_qsa_m2d_b16` with 64-token / 16-block tiles + `attn_combine_qsa_f4`, `bps = 64`). `src/reference.cpp` mirrors the indexer so `LAYER_CHECK_LONG=3000`/`8000` covers it directly.

Chunked prefill (`src/prefill.{hpp,mm}`, `kernels/prefill_*.metal`, `kMaxChunk = 2048`, zero extra weight RAM) populates the INT8 KV cache, pooled keys `0..(N/4)-1` in `qsaIndex`, and open-block raw keys `0..(N%4)-1` in `qsaPending`, then hands off to decode through `engine.setPrefillPosition(tokens, N)`. At default `--max-context 32768`, KV (340.8 MB), QSA state (21.1 MB), and split/QSA scratch (9.1 MB) add `349.7 MB` (`333.5 MiB`) over the 2K layout without QSA.

## Sampling

`src/sampling.{hpp,mm}` and `kernels/sampling.metal` implement exact stochastic decoding behind `--temperature`, `--top-k`, `--top-p`, `--min-p`, and `--seed` on `q4e greedy`, `q4e spec`, and `q4e bench`. When `--temperature 0` (the default), the `Sampler` is not allocated and the existing `argmax_rows_v4` path with the draft's [head start](GLOSSARY.md) runs unchanged, keeping greedy output bit-identical.

When `--temperature > 0`, the canonical filter order is `top-k -> min-p -> top-p` (always preserving top-1), seeded by a deterministic 64-bit `SplitMix64` PRNG (`SamplingRng`). A single-threadgroup GPU kernel (`sampling_extract_sample_row`, `precise::exp` with Neumaier summation) handles pure temperature / `min-p` sampling in one dispatch and extracts candidate `(id, logit)` pairs (up to `kMaxExtract = 4096`, with exact CPU fallback on overflow) using a sandwich-bound cutoff for `top-k` / `top-p`.

Speculative verification preserves the exact target distribution over any verify tree. The walk starts at row 0. Each node draws its token exactly as plain sampling does, then moves to the child that is that token, or ends with it as the bonus token. The draw never looks at the tree, so a seed gives the same text with or without speculation, whatever earlier requests taught `LookupAcceptance`. `tools/sample_check` validates GPU/CPU/tree synthetic cases (chi-square with Bonferroni correction and TV distance), seed determinism, and speculation against plain decoding token for token: at `T=0`, and for `--n` seeds with two sampling settings, on three prompts. `--adaptive-rows` (`VerifyBudget`-style prefix truncation with online EMA step-cost calibration) is available on `q4e bench` and defaults off (`--rows 7` / `T=8` remains optimal on the measured curve).

## Correctness plan

1. CPU dequantization matches libggml bit for bit (`make test`, `tools/dequant_test.cpp`).
2. GPU matmul matches the CPU to F32 rounding for every type (`tools/matmul_test.mm`).
3. The tokenizer matches HF `tokenizers` (`tools/tok_test.cpp`).
4. A slow CPU forward pass, built from the spec in `docs/spec/`, checks the GPU forward layer by layer.
5. Greedy tokens against splash on the bench prompts, with the logit margin reported at any divergence.
6. Speculative output must equal non-speculative greedy output, because verify kernels compute each row independently.
7. The lookup chain matches its definition, a search over every suffix length and start (`tools/lookup_test.cpp`).
8. The draft's proposals match a CPU draft with the same 4-bit weights to a few percent, and are the same bits with and without the head start (`tools/draft_check.mm`). A wrong proposal costs only speed, so no other check would show it. In every reply, the path that the GPU found has to be the one that the CPU finds; otherwise the reply ends with an error.

Over a whole sequence, the GPU and the CPU reference cannot stay token-identical: their bf16 results differ in the last bit here and there, and that is enough to flip a near-tie among the router's top 8 at almost every position (`tools/greedy_trace.mm` on the code prompt: 243 of 246 positions, the GPU's logit gap at the first flipped layer at most 0.056, median 0.004). Each flip swaps a low-weight expert, and the difference carries forward through the attention and GDN state. Fed the reference's tokens, the GPU picks the reference's token at 157 of 160 generated positions; at the other 3 the reference's token is the GPU's second choice, 0.15 to 0.31 below its first. A comparison with splash, whose kernels round differently again, is read the same way: identical up to a divergence at a near-tie, with the margin reported.
