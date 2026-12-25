# Draft Investigation: Improving DFlash2 Speculative Decoding

This document records the investigation, measurements, rejected hypotheses, and implementation plan for improving end-to-end decode speed on `gorilla-alloy` (`Qwen4-35B-A3B-Ora-3.5bpw` + `incoai/Qwen4-35B-A3B-DFlash2`) by targeting **draft acceptance** rather than further kernel micro-optimization. It also evaluates which ideas from [Recurloop (arXiv:2612.03907)](https://arxiv.org/html/2612.03907v1) fit Apple Silicon and DFlash2's block-parallel design.

The core discipline throughout: **measure the actual bottleneck before spending compute on training, and validate every heuristic on a held-out prompt set before changing defaults.**

![DFlash2 Draft Pipeline & Where Tokens Are Lost](../assets/draft-bottleneck-anatomy.jpg)

---

## 1. Motivation & Latency Budget

On a quiet M5 Pro (20 GPU cores, 64 GB unified memory, 273.5 GB/s measured streaming bandwidth), `v0.2.0` (`docs/results.md`) decodes short prompts at **256.6 tok/s** median:

- **Target verify (`T=8` rows):** ~**17.92 ms** (heavily DRAM-bound on `moe_m2d_chained` and dense projections).
- **DFlash2 draft (`M=8` parallel block):** ~**1.40 ms** (**276.61 MB** total read per step: `14.75 MB` context `fc` + `ctx_kv`, `138.61 MB` 5-layer AF4G64 body, `122.96 MB` AF4G32 narrow head, `0.29 MB` selector proj → **1.011 ms** pure DRAM bytes floor).
- **Serial queue overlap fact (`src/speculate.mm`):** `draft_.proposeAhead()` submits right after `verify.commitAsync()` on the **same serial Metal queue**. It overlaps host-side verify/accept overhead, **not** the target GPU verify pass itself (`cycle ≈ verify_gpu + draft_gpu ≈ 19.32 ms`).

Because `gorilla-alloy bench` scores the **mean of the six prompts' decode rates**, every extra millisecond of draft time directly penalizes cycle time:

| Change (holding `v0.2.0` `19.32 ms/cyc` baseline) | Mean tok/s | Δ tok/s | Prose tok/s |
| --- | ---: | ---: | ---: |
| Baseline (`1.40 ms` draft, `17.92 ms` verify) | 257.6 | — | 141.3 |
| `+0.5` acc/cyc (all prompts) | 283.5 | **+25.9 (+10.0%)** | 167.2 |
| `+1.0` acc/cyc (all prompts) | 309.4 | **+51.8 (+20.1%)** | 193.1 |
| `+0.5` acc/cyc (prose only) | 261.9 | +4.3 (+1.7%) | 167.2 |
| `+1.0` acc/cyc (prose only) | 266.2 | +8.6 (+3.3%) | 193.1 |
| `+2.0` acc/cyc (prose only) | 274.8 | +17.3 (+6.7%) | 244.8 |
| `+0.5` acc/cyc **and** `+1.0 ms` draft | 269.5 | +11.9 (+4.6%) | 159.0 |
| `+1.0` acc/cyc **and** `+2.0 ms` draft | 280.3 | +22.7 (+8.8%) | 175.0 |
| `0` acc/cyc and `+1.0 ms` draft | 244.9 | −12.7 (−4.9%) | 134.4 |

**Break-even rule of thumb:** every **`+1.0 ms`** of extra draft latency requires **`~+0.26 acc/cyc`** across all prompts just to break even (`+0.5 acc/cyc` buys up to `+1.94 ms`; `+1.0 acc/cyc` buys up to `+3.88 ms`).

---

## 2. Methodology: Measuring Where Tokens Are Actually Lost

Before proposing any architecture or training change, we separated four distinct hypotheses using read-only diagnostics on `tools/bench_prompts.json` (6 prompts, 2,602 generated tokens, 580 cycles) **plus** a disjoint 30-prompt held-out set (5 prompts × 6 categories, **10,606 generated tokens**):

1. **Vocabulary coverage (`kNarrow`):** Is the narrow draft head (`[0, 95744) ∪ [248000, 248320)`, `96,064` rows) missing target tokens?
2. **Calibration / tree construction:** Are the target's tokens already in DFlash2's top-16 candidates (`Lattice::ids[p][0..15]`) and getting dropped by Splash's `kPrior`, `edge_scale`, `temp`, `children`, or `rows=7` budget?
3. **Target / quantization mismatch at `p0`:** Even when the **exact true anchor token** is visible (no `<|MASK|>`), does DFlash2 disagree with `Ora-3.5bpw`?
4. **Block-parallel mask blindness (`p1..p6`):** How steeply does unary accuracy drop once positions only see `<|MASK|>` instead of the actual preceding token, and how much does the 256-dim bilinear selector recover?

### 2.1 Live Speculation Breakdown (`tools/bench_prompts.json`)

Deterministic greedy run (`rows=7, children=4, lookup=15, max_tokens=512`; uncooled run where verify drifted 19.75 → 21.94 ms — acceptance numbers are independent of thermal drift):

| Prompt | Gen | Cyc | Acc/cyc | Rate | `kNarrow` miss (all gen) | Real mis `d0..d6` / `d7` cap | `IN_top16` (of `d0..d6`) | `out_top16` (of `d0..d6`) | TF `tree7` / `oracle16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prose` | 413 | 160 | 1.58 | 22.6% | 5 (1.21%) | 160 / **0** | 93 (58.1%) | **62 (38.8%)** | 1.68 / 2.93 |
| `code` | 512 | 97 | 4.28 | 61.1% | 0 (0.00%) | 62 / **34** | 51 (82.3%) | 11 (17.7%) | 4.81 / 6.21 |
| `json` | 512 | 99 | 4.17 | 59.6% | 1 (0.20%) | 65 / **33** | 36 (55.4%) | 28 (43.1%) | 4.96 / 5.85 |
| `edit` | 224 | 45 | 3.98 | 56.8% | 0 (0.00%) | 34 / **11** | 25 (73.5%) | 9 (26.5%) | 4.30 / 5.63 |
| `math` | 429 | 72 | 4.96 | 70.8% | 3 (0.70%) | 36 / **36** | 28 (77.8%) | 5 (13.9%) | 5.29 / 6.46 |
| `sql` | 512 | 107 | 3.79 | 54.1% | 0 (0.00%) | 82 / **24** | 65 (79.3%) | 17 (20.7%) | 4.14 / 5.67 |
| **All** | **2602** | **580** | **3.49** | **49.8%** | **9 (0.35%)** | **439 / 138** | **298 (67.9%)** | **132 (30.1%)** | **4.25 / 5.50** |

### 2.2 Teacher-Forced Marginal Accuracy (`p = 0..6`)

Replaying every generated token's exact target captures through `DraftModel` (`unary top-1 / selector top-1 / top-4 / top-16`):

| Prompt | `p0` | `p1` | `p2` | `p3` | `p6` |
| --- | --- | --- | --- | --- | --- |
| `prose` | 62.1 / 61.2 / 85.7 / 94.4% | 39.4 / **48.2** / 62.8 / 77.9% | 29.5 / **34.9** / 46.3 / 64.4% | 17.8 / **24.2** / 34.7 / 55.5% | 8.4 / **15.8** / 24.6 / 43.1% |
| `code` | 90.2 / 90.0 / 97.5 / 99.0% | 82.5 / 86.3 / 93.7 / 97.3% | 77.8 / 82.7 / 89.8 / 94.1% | 72.0 / 79.3 / 86.2 / 93.3% | 51.9 / 69.3 / 73.7 / 86.7% |
| `math` | 95.6 / 95.1 / 98.6 / 99.3% | 89.7 / 91.6 / 95.3 / 98.4% | 83.6 / 87.1 / 93.7 / 98.1% | 80.7 / 86.4 / 92.0 / 97.2% | 63.7 / 81.0 / 85.3 / 94.1% |
| **All** | **86.5 / 86.4 / 95.3 / 98.1%** | **76.8 / 80.3 / 88.2 / 93.2%** | **69.4 / 74.8 / 82.6 / 89.4%** | **63.0 / 70.5 / 77.4 / 86.3%** | **46.2 / 59.8 / 65.4 / 78.6%** |

Key takeaways:

1. **`kNarrow` is not a bottleneck (closed):** Only **9 / 2,602 (0.346%)** bench tokens and **20 / 10,606 (0.189%)** held-out tokens miss `kNarrow` (`prose` 0.74%, `math` 0.22%, `code` 0.11%, `json/edit/sql` **0.00%**). Splash's larger `148,288` subset misses the exact same tokens. Expanding to full vocab (`+195 MB`, `+0.71 ms` floor) is strongly negative ROI.
2. **DFlash2 `p0` on `prose` is near the small `blk.40` MTP probe, but trails on `code`:** On `prose` `p0` (real anchor visible), DFlash2 achieves **62.1% top-1 / 85.7% top-4**, vs `blk.40` MTP's 48-token probe at **62.5% (30/48) top-1 / 91.7% top-4** (`docs/results.md`). On `code`, MTP reached **95.8%** top-1 vs DFlash2's **90.2%**. The −6 pp prose top-4 gap and `code` top-1 gap are clear target/QAT alignment opportunities without changing architecture.
3. **Mask blindness dominates `p1..p6`:** On `prose`, unary top-1 falls **−22.7 pp** from `p0` (62.1%) to `p1` (39.4%) and reaches **8.4%** at `p6`. The 256-dim bilinear selector carries massive weight recovering that conditioning gap (**+13.6 pp** overall at `p6`, **+17.4 pp** on `code` `p6`, **+7.4 pp** on `prose` `p6`).
4. **Block cap on structured tasks:** **138 / 580 cycles (23.8%)** hit `d7` (full 7-token match: `math` 50%, `code` 35%, `json` 33%, `prose` 0%). Raising `rows > 7` still loses end-to-end because `T=9` crosses the target's `ROW8 → ROW16` padding knee (`v/d = 9.315 + 0.535*T`).

---

## 3. Zero-Retraining Calibration Check (Bench vs. 30 Held-Out Prompts)

On the 6 bench prompts alone, tuning `edge_scale`, `temp`, and `depth_bias` looked promising (`edge_scale=0.75, temp=1.25, kPrior` reached `3.565` vs `3.494`, **+0.071 acc/cyc**). Testing the exact same grid on **30 disjoint held-out prompts (10,606 generated tokens)** caught that it was **pure 6-prompt overfitting**:

| Policy (`rows=7`, no lookup) | Bench pooled (Δ) | Held-out pooled (Δ) | Held-out wins / losses |
| --- | ---: | ---: | ---: |
| **Baseline** (`ch=4, s=0.7, e=1.0, T=1.0, kPrior`) | 3.494 (—) | **3.586** (—) | — |
| `edge_scale=0.0` (no selector) | 3.313 (−0.181) | 3.361 (−0.225) | 2 / 25 |
| `edge_scale=0.85` | 3.517 (+0.023) | 3.590 (+0.004) | 10 / 11 |
| `temp=1.25` | 3.533 (+0.039) | 3.564 (−0.022) | 9 / 12 |
| `depth_bias=-0.3` | 3.533 (+0.039) | 3.569 (−0.018) | 9 / 13 |
| `children=2` | 3.491 (−0.003) | 3.520 (−0.066) | 4 / 16 |
| `e=0.75, T=1.25, kPrior` *(6-prompt winner)* | 3.565 (+0.071) | **3.584 (−0.002)** | 10 / 14 |

**Conclusion:** Zero-retraining tree/selector/calibration tuning is **exhausted**. Splash's default `kPrior` + `edge_scale=1.0` + `temp=1.0` + `children=4` already sits at the out-of-sample optimum (and `edge_scale=0.0` confirms the selector itself is worth **+0.225 acc/cyc**). Any real gain now requires **training or adapting the draft weights**.

---

## 4. Mapping Recurloop Ideas to M5 Pro Hardware

![Recurloop Ideas vs. M5 Pro Cache & Parallelism](../assets/draft-loop-vs-slc.jpg)

[Recurloop (arXiv:2612.03907)](https://arxiv.org/html/2612.03907v1) reuses shared weights along two axes with **asymmetric two-stream multiplexing** and **gated RMS-rescaled feedback**:

- **Full 5-layer vertical loop (bad fit on M5 Pro):** All 5 DFlash2 layers occupy **138.6 MB** in `AF4G64`, exceeding the M5 Pro SLC (~24–48 MB). Looping all 5 layers rereads DRAM (+0.51 ms floor, ~+0.7–0.9 ms wall), requiring **+0.20–0.23 acc/cyc** just to break even.
- **1-layer gated RMS-rescaled refinement loop (sweet spot):** Running Layers 1–4 once and iterating **Layer 5 (`27.7 MB` AF4G64)** with gated RMS-rescaled feedback preserves `M=8` parallelism and stays near SLC residency (+0.10 ms floor, ~+0.15–0.30 ms wall), needing only **+0.04–0.08 acc/cyc** to break even.
- **Horizontal cross-token loop (incompatible):** Iterating across `p0..p6` sequentially turns one parallel `M=8` pass into seven serial `M=1` passes (~3.5 ms+ body DRAM floor alone).

---

## 5. Ranked Experiment Plan

| Rank | Experiment | Est. gain | Draft latency Δ | Eng / training cost | Status |
| :---: | --- | --- | --- | --- | --- |
| **1** | Zero-retraining calibration (`edge_scale`, `temp`, `kPrior`) | ~0.00 acc/cyc (held-out) | 0 ms | Done | **Closed (already optimal)** |
| **2** | **Continued on-policy KD + 4-bit QAT of existing DFlash2** on `Ora-3.5bpw` captures & top-32 logits + selector loss | +0.2–0.5 acc/cyc (+10–25 tok/s) | **0 ms** (drop-in) | Low (~1–2 hrs on 1× H100, ~$3–$6) | **Next (exporter ready)** |
| **3** | **1-layer gated RMS-rescaled vertical loop** on top of DFlash2 (`M=8` parallel) | −0.059 `sel_ch` (480 held-out anchors) | ~+0.15–0.30 ms | Medium (small `draft.mm` loop + training) | **NO-GO (see §6 Option A)** |
| **4** | **Two-pass block refinement** (pass 2 embeds pass-1 `tok_hat`) | Attacks −22.7 pp `p0→p1` drop | ~+0.3–0.4 ms | High | Research follow-up |
| **5** | From-scratch Recurloop drafter (vertical + horizontal) | Likely negative | >+2.0 ms | Very high | **Skip** |
| **6** | Expand `kNarrow` to full vocab | <+2 tok/s | +0.71 ms floor | Low | **Skip (0.19% miss)** |

---

## 6. Minimal KD + QAT Pipeline & `feat/extract-kd` Exporter

![Minimal On-Policy KD + 4-Bit QAT Pipeline](../assets/draft-kd-qat-pipeline.jpg)

This branch (`feat/extract-kd`) adds `Prefill::extract` (`src/prefill.{hpp,mm}`) and `tools/extract_kd.mm` without changing any existing `Prefill::ingest` or decode behavior:

- Runs full layer-39 MoE + `finalHyper` across every row in a chunk (instead of `lastRow` only).
- Evaluates `output.weight` in **64-row BF16 batches** using existing `prefill_dense_14`, then extracts exact **top-32** `(id: u32, logit: f16)` per row across CPU cores.
- Smoke verification (`extract_kd --smoke`): **46/50 (92.0%)** exact top-1 match against `Engine::forward` (row-by-row BF16 prefill vs sequential drift), capture mean cosine **0.993308**, and exact last-token agreement (`2 == 2`) with standard `Prefill::ingest`.

### `q4kd-v1` Dataset Format

- `tokens.u32`: `[N]` `uint32` token IDs
- `doc_offsets.u64`: `[D+1]` cumulative document boundaries (prevents cross-doc attention/conv)
- `doc_meta.jsonl`: `{doc_idx, tag, start, length}` per document for category weighting
- `captures.bf16`: `[N, 5, 2048]` `bfloat16` mixer-mix captures (20 KB/token)
- `topk_ids.u32` / `topk_vals.f16`: `[N, 32]` next-token target logits predicting `tokens[t+1]` (192 B/token)
- `kd_meta.json`: schema metadata, layer IDs `[20, 24, 28, 32, 36]`, totals, throughput

### Local 200K-Token Prototype Run

Exported cleanly on M5 Pro in **142.2 s (1,407 tok/s)** across **152 documents / 200,000 tokens** (`q4kd-v1`):

| File | Size | Integrity check |
| --- | ---: | --- |
| `captures.bf16` (`[200000, 5, 2048]`) | 4,096.00 MB | 0 non-finite (100-row sample), RMS `0.457–0.741` (med `0.573`) |
| `topk_ids.u32` (`[200000, 32]`) | 25.60 MB | max ID `248,293 < 248,320` |
| `topk_vals.f16` (`[200000, 32]`) | 12.80 MB | 0 non-finite |
| `tokens.u32` (`[200000]`) | 0.80 MB | causal align: all `top-1 70.9% / top-32 94.9%`, on-policy `top-1 88.8% / top-32 95.0%` |
| `doc_offsets.u64` + `doc_meta.jsonl` | 1.2 KB | monotonic, `D = 152`, `end = 200,000` |

Token mix: `docs_prose` **95,252 (47.6%)**, `cpp_src` **89,022 (44.5%)**, `onpolicy_heldout_*` **12,587 (6.3%)**, `onpolicy_bench_*` **3,139 (1.6%)**.

> **Important train/eval hygiene & chat-template caveat:** `onpolicy_bench_*` was included in this prototype export only to verify extraction and alignment on the benchmark distribution. Exclude `onpolicy_bench_*` and `onpolicy_heldout_*` rows (both excluded by default in `tools/train_dflash2_kd.py`). The prototype ablations below ran on `kd_clean_250k` (**48,686 fresh on-policy tokens** from the pre-fix `tools/harvest_rollouts.py`, 0 bench/held-out leaks, `all: top-1 73.7% / top-32 95.5%`, `on-policy: top-1 87.5% / top-32 97.5%`). **Review finding:** that pre-fix harvester omitted the `system` turn (`"Reasoning effort is set to off."`) and `<think></think>` used by `chatPrompt()` in `src/chat.mm` and appended `<|im_end|>\n` even when generation hit `max_tokens` (76/94 rollouts). Re-extracting 16 of those rollouts with the exact server template lifted teacher top-1 match from **91.25% → 97.66%** (**85.4% → 98.2%** on the first 32 tokens). `tools/harvest_rollouts.py` is now fixed to emit the exact `src/chat.mm` template and append `<|im_end|>\n` only when `finish_reason == "stop"`, so real training runs should rebuild `rollouts.tsv` and re-extract before training.

**Trainer overlap:** `tools/train_dflash2_kd.py` is kept here as the PyTorch/CUDA reference for `q4kd-v1` top-32 KL distillation and 4-bit body QAT. For Apple Silicon MLX fine-tuning from `GDEX` v1 shards, see [`tools/draft_train/train_dflash2_mlx.py`](../tools/draft_train/train_dflash2_mlx.py) (merged in PR #46); porting `q4kd-v1` top-32 KL into the MLX trainer is planned as a follow-up.

### Prototype MPS Training Ablations (500 Steps, M5 Pro)

Using `tools/train_dflash2_kd.py` (FP32 master weights, BF16 autocast, `batch_anchors=8`, `max_ctx=512`, `qat_frac=0.30`). Note that `draft_headroom`, the `rms_gate`/`soft_emb` ablation scripts, and the 30 held-out prompts used for evaluation below were local prototype scripts and are not committed in this PR, and all runs below used the pre-fix chat template noted above.

- **v1 (`adapted_500`, 3m 10s):** unfrozen codebooks, `lr=3e-5`, `sel_weight=0.50`, `ce_weight=0.25`. Loss dropped `4.88 → 4.23–4.46` (`sel 2.39 → 1.78–1.97`), and flipping on `AF4G64`/`AF4G32` QAT at step 375 caused a **`+0.24` total loss shock** (`4.46 → 4.70`).
- **v2 (`adapted_v2_500`, 2m 27s):** `--freeze-codebooks`, `lr=1.5e-5`, `sel_weight=0.10`, `ce_weight=0.10`, `--onpolicy-weight 8.0`, `--prose-weight 2.5`, pre-quantized frozen head cache. Live scale logging caught **`l_std` shrinking 18% (`2.59 → 2.13`) while `e_std` held (`3.59 → 3.68`)**, over-weighting `edges` inside `buildVerify`.
- **v2 rescaled (`adapted_v2_500_cal`, zero retraining):** scaling `norm.weight × 1.216` and `hidden_projection.weight × 0.802` restored base `(l_std, e_std)` ratio and immediately cured `raw_top1` pruning (`69 → 55`).

| Deterministic `draft_headroom` (6 bench prompts) | Base DFlash2 | v1 (`adapted_500`) | v2 (unscaled) | v2 (rescaled) |
| --- | ---: | ---: | ---: | ---: |
| Live pooled `acc/cyc` | **3.486** | 3.388 (−0.098) | 3.454 (−0.032) | **3.477** (−0.009) |
| `code` / `json` / `math` / `prose` `acc/cyc` | `4.28 / 4.17 / 4.96 / 1.58` | `4.17 / 4.22 / 4.88 / 1.43` | `4.21 / 4.22 / 5.13 / 1.50` | **`4.38 / 4.28` / `4.96 / 1.57`** |
| `prose` `p0` top-1 / top-4 | `62.1 / 85.7%` | `61.9 / 85.9%` | `63.1 / 87.1%` | **`63.3 / 87.1%`** |
| `out_top16_in_narrow` misses | 132 | 126 | **118** | **124** |
| `TF oracle_top16` | 5.50 | 5.50 | **5.51** | **5.51** |
| `raw_top1` pruned out of tree-7 | **53** | 70 (+17) | 69 (+16) | **55 (+2)** |
| `sel_top1` pruned out of tree-7 | **59** | 89 (+30) | 78 (+19) | 74 (+15) |

**Key lesson:** Only 500 steps (~4,000 anchors, 1.6% of `kd_clean_250k`) already improved candidate recall (`out_top16_in_narrow: 132 → 118–124`) and nudged `prose p0` (`62.1% → 63.3%`, top-4 `85.7% → 87.1%`; within sampling noise of the 48-token `blk.40` MTP probe at `62.5% = 30/48`), **and** demonstrated that logit/edge scale preservation is mandatory when dropping into `buildVerify`'s fixed `kPrior`.

### Option A: Controlled 1-Layer Loop Ablation (480 Disjoint Held-Out Anchors)

To test Rank 3 before writing any Metal kernels, we ran three matched 500-step arms on `kd_clean_250k` (`lr=1.5e-5`, `--freeze-codebooks`, `onpolicy_weight=8.0`, `prose_weight=2.5`, `sel_weight=0.10`, `ce_weight=0.10`, no QAT) and evaluated all of them on **480 disjoint held-out anchors** (`80/cat × 6` from `kd_200k`'s `onpolicy_heldout_*` rows):

- **`none`:** 0-loop KD control (0 extra params, 0 extra latency).
- **`rms_gate`:** Recurloop-style 1-layer vertical loop re-running Layer 4 (`27.7 MB` AF4G64) with gated RMS-rescaled hidden feedback (`2048→128→2048`, +0.53M params) on `[anchor, MASK×7]`.
- **`soft_emb`:** Causal two-pass refinement re-running Layer 4 after injecting pass-1's top-16 soft predicted token embeddings (`tokens[a+1..a+6]`) into masked rows `2..7` (+8.39M params).

| Arm (`480` held-out anchors) | Extra cost (est.) | `KL` | `CE` | `sel_CE` | `sel_ch` | `p1` top-1 / sel | `prose p1_sel` | `prose sel_ch` | `prose o4` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_0` (step 0) | 0 ms | 2.4969 | 2.6569 | 1.6307 | **3.656** | — | 52.5% | 1.950 | 2.900 |
| `none` (0-loop KD control) | 0 ms | 2.2109 | 2.4021 | 1.3997 | 3.642 | `69.1 / 72.7%` | 51.2% | **2.013** | **2.925** |
| `rms_gate` (L4 loop on `<\|MASK\|>`) | ~+0.15–0.30 ms | 2.2077 | 2.4049 | 1.3808 | 3.583 | `68.9 / 73.1%` | 50.0% | 1.887 | 2.875 |
| **`soft_emb`** (causal pass-1 emb → rows `2..7`) | ~+0.65–0.85 ms | **2.1405** | **2.3814** | **1.3616** | 3.646 | **`70.8 / 73.5%`** | **`53.8%`** | 2.000 | **2.925** |

**Option A conclusion:**

1. **`rms_gate` is a clean NO-GO:** Re-running Layer 4 on the same `<|MASK|>` inputs barely moved `KL` (**−0.0032**) and hurt acceptance (`sel_ch: 3.642 → 3.583`, `prose sel_ch: 2.013 → 1.887`). Do not implement a pure vertical loop over `<|MASK|>` in Metal.
2. **`soft_emb` confirms the real mechanism:** Causally shifting pass-1 predicted token embeddings into rows `2..7` dropped `KL` by **−0.0704** (22× more than `rms_gate`) and lifted `p1` unary top-1 by **+1.7 pp** (`69.1% → 70.8%`). On `prose p1_sel`, `51.2% → 53.8%` is only **+2 anchors out of 80**, so treat that slice as directional rather than significant. Re-running the full 123 MB narrow head for pass 1 costs ~+0.65–0.85 ms/cyc (~+0.17–0.22 acc/cyc break-even), and `p6` regressed (`58.8% → 54.8%`) after only 500 steps due to cascading pass-1 errors.
3. **Gate before writing Metal kernels:** Only implement `soft_emb` in `src/draft.mm` if a longer training run (1–2M tokens, H100) using a **cheap low-rank/bottleneck pass-1 head** clears **+0.25 acc/cyc offline over `none`** without regressing `p4..p6`.

### Training & Stop/Go Gate (Not Yet Run)

- **Init:** existing `incoai/Qwen4-35B-A3B-DFlash2` (`model.safetensors`, 790 MB BF16). Target `token_embd` and `output.weight` remain frozen.
- **Loss:** `KL(target_top32 || draft_narrow)` + hard-target cross-entropy (`ce_weight * ce_loss`) at **every in-vocabulary position** over `p=0..6` + pairwise selector edge loss on `(true_prev, true_next)` vs top-16 hard negatives.
- **QAT:** straight-through `AF4G64` (body) and `AF4G32` (head) fake-quant during the final 30% of steps to match `src/draft.mm`'s exact load-time quantizer.
- **Plug-in:** zero C++ or Metal changes — export the same 81-tensor BF16 `model.safetensors` schema and evaluate with `build/gorilla-alloy bench --draft ...`.
- **Go:** cooled `gorilla-alloy bench --rounds 5` improves pooled `acc/cyc` by **≥ +0.20** and `prose` by **≥ +0.25** without regressing `code`/`math`/`json`.
- **Stop / pivot to Rank 4 (`soft_emb`):** if on-policy KD + QAT on the corrected chat template moves `acc/cyc` by **< +0.10**, the remaining gap is architectural (`<|MASK|>` blindness). Do **not** pursue Rank 3 (`rms_gate`, NO-GO above); only investigate a **cheap-head `soft_emb` two-pass refinement** if a longer training run clears **+0.25 acc/cyc** offline over the 0-loop control without regressing `p4..p6`.
