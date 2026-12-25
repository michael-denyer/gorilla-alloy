# Fine-tuning DFlash2 for `gorilla-alloy`

On `Qwen4-35B-A3B-Ora-3.5bpw`, stock DFlash2 accepts far fewer draft tokens on `prose` than on `code`, `json`, `math`, or `edit` (see `docs/results.md`, e.g. `v0.2.0`: `2.73` tokens/cycle on `prose` vs `4.68–6.06` on the other five prompts). This directory provides a minimal end-to-end MLX fine-tuning pipeline directly against the quantized target's own captures and greedy tokens.

## Files

- `../draft_export.mm`: exports:
  - `target_io.safetensors`: frozen target `embed_tokens` (`BF16 [248320, 2048]`) and `narrow_head` (`BF16 [96064, 2048]`).
  - `*.bin` (`GDEX` v1): real GPU-captured target features (`[L, 10240]` BF16 from mixer-mix inputs of 0-indexed layers `20, 24, 28, 32, 36`, i.e. `target_layer_ids` `19, 23, 27, 31, 35`) paired with target greedy `token_ids`.
- `train_dflash2_mlx.py`: Apple MLX trainer implementing the DFlash2 architecture from `src/draft_ref.cpp` (5 layers, NeoX RoPE `theta=1e7`, dynamic 2-tap group-16 attention/MLP convolutions with residual stage 1, native GQA 16Q/2KV via `mx.fast.scaled_dot_product_attention`, SwiGLU 6144). Supports both `GDEX` v1 (`--data`) and `q4kd-v1` (`--kd-dir`, exported by `tools/extract_kd`) datasets via read-only `np.memmap`, with BF16 compute and FP32 master weights, AF4G32 narrow-head quantization simulation, warmup + cosine LR, cross-prompt gradient accumulation, soft top-K teacher KL distillation (`--kl-mode {joint,base}`, `--kl-weight`, `--ce-weight`, `--sel-weight`, `--kd-temp`, `--exclude-prefix`, `--assistant-only`), position-decayed joint narrow-vocab (`--loss-mode full`) or top-16 (`--loss-mode top16`) selector loss, optional per-prompt logit/edge scale and stock-anchor regularization, and weight-soup interpolation (`--soup-alpha`, evaluated before export), writing a drop-in 81-tensor BF16 `model.safetensors` atomically.
- `starter_prompts.jsonl`: small 24-prompt starter mix (12 prose + 12 code/json/math/sql) for smoke testing.
- `balanced_prompts.jsonl`: 200-prompt balanced mix (100 prose + 100 structured) checked against `tools/bench_prompts.json` for zero duplicates or close matches. For larger runs, expand to ~2,000+ diverse prompts keeping ~50% prose and ~50% structured text so structured acceptance does not regress.
- `test_train_helpers.py`: model-free unit tests covering `GDEX` v1 and `q4kd-v1` indexing, `np.memmap` slicing and document-boundary isolation (when `numpy` is installed), `onpolicy_bench_` / `onpolicy_heldout_` exclusion, Qwen4 assistant-turn boundary detection, soft top-K KL loss (zero KL at match, exact gradients, narrow-vocab masking, CE fallback, all-masked zero-grad, joint `base+edge` KL), sliding-window mask parity with `src/draft_ref.cpp:191`, and duplicate checks for `balanced_prompts.jsonl`.

## Quickstart (Apple Silicon, `uv`)

1. Build `draft_export`:

   ```sh
   make -j"$(sysctl -n hw.ncpu)" WERROR=-Werror build/gorilla-alloy build/gorilla-alloy.metallib build/draft_export
   ```

2. Export target I/O tables once (~1.31 GiB / 1,345 MiB) and capture a dataset:

   ```sh
   mkdir -p /tmp/dflash_work
   GGUF=<path-to-00001-of-00002.gguf>
   DRAFT=<path-to-stock-DFlash2-model.safetensors>

   build/draft_export io "$GGUF" /tmp/dflash_work/target_io.safetensors
   # Use starter_prompts.jsonl for a quick smoke run or balanced_prompts.jsonl (200 prompts) for a balanced run.
   build/draft_export data "$GGUF" build/gorilla-alloy.metallib "$DRAFT" \
     tools/draft_train/balanced_prompts.jsonl /tmp/dflash_work/balanced.bin --max-tokens 256
   ```

3. Verify stock checkpoint alignment (`--verify-only`) and fine-tune:

   ```sh
   uv run tools/draft_train/train_dflash2_mlx.py \
     --draft "$DRAFT" --io /tmp/dflash_work/target_io.safetensors \
     --data /tmp/dflash_work/balanced.bin --verify-only

   uv run tools/draft_train/train_dflash2_mlx.py \
     --draft "$DRAFT" --io /tmp/dflash_work/target_io.safetensors \
     --data /tmp/dflash_work/balanced.bin \
     --out /tmp/dflash_work/draft_ft \
     --epochs 2 --lr 1.5e-5 --grad-accum 4 --anchors-per-seq 24 \
     --freeze-sel-proj --pos-decay 0.65 --soup-alpha 0.5
   ```

   Multiple `GDEX` v1 shards can be passed directly to `--data` (for example, `--data shard1.bin shard2.bin`) without concatenating files on disk.

   For soft top-32 teacher KL distillation from a `q4kd-v1` directory exported by `tools/extract_kd`, pass `--kd-dir` instead of `--data`:

   ```sh
   uv run tools/draft_train/train_dflash2_mlx.py \
     --draft "$DRAFT" --io /tmp/dflash_work/target_io.safetensors \
     --kd-dir /tmp/dflash_work/kd_clean_255k \
     --out /tmp/dflash_work/draft_kd \
     --kl-mode joint --kl-weight 0.5 --ce-weight 0.0 --sel-weight 0.5 \
     --loss-mode full --freeze-sel-proj --pos-decay 0.65 --scale-reg 0.25 \
     --soup-alpha 0.5 --epochs 2 --lr 1e-5 --grad-accum 4 --anchors-per-seq 24
   ```

4. Benchmark the fine-tuned draft directly in `gorilla-alloy` (it packs to 4-bit automatically):

   ```sh
   build/gorilla-alloy bench --draft /tmp/dflash_work/draft_ft/model.safetensors --rounds 5 --no-cache --nonce-seed 42
   ```

## Notes

- Only tokens in DFlash2's narrow vocabulary (`[0..95743] ∪ [248000..248319]`) contribute to the cross-entropy loss; out-of-range tokens are masked out.
- `candidate_selector.predecessor_codebook` and `candidate_selector.successor_codebook` stay frozen and are copied verbatim into the output checkpoint. `candidate_selector.hidden_projection.weight` is trainable by default and can be frozen with `--freeze-sel-proj` (recommended on small-to-medium hard-label datasets to avoid overfitting the frozen codebook geometry).
- Training loads BF16 weights into float32 master copies (so small AdamW updates are not rounded away), computes activations/GEMMs in BF16 by default (`--dtype bf16`; combined with native GQA SDPA, training is ~3.4x faster per epoch than the earlier FP32 non-SDPA trainer, while BF16 alone is ~7% faster than `--dtype f32`), simulates the runtime 4-bit `AF4G32` narrow head (`--af4g32-head`), and rounds back to BF16 atomically on export. Because `gorilla-alloy` also packs the draft body to 4-bit (`AF4G64`) and outputs FP32 logits at load/run time, judge real gains with `bench --nonce-seed 42` rather than trainer loss alone.
- In `--kd-dir` (`q4kd-v1`) mode, `onpolicy_bench_*` and `onpolicy_heldout_*` documents are excluded by default (`--exclude-prefix`), and `--assistant-only` (enabled by default) starts anchor sampling right after Qwen4's `<|im_start|>assistant\n[<think></think>]` header when present so chat rollouts do not spend gradient on high-entropy user-prompt tokens (non-chat documents fall back to `min_ctx=8`). `--kl-mode joint` (default) computes `KL(teacher_top32 || softmax(base + edge_full))` so the student conditions on `prev_id` via the bilinear candidate selector just like the teacher and verify tree; `--kl-mode base` computes KL on unary `base` logits alone (which suffers a ~1.16-nat mismatch on prose and shrinks `l_std`). Out-of-narrow teacher top-K entries are masked and renormalized over surviving narrow entries, falling back to narrow CE when empty.
- Logit and edge scale preservation matters for Splash's fixed `TreePolicy`: hard one-hot cross-entropy shrinks `(l_std, e_std)` if left unchecked. `--pos-decay 0.65` (weighting earlier proposal slots higher to match speculative chain survival) and `--soup-alpha 0.5` (evaluated before export) preserve calibration and prevent regressions across categories; optional `--scale-reg` (per-prompt against stock per-position `(l_std, e_std)`) and `--anchor-reg` are also available.
- Captures cost `20.5 KB` per token (~12 GB on disk for ~2,000 prompts). `train_dflash2_mlx.py` indexes sequence headers once across one or more shards and reads `GDEX` v1 capture slices lazily through read-only `np.memmap`, keeping peak RAM proportional to a single sequence rather than the full dataset.
- Run model-free helper tests with `uv run tools/draft_train/test_train_helpers.py` (uses the PEP 723 header to run `numpy` + MLX CPU perturbation checks on Python 3.11+). `python3 tools/draft_train/test_train_helpers.py` also runs the stdlib subset on Python 3.11+.
- A weaker or fine-tuned draft can only change speed (acceptance rate), never greedy or sampled target output.
