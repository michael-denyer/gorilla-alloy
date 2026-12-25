# Fine-tuning DFlash2 for `gorilla-alloy`

On `Qwen4-35B-A3B-Ora-3.5bpw`, stock DFlash2 accepts far fewer draft tokens on `prose` than on `code`, `json`, `math`, or `edit` (see `docs/results.md`, e.g. `v0.2.0`: `2.73` tokens/cycle on `prose` vs `4.68–6.06` on the other five prompts). This directory provides a minimal end-to-end MLX fine-tuning pipeline directly against the quantized target's own captures and greedy tokens.

## Files

- `../draft_export.mm`: exports:
  - `target_io.safetensors`: frozen target `embed_tokens` (`BF16 [248320, 2048]`) and `narrow_head` (`BF16 [96064, 2048]`).
  - `*.bin` (`GDEX` v1): real GPU-captured target features (`[L, 10240]` BF16 from mixer-mix inputs of 0-indexed layers `20, 24, 28, 32, 36`, i.e. `target_layer_ids` `19, 23, 27, 31, 35`) paired with target greedy `token_ids`.
- `train_dflash2_mlx.py`: Apple MLX trainer implementing the exact DFlash2 forward pass from `src/draft_ref.cpp` (5 layers, NeoX RoPE `theta=1e7`, dynamic 2-tap group-16 attention/MLP convolutions with residual stage 1, GQA 16Q/2KV, SwiGLU 6144). Streams `GDEX` v1 captures via read-only `np.memmap` and writes a drop-in 81-tensor BF16 `model.safetensors`.
- `starter_prompts.jsonl`: small 24-prompt starter mix (12 prose + 12 code/json/math/sql) for smoke testing.
- `balanced_prompts.jsonl`: 200-prompt balanced mix (100 prose + 100 structured) checked against `tools/bench_prompts.json` for zero duplicates or close matches. For larger runs, expand to ~2,000+ diverse prompts keeping ~50% prose and ~50% structured text so structured acceptance does not regress.
- `test_train_helpers.py`: model-free unit tests covering `GDEX` v1 indexing and `np.memmap` slicing (when `numpy` is installed), sliding-window mask parity with `src/draft_ref.cpp:191`, and duplicate checks for `balanced_prompts.jsonl`.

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
     --data /tmp/dflash_work/starter.bin --verify-only

   uv run tools/draft_train/train_dflash2_mlx.py \
     --draft "$DRAFT" --io /tmp/dflash_work/target_io.safetensors \
     --data /tmp/dflash_work/starter.bin --out /tmp/dflash_work/draft_ft --epochs 2 --lr 2e-5
   ```

4. Benchmark the fine-tuned draft directly in `gorilla-alloy` (it packs to 4-bit automatically):

   ```sh
   build/gorilla-alloy bench --draft /tmp/dflash_work/draft_ft/model.safetensors --rounds 5
   ```

## Notes

- Only tokens in DFlash2's narrow vocabulary (`[0..95743] ∪ [248000..248319]`) contribute to the cross-entropy loss; out-of-range tokens are masked out.
- `candidate_selector.predecessor_codebook`, `candidate_selector.successor_codebook`, and `candidate_selector.hidden_projection.weight` stay frozen and are copied verbatim into the output checkpoint. The trainer includes the frozen edge score term alongside the narrow head logits during both loss computation and reported top-1 accuracy.
- Training loads BF16 weights into float32 master copies (so small AdamW updates are not rounded away) and rounds back to BF16 on export. Because `gorilla-alloy` packs the draft to 4-bit at load time, judge real gains with `bench` rather than trainer loss alone.
- Captures cost `20.5 KB` per token (~12 GB on disk for ~2,000 prompts). `train_dflash2_mlx.py` indexes sequence headers once and reads `GDEX` v1 capture slices lazily through a read-only `np.memmap`, keeping peak RAM proportional to a single sequence rather than the full dataset.
- Run model-free helper tests with `uv run tools/draft_train/test_train_helpers.py` (uses the PEP 723 header to run `numpy` + MLX CPU perturbation checks on Python 3.11+). `python3 tools/draft_train/test_train_helpers.py` also runs the stdlib subset on Python 3.11+.
- A weaker or fine-tuned draft can only change speed (acceptance rate), never greedy or sampled target output.
