# Fine-tuning DFlash2 for `gorilla-alloy`

On `Qwen4-35B-A3B-Ora-3.5bpw`, stock DFlash2 accepts `62–82%` of drafts on `code`, `json`, `math`, and `edit`, but only **`24.9%` on `prose`**. This directory provides a minimal end-to-end MLX fine-tuning pipeline directly against the quantized target's own captures and greedy tokens.

## Files

- `../draft_export.mm`: exports:
  - `target_io.safetensors`: frozen target `embed_tokens` (`BF16 [248320, 2048]`) and `narrow_head` (`BF16 [96064, 2048]`).
  - `*.bin` (`GDEX` v1): real GPU-captured target features (`[L, 10240]` BF16 from layers `[19, 23, 27, 31, 35]`) paired with target greedy `token_ids`.
- `train_dflash2_mlx.py`: Apple MLX trainer implementing the exact DFlash2 forward pass from `src/draft_ref.cpp` (5 layers, NeoX RoPE `theta=1e7`, dynamic 2-tap group-16 attention/MLP convolutions with residual stage 1, GQA 16Q/2KV, SwiGLU 6144). Writes a drop-in 81-tensor BF16 `model.safetensors`.
- `starter_prompts.jsonl`: small 24-prompt starter mix (12 prose + 12 code/json/math/sql) for smoke testing. For real gains, expand to ~2,000+ diverse prompts keeping ~50% prose and ~50% structured text so structured acceptance does not regress.

## Quickstart (Apple Silicon, `uv`)

1. Build `draft_export`:

   ```sh
   make -j"$(sysctl -n hw.ncpu)" WERROR=-Werror build/gorilla-alloy build/gorilla-alloy.metallib build/draft_export
   ```

2. Export target I/O tables once (~1.4 GiB) and capture a dataset:

   ```sh
   GGUF=<path-to-00001-of-00002.gguf>
   DRAFT=<path-to-stock-DFlash2-model.safetensors>

   build/draft_export io "$GGUF" /tmp/dflash_work/target_io.safetensors
   build/draft_export data "$GGUF" build/gorilla-alloy.metallib "$DRAFT" \
     tools/draft_train/starter_prompts.jsonl /tmp/dflash_work/starter.bin --max-tokens 256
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
- `candidate_selector.predecessor_codebook`, `candidate_selector.successor_codebook`, and `candidate_selector.hidden_projection.weight` stay frozen and are copied verbatim into the output checkpoint.
- A weaker or fine-tuned draft can only change speed (acceptance rate), never greedy or sampled target output.
