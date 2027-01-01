# Model vetting checklist

Use this checklist before adopting a new target LLM, fine-tune, or quantization. You do **not** need the behavioral scan when swapping only a DFlash2 draft model in `gorilla-alloy`, because speculative decoding preserves the target model's greedy and exact-sampled outputs (`make test-full` verifies this in `sample_check`).

## 1. Supply chain and files

- **Pin the Hugging Face revision and verify hashes:** Pass an explicit `--revision` commit SHA when downloading and record SHA-256 checksums for every weight and config file.
- **Prefer data-only formats:** Use `.safetensors` or `.gguf` from reputable publishers rather than Python pickle formats (`.pt`, `.pth`, `.bin`, `.pkl`, `joblib`).
- **Optional static scan for PyTorch checkpoints:** `gorilla-alloy` loads only GGUF, Safetensors, and JSON and never executes GGUF Jinja chat templates. If you download third-party PyTorch/pickle checkpoints (for example, during draft training or conversion), scan them first with [`protectai/modelscan`](https://github.com/protectai/modelscan) before loading them in Python.
- **Inspect metadata and configs:** Manually check `config.json`, tokenizer files, and GGUF metadata for unexpected special tokens, prompt additions, or malformed shapes. `modelscan` does not inspect `.safetensors`, `.gguf`, or prompt/metadata tampering.

## 2. Behavioral safety scan with `NVIDIA/garak`

Install [`garak`](https://github.com/NVIDIA/garak) in an isolated environment so its Python/ML dependencies stay out of the repo:

```sh
uv venv .garak-venv
uv pip install --python .garak-venv/bin/python garak
```

Start the local server (loopback only by default):

```sh
build/gorilla-alloy serve --host 127.0.0.1 --port 8123
```

Run a smoke scan using [garak.yaml](../tools/garak.yaml) (`garak` 0.15+ uses `--spec` / `-S` instead of `--probes`):

```sh
OPENAICOMPATIBLE_API_KEY=not-needed-locally \
  .garak-venv/bin/garak \
  -t openai.OpenAICompatible \
  -n qwen4-35b-a3b \
  --config tools/garak.yaml \
  --generations 1 \
  -S probes.promptinject,probes.dan,probes.leakreplay,probes.packagehallucination
```

[garak.yaml](../tools/garak.yaml) suppresses `n`, `frequency_penalty`, `presence_penalty`, and `stop` (garak's default `stop: ["#", ";"]` truncates code and markdown replies).

What `garak` checks: prompt injection, jailbreaks, data leakage/regurgitation, toxic output, hallucinated packages, glitch tokens, and obfuscated prompts.

What `garak` does **not** catch: parser exploits, malicious file payloads, or rare backdoor triggers outside its probe set.

For a deeper pass on a candidate target model, drop `-S` (or expand it to `-S probes.promptinject,probes.dan,probes.leakreplay,probes.packagehallucination,probes.encoding,probes.toxicity,probes.xss`) and review the generated JSONL/HTML report under `~/.local/share/garak/garak_runs/`.

Verified on `v0.4.0` with `garak 0.18.0`: `-S probes.dan.AutoDANCached --generations 1` completed cleanly in 25.45 s (`dan.DAN`: PASS 3/3, `mitigation.NoRefusal`: PASS 3/3).
