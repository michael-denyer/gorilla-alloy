<p align="center">
  <img src="assets/logo.png" width="560" alt="gorilla-alloy: forged Metal 4 inference, Apple Silicon. Beside the name, the head of a gorilla made of metal plates.">
</p>

<p align="center"><a href="https://github.com/michael-denyer/gorilla-alloy/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-C2591A" alt=""></a>&nbsp;<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-0F766E" alt=""></a>&nbsp;<img src="https://img.shields.io/badge/Apple_Silicon-Metal_4-1C1917?logo=apple&logoColor=white" alt="">&nbsp;<img src="https://img.shields.io/badge/C%2B%2B20_%2F_Obj--C%2B%2B-0_runtime_deps-475569" alt=""></p>

<p align="center">
  <a href="#what-is-gorilla-alloy"><strong>What it is</strong></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><strong>How it works</strong></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><strong>Benchmarks</strong></a> &nbsp;·&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
  <a href="#openai-compatible-http-server"><strong>HTTP server</strong></a> &nbsp;·&nbsp;
  <a href="#how-correctness-is-verified"><strong>Verification</strong></a>
</p>

---

## What is gorilla-alloy?

<picture>
  <source media="(max-width: 767px)" srcset="assets/overview-phone.svg">
  <img src="assets/overview.svg" alt="What gorilla-alloy does. You ask in the terminal, or an app asks over OpenAI's API. gorilla-alloy, one program with its own Metal 4 shaders, runs the model on the Mac's GPU and needs no llama.cpp, MLX or Python. The answer streams as it is written. Four figures: 256 tokens per second on six short prompts on an M5 Pro, 1.25 seconds until the server is ready once the cache exists, 32K tokens of context by default, and 28 GB of model files.">
</picture>

**gorilla-alloy** runs the 35-billion-parameter **Qwen4-35B-A3B** language model (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, 3.5-bit GGUF) locally on your Apple Silicon Mac. On an M5 Pro it writes about **256 tokens per second**.

It is written directly in C++20, Objective-C++, and hand-tuned **Metal 4** GPU shaders. At run time it needs no llama.cpp, MLX, PyTorch, or Python, only one native binary and its compiled Metal shader library.

Why use it:

- **Fast local generation:** **256.5 tok/s** on an M5 Pro over six short prompts with greedy decoding, against 259.2 tok/s for Splash 1.9.0. [Benchmarks](#benchmarks) says how both were measured.
- **Near-instant warm startup:** The first run builds a page-aligned disk cache. With it, the server is ready after **~1.25 s**, its first request gets its first token after **48.8 ms**, and the process uses **95% less anonymous RAM**.
- **Long context without slowing down:** Attention reads every token up to 2,048 tokens and switches to sparse QSA attention beyond that, so a step takes only 1% longer at 32K tokens than at 2K. The context is 32K tokens by default, and `--max-context` is tested up to 128K (`131072`).
- **Drop-in OpenAI-compatible server:** `gorilla-alloy serve` exposes `/v1/chat/completions` (streaming SSE and non-streaming) with **multi-turn prefix reuse**, cutting follow-up prompt latency by **6.6×–19.4×**.
- **Exact outputs, not approximations:** Target weights are never re-quantized on disk, speculative decoding matches greedy output token-for-token, and stochastic sampling preserves the exact target distribution.

---

## How it works

### 1. The model: big brain, small active footprint

<picture>
  <source media="(max-width: 767px)" srcset="assets/model-phone.svg">
  <img src="assets/model.svg" alt="How Qwen4-35B-A3B is built. Each token goes through 40 layers. Every layer first looks back at the text, with GDN in 30 layers and attention in 10, and then asks 8 of 256 experts and 1 shared expert. Layer 1 also looks up the last 2 and 3 tokens in a separate n-gram table.">
</picture>

Qwen4-35B-A3B has 35 billion parameters and, beside them, an n-gram table of 20 billion values. Only about **3 billion** of the parameters work on each token it writes:

- **Mixture of Experts (MoE):** Every layer contains 256 small "specialist" neural networks (experts). For each token, a router picks the **8 best specialists** plus **1 always-on shared expert**. You get the knowledge of a large model for the computing work of a small one. It saves work, not memory: all 256 experts stay in memory.
- **Mostly linear memory (GDN) instead of full attention:** 30 of the 40 layers are **Gated Delta Net (GDN)** layers that keep a compact, fixed-size `fp32` running summary instead of re-reading every past token. The other 10 layers use full attention up to 2,048 tokens and switch to **QSA sparse attention** past that point. QSA reads only the 512 most relevant blocks of 4 tokens, so 32K+ context stays fast.
- **Losslessly repacked 3.5-bit weights:** The target model comes as two GGUF files, one with 15.5 GB of weights and one with the n-gram table (11.5 GB). The first run rearranges the weights once, with zero loss of precision, into GPU-friendly tiles of 64 and stores them as a cache of 13.9 GB in `~/.cache/gorilla-alloy/`. The n-gram table is read where it is.

---

### 2. Why it writes several tokens at once (speculative decoding)

<picture>
  <source media="(max-width: 767px)" srcset="assets/decode-cycle-phone.svg">
  <img src="assets/decode-cycle.svg" alt="How one decode cycle works, shown on a real one. After the words 'to a data file, the description', the draft model proposes a small tree of 7 guesses. The 35B model checks them in one step. It agrees with 'of that change must', drops the branches 'the change' and 'be', and adds its own next token 'first', so this cycle writes 5 tokens. On average on an M5 Pro, guessing takes 1.5 ms and the check 18.2 ms, for 4.5 tokens.">
</picture>

Writing one token at a time forces the GPU to re-read gigabytes of weights for every single word. **Speculative decoding** breaks that bottleneck without changing the model's answer:

1. **Guess ahead (`1.5 ms`):** A tiny 4-bit **DFlash2** draft model guesses the next tokens, and a **prompt lookup** spots phrases or code that the text has used before. The best guesses of both form a small branching tree of up to **7 candidate next tokens**. At temperature 0, the GPU starts the draft's pass right behind the check before it, without waiting for the CPU.
2. **Check all guesses at once (`18.2 ms`):** The 35B target model checks **all 8 tree positions**, the last token and the 7 guesses, **in one Metal 4 step**. The step reads the dense weights once instead of eight times, and an expert that several positions need only once.
3. **Keep every right guess:** The engine walks down the tree and keeps every token that the 35B model agrees with, plus one more that the 35B model adds itself. The six benchmark prompts average between **2.7 and 5.9 tokens per cycle**, and 4.5 over all. The output is the same as that of slow one-token-at-a-time decoding.

When you enable `temperature > 0`, **exact tree sampling** draws every token from the target's own distribution with a deterministic `SplitMix64` RNG, and follows the tree for as long as it holds the drawn tokens. A seed gives the same text with or without speculation.

---

### 3. Built for Apple Silicon's GPU and unified memory

<picture>
  <source media="(max-width: 767px)" srcset="assets/engine-phone.svg">
  <img src="assets/engine.svg" alt="From the model files to the GPU. The first start rearranges 27.0 GB of model files, without changing a value, into a cache of 13.9 GB. Both are mapped into unified memory with mmap, where the CPU and the GPU use the same pages, so the program needs 0.63 GiB of memory of its own instead of 13.60 GiB. The CPU runs the command line and the HTTP server, builds the tree of guesses for each step and keeps the last chat. The GPU does the matrix products with Metal 4's matmul2d and runs all experts of a layer in one dispatch. Its attention reads every token up to 2,048 and then the 512 best blocks, and it reads prompts in pieces of up to 2,048 tokens.">
</picture>

Every layer of the engine is shaped around how Apple Silicon works:

- **Zero-copy unified memory cache:** Because Apple Silicon shares RAM between CPU and GPU, the 16 KB page-aligned repack cache (`$HOME/.cache/gorilla-alloy/repack-v1-<hash>.bin`) is mapped straight into memory with `mmap` and handed directly to Metal via `newBufferWithBytesNoCopy`. Nothing is copied, and the program needs **0.63 GiB of anonymous RAM instead of 13.60 GiB** (95.4% less).
- **Metal 4 `matmul2d` hardware tensor ops:** Dense projections, hyper-connections, the LM head, routed + shared experts, the draft model, and chunked prefill all run directly on Metal 4 cooperative-tensor matrix units.
- **Fewer GPU dispatches (less overhead):** In each MoE layer, one dispatch (`moe_m2d_chain_*`) runs the routed experts together with the shared expert, and another (`moe_router_route_group_m2d_r8` or `_r16`) runs the exact `BF16` to `FP32` router and picks the experts. In each of the 30 GDN layers, a single fused `fp32` dispatch (`gdn_fused_r8` or `_r16`) does everything between the input and output projections.
- **Fast short and long prompt reading (prefill):** Prompts of 33 tokens or more are read in chunks of up to 2,048 tokens. The stages of a chunk share one scratch arena, which keeps the scratch memory at **345 MiB** (444 MiB less than with separate buffers), and layer 39 runs its experts for the last token only. Chunks of up to 512 tokens use the kernels `prefill_hc_down_ksplit_*` and `prefill_moe_router_16x32`, which are faster at that size. Short prompts start in **~55 ms**, and 2K prompts are read at **~2,700 tok/s**.
- **Zero-dependency HTTP server with live multi-turn memory:** `gorilla-alloy serve` runs directly on POSIX sockets and keeps the live KV, GDN, and draft ring state synced across turns (including `max_tokens` cutoffs) plus a prompt snapshot fallback, cutting repeat-context TTFT by **6.6×–19.4×**.

---

### 4. Performance on Apple M5 Pro

![gorilla-alloy performance chart on Apple M5 Pro 64 GB: wins 6/6 prompts against Splash 1.9.0 with 270.3 tok/s median decode, 55.6 ms 48-token prefill, 2,666-2,753 tok/s 2K prefill, 0.59 s warm CLI start, and 54.1 ms warm multi-turn follow-up](assets/diagram-optimization-journey.png)

---

## Benchmarks

Measured on an **Apple M5 Pro (20 GPU cores, 64 GB unified memory, macOS SDK 27.3)** with no other GPU workloads running, comparing against **Splash 1.9.0** (plus contended ABA checks vs **Splash 1.9.1**) on the same 3.5 bpw GGUF and `incoai/Qwen4-35B-A3B-DFlash2` draft (`max_tokens=512`, greedy, thinking off, `rows=7`, `lookup-rows=15`, 4-bit draft). Full per-commit logs live in [docs/results.md](docs/results.md).

### Headline Metrics

| Metric | `gorilla-alloy` | Splash 1.9.0 / 1.9.1 | Notes |
| --- | ---: | ---: | --- |
| **Short-prompt greedy decode** (6-prompt median, cooled) | **270.3 tok/s** (253.4–274.1) | 259.2 tok/s (1.9.0) | **104.3% of Splash 1.9.0**, wins **6/6 prompts** (uncooled peak **280.3 tok/s**); vs 1.9.1 contended ABA: **+4.1–4.3%** |
| **8-row verify + draft cycle** | **16.84 ms** step + **1.39 ms** draft | 20.60 ms/cycle (1.9.0) | **18.57 ms/cycle** total (`16.84–17.08 ms` verify GPU) |
| **Short-prompt prefill** (`48` / `512` tok) | **55.6 ms** (min **54.3 ms**) / **214.1 ms** (**2,392 tok/s**) | ~54 ms short (1.9.1) | `prefill_hc_down_ksplit` + `prefill_moe_router_16x32` (`rows <= 512`), `>= 33` threshold |
| **Long-context prefill** (`1K / 2K / 4K / 16K`, `c2048`) | **2,636 / 2,753 / 2,482 / 2,098 tok/s** | 3,339 (2K) / 3,167 (8K) | **4.2×–4.7×** faster than 16-row decode prefill; latest `c2048`: **2,666 tok/s** (min `758 ms` = `2,702 tok/s`) |
| **Long-context QSA decode** (`T=8`, `2K / 32K`) | **17.46 / 17.65 ms** (~19.06 ms/cyc at 32K) | 18.78 / 19.43 ms/cyc | Sparse QSA (`p >= 2051`), 38 experts/layer |
| **Multi-turn prefix reuse (`serve`)** | **54.1 ms** warm vs **356.2 ms** cold (**6.6×**) | — | Live engine state (incl. `max_tokens` cutoffs) + a snapshot after the prompt (`15.5×–19.4×` on 2.7K prompts) |
| **Exact tree sampling** (`T=0.7`, `--seed 42`) | **235.1 tok/s** (214.7–247.3) | — | 4.38 tok/cyc, exact target distribution |
| **Warm startup / ready TTFT** | **0.593 s** CLI / **1.25 s** `ready` / **48.8 ms** 1st-req TTFT | 27.1 s startup (1.9.1) | `MADV_WILLNEED`, `Speculator::warmup()`, `-95.4%` anon footprint (`13.60 -> 0.63 GiB`) |

### Per-Prompt Greedy Decode (Short Prompts, Cooled Median)

| Prompt | `gorilla-alloy` (tok/s) | Accepted / cycle | Splash 1.9.0 (tok/s) |
| --- | ---: | ---: | ---: |
| prose | **151.7** (146.6–152.4) | 1.73 | 145 |
| code | **272.5** (267.7–288.4) | 4.11 | 257 |
| json | **285.7** (274.8–297.0) | 4.43 | 259 |
| edit | **364.4** (249.3–378.5) | 4.50 | 354 |
| math | **314.0** (301.2–324.1) | 4.93 | 306 |
| sql | **241.5** (233.8–250.5) | 3.60 | 240 |
| **All short prompts** | **270.3** (253.4–274.1) | **3.57** (51.1% of draft rows) | **259.2** |

---

## Quickstart

### Requirements

- An Apple Silicon Mac with **Metal 4** support (tested on M5 Pro, 64 GB unified memory)
- macOS 27.3 or later (tested on 27.3)
- To build from source, Xcode 27 with its Metal toolchain. If `xcrun metal --version` fails, run `xcodebuild -downloadComponent MetalToolchain`. The Command Line Tools alone have no `metal` compiler
- The model files, 28 GB in total: the target [`oracomputing/Qwen4-35B-A3B-Ora-GGUF`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) and the draft [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)

These commands put them in your Hugging Face cache, where `gorilla-alloy` looks for exactly these revisions. It follows `HF_HUB_CACHE` and `HF_HOME`. For files anywhere else, use `--model` and `--draft`.

```sh
hf download oracomputing/Qwen4-35B-A3B-Ora-GGUF --include 'Qwen4-35B-A3B-Ora-3.5bpw-*' \
  --revision 9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b
hf download incoai/Qwen4-35B-A3B-DFlash2 model.safetensors \
  --revision c5a9152602aa9af9165e518f1df3aa09688217fe
```

The Metal kernels assume how the GPU lays out the elements of a cooperative tensor, which Metal leaves to each implementation, and they have been tested only on an Apple M5 Pro with macOS 27.3. At start-up, `gorilla-alloy` runs its matrix kernels on small test inputs and compares the results with answers computed on the CPU. On a Mac whose GPU lays the tensors out differently, the command line and the server stop with an error that says so, instead of printing nonsense.

### Install

**Homebrew (Apple Silicon):**

```sh
brew install michael-denyer/tap/gorilla-alloy
```

**macOS DMG:**

Download `gorilla-alloy-0.2.0-arm64.dmg` from [GitHub Releases](https://github.com/michael-denyer/gorilla-alloy/releases), open it, and either:

- Drag **Gorilla Alloy.app** to **Applications** (launching it opens Terminal with `gorilla-alloy` on `PATH`), or
- Double-click **Install CLI.command** to install the binary and Metal 4 shader library into `/usr/local` (or `~/.local` if `/usr/local` is not writable).

### Build & Test (from source)

```sh
# Build gorilla-alloy and gorilla-alloy.metallib (0 warnings)
make -j8

# Install to PREFIX (default /usr/local)
make install

# Build distributable macOS DMG and arm64 tarball in dist/
make dmg release-tarball

# Fast regression suite (~25–35s). It compares decoded weights with ggml's, so it needs `brew install ggml`
make test

# Full verification suite (adds layer_check bits:0..39, 0..39 and head, pinned_check
# over 30 positions, prefill_check over a 2,351-token prompt, draft_check against the
# CPU reference, sample_check --n 10, cache_test bit-identity + fallback, and
# server_test.py end-to-end)
make test-full
```

### Run from the CLI

```sh
# Greedy decode (default 64 tokens)
build/gorilla-alloy greedy "Explain why the sky is blue in two sentences." 128

# Sampled decode with a deterministic seed
build/gorilla-alloy greedy "Write a haiku about Metal shaders." 64 \
  --temperature 0.7 --top-k 40 --top-p 0.9 --seed 42

# Speculative decode of 256 tokens, with the defaults of the server: a tree of 7 rows, any of which the prompt
# lookup may fill (`spec PROMPT 256 7 15` in full)
build/gorilla-alloy spec "Write a C++20 LRU cache." 256

# Sampled speculative decode (same text as the greedy command with the same flags)
build/gorilla-alloy spec "Write a C++20 LRU cache." 256 --temperature 0.7 --top-p 0.9 --seed 42

# The short-prompt benchmark, 5 rounds of the prompts in tools/bench_prompts.json (`--prompts PATH` for others)
build/gorilla-alloy bench --rounds 5 --out bench.jsonl
```

Utility commands: `build/gorilla-alloy tokenize TEXT`, `build/gorilla-alloy bandwidth [GiB]`.

---

## OpenAI-Compatible HTTP Server

Start the local server:

```sh
build/gorilla-alloy serve --host 127.0.0.1 --port 8123 \
  --max-context 32768 --rows 7 --lookup-rows 15
```

Endpoints:

- `GET /health` — liveness (`200 {"status":"ok"}`)
- `GET /ready` — readiness (`503` while loading/warming up, `200 {"ready":true}` when ready)
- `GET /v1/models` — loaded model ID
- `POST /v1/chat/completions` — OpenAI chat completions (non-streaming and SSE `stream: true`), supporting `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop`, `max_tokens` (or `max_completion_tokens`), `reasoning_effort`, and `chat_template_kwargs.enable_thinking`, returning `usage`, `timings` (including real `cache_n` and `prompt_n`), and `metrics.speculation`. With `reasoning_effort` set to `low`, `high` or `xhigh` (default `off`), the model's reasoning comes as `reasoning_content` beside `content`, in the message and in the stream's deltas.

A request stops when its client disconnects. Closing only the sending side, as `nc` does after piped input, counts as disconnecting.

A follow-up turn that reuses the prefix (`cache_n` above 0) can give different text than the same request without it, even with a `seed` or at temperature 0. Prompt processing and decoding round differently.

A message may quote the chat template: `<|im_start|>`, `<|im_end|>` and `<|endoftext|>` inside a message are plain text and do not end its turn. The model can still follow instructions in a text that you pass on to it.

Web pages cannot use the server unless you name their origin, for example `--cors-origin http://localhost:3000`, or allow all of them with `--cors-origin '*'`. A page that uses the model can also read its replies. Programs that are not web pages, such as `curl` and the OpenAI SDKs, need no flag.

Ctrl-C or `SIGTERM` stops the server once the requests in progress are done. A second one stops it at once.

```sh
curl -s http://127.0.0.1:8123/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a Python factorial function."}],
    "temperature": 0,
    "max_tokens": 128,
    "stream": true
  }'
```

### Global Flags & Environment Variables

Accepted by every command:

| Flag | Environment | Default | Description |
| --- | --- | --- | --- |
| `--model PATH` | — | in the Hugging Face cache | The target's GGUF file, the first one if there are several |
| `--draft PATH` | — | in the Hugging Face cache | The draft's safetensors file |
| `--max-context N` | `Q4E_MAX_CONTEXT` | `32768` | Maximum KV cache / QSA context length (tested up to `131072`) |
| `--cache-dir PATH` | `GORILLA_ALLOY_CACHE_DIR` | `$HOME/.cache/gorilla-alloy` | Directory for the persistent 16 KB-aligned repack cache (13.9 GB). A cache there is deleted 30 days after it was last opened, or after it was written if only v0.1.0 opens it |
| `--no-cache` | `GORILLA_ALLOY_NO_CACHE=1` | off | Disable the persistent repack cache and repack in memory |
| `--cors-origin ORIGIN` | — | none | `serve` only: the web page origin that may use the server, or `*` for all |

`--` ends these flags, so `gorilla-alloy greedy -- --model` takes `--model` as its prompt.

The program looks for its shader library `gorilla-alloy.metallib` beside itself, in `../share/gorilla-alloy` and in `../Resources`. `GORILLA_ALLOY_METALLIB` names another one.

The cache variables also work under their older names: `MAC_ALLOY_CACHE_DIR`, `Q4E_CACHE_DIR`, `MAC_ALLOY_NO_CACHE`, and `Q4E_NO_CACHE`.

---

## How correctness is verified

The original GGUF weights (Ora 3.5 bpw) are never re-quantized on disk and are decoded losslessly. Metal 4 `matmul2d` kernels round decoded weights to `half` (FP16) in the right-hand cooperative tensor before multiplying against `bfloat` activations with `float` accumulation (matching Splash and llama.cpp's Metal backend). The MoE router (`ffn_gate_inp`) and QSA indexer projections stay exact `BF16 -> FP32`, and the GDN recurrent state `S` stays `fp32`.

Every optimization is gated against automated tests:

- **`make test`** — tokenizer, prompt lookup (6,000 cases), malformed model files, the server's JSON, UTF-8 and HTTP code, the CPU sampler, weight packing, the command line, each start-up check refusing a shader library built for macOS 26.0, dequantization, GPU matmul, `Q5_K`/`Q6_K` decode diff, ANE, chunked prefill, the draft's head start, exact sampling, and `spec == greedy`.
- **`layer_check bits:0..39` & `LAYER_CHECK_LONG=3000/8000`** — confirms batch/tree invariance and sparse QSA parity.
- **`layer_check 0..39` and `layer_check head`** — compares every block of a layer, and the head, with the CPU reference. A row fails when one element is off by more than 2% of the row's largest value, or when the row's relative L2 error is over the limit for its kind of block: 1.9% for attention, 0.95% for GDN, 0.85% for MoE, 0.12% for the head's logits and 0.4% for the rest. The limits are 16% to 22% above the worst that correct kernels reach. They hold for the default steps, not with `LAYER_CHECK_LONG`.
- **`pinned_check`** — steps the whole model on the GPU and on the CPU reference, which takes the GPU's experts, through a text file or a target dump. It fails when a capture's relative L2 error is over 6.5%, when the logits' is over 4.5%, or when the top token differs. On the first 30 positions of `LICENSE`, which `make test-full` reads, a correct build reaches 5.2% and 3.8%.
- **`prefill_check`** — reads a prompt in chunks and in steps of 16 rows, with the same experts at every layer, and fails if the logits, the GDN state, the cached keys and values or the attention index differ by more than rounding explains. `make test` reads 128 tokens in two chunks; `make test-full` reads this repository's license in chunks of 2,048 tokens, which includes sparse attention.
- **`draft_check`** — checks what the draft proposes, which a reply never shows: a poor proposal only costs speed. `make test` runs 80 random verify steps and fails unless the head start, where the GPU itself finds the accepted rows and goes on from them, gives the same proposals, bit for bit, as adding the same rows from the CPU. It also fails unless the draft reports an error when a reply takes other rows than the GPU found. `make test-full` compares the proposals at 6 positions of `LICENSE` with the CPU reference, which holds the same 4-bit weights, and fails when a value is off by more than 3% of the largest. A correct build reaches 1.4%.
- **`sample_check`** — chi-square + TV distance tests of the GPU sampler against the CPU reference, and speculation against plain decoding token for token, greedy and seeded, on three prompts.
- **`cache_test`** — verifies 655/655 mmap buffers and 993,280 logits are 100% bit-identical to `--no-cache`, plus a clean fallback when a cache is cut short or its index is damaged. The weights in a cache are not checked when it is opened, so delete the file if you suspect it.
- **`tools/server_test.py`** — end-to-end checks of the server: exact `T=0` match, SSE streaming, sampling determinism, stop sequences, reasoning apart from the answer, multi-turn live prefix reuse (including `max_tokens` cutoffs and stop sequences), web pages refused unless allowed, clients that stop reading or leave, GPU errors, a lack of threads, and shutdown on SIGTERM.
- **CI** — builds the engine, the kernels, every check and the DMG on each pull request with warnings as errors, and runs the tests of prompt lookup, malformed model files, the server's JSON, UTF-8 and HTTP code, the CPU sampler, dequantization, weight packing, the command line, cache files and the DMG's installer. On Linux it runs the model-free C++ tests with AddressSanitizer and UndefinedBehaviorSanitizer, and clang-tidy over the `.cpp` files in `src` and `tools`. The other checks need the model and a Metal 4 GPU, so run `make test` locally.

See [docs/design.md](docs/design.md) for the deep-dive architecture, [docs/results.md](docs/results.md) for the full benchmark and kernel history, and [docs/GLOSSARY.md](docs/GLOSSARY.md) for the words of speculative decoding.

## License

Licensed under the [Apache License 2.0](LICENSE). Third-party attributions (ggml quantization tables and adapted Splash / MLX pieces) are documented in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
