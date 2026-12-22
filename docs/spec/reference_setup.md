# Reproducible greedy reference from splash (for token-identity tests)

Source: splash at `~/src/splash-pr`, commit `5ec5eb71`. Paths are
relative to that root unless absolute. Everything here was read only. Nothing
was run on the GPU and port 8123 was not contacted. Commands below are for
later, when the GPU is free.

## 1. Short answers

| Question | Answer |
|---|---|
| Is there a flag to turn the draft off? | **No.** Every model decodes with a DFlash2 draft. There is no serve or CLI switch. |
| Does greedy with the draft equal greedy without it? | **In exact arithmetic, yes**: the emitted tokens are the target's argmax selections along the accepted path (quant_draft_verify.md section 3.2; `docs/models.md:1489-1491`). **Bitwise, no guarantee.** The verified rows change the step's batch, which changes MoE tile choice and attention split sums, so near-ties can flip (section 3). |
| Can the CLI print token ids or logits without HTTP? | Not `splash` itself (`runtime/main.mm:149-171`, `:589-611`: device-check, model-check, vision-check, families, serve-native, video-frames). The dev tool **`teacher-logits`** (`dev/benchmarks/teacher_logits.mm`) writes teacher-forced fp32 logits for a raw token-id file without HTTP. It is not built in this checkout: `build/engine-tests/` does not exist. |
| Does any HTTP endpoint return output token ids or logprobs? | **No.** `logprobs`/`top_logprobs` return 400 (`docs/api.md:146`, `:161`). `/tokenize` and `/apply-template` exist (`docs/api.md:224-237`). Output token ids must be re-derived by tokenizing the text, which is lossy. A grep of `server/*.py` for `output_token_ids`, `token_ids` and `completion_token_ids` found nothing. |
| Tokenizer? | HF `tokenizers` BPE (byte-level, Qwen pre-tokenizer regex). Loaded through `transformers.AutoTokenizer` and encoded with `add_special_tokens=False`. No BOS. |

## 2. Recommended reference recipe

### 2.1 Primary: teacher-forced logits (offline, no HTTP)

This is the most robust token-identity test. It compares per-position argmax
and logits on a fixed token sequence, so a single near-tie flip cannot make the
rest of a sequence diverge.

The tool (`dev/benchmarks/teacher_logits.mm:1-46`):

- **Input.** `TOKENS` is a raw little-endian `uint32` id file, read as is,
  with no BOS and no template.
- **Windows.** For each `--window END:ROWS`, a cold request prefills ids
  `[0, END-ROWS)`. It then decodes `ROWS` positions teacher-forced **through
  the production verify path**. A zero-token thinking budget whose "end" is
  the true continuation makes every verify row select the next true id
  (`:194-206`).
- **Output.** `OUTPUT-END.f32` holds `ROWS + 1` rows × 248320 fp32 logits for
  positions `END-ROWS-1 .. END-1`. The row for position `p` predicts id `p+1`.
  The tool also prints `nll` and `top1_true` per window (`:265`). `top1_true`
  is the share of rows whose splash argmax equals the next id in TOKENS, which
  is a direct identity metric.
- **Rules.** `ROWS` must be a positive multiple of 8 and less than `END`
  (`:102-113`). TOKENS must hold **at least END + 1 ids**: "the last window's
  last row predicts id END" (`:336-338`). The tool forces `verifyRows = All`
  (`:376`). Defaults are `--kv-format int8` (`:289`) and `--state-format fp32`.
- **TOKENS need not come from splash.**
  - The prompt ids can come from the HF tokenizer offline (2.3 and 2.4).
  - The continuation can be the **new engine's own greedy ids**. Each
    teacher-forced row's splash argmax is then checked against the next id.
  - This avoids splash's output ids, which no endpoint returns (2.2).
- **Optional outputs.** `--captures yes` dumps the five draft capture rows per
  prompt position (fp32), the target layer-mix rows of quant_draft_verify.md
  section 2.2. `--draft yes` dumps the first cycle's draft lattice. Use both
  for checking a reimplemented draft.
- **Comparison.** `dev/benchmarks/logit_compare.py` (155 lines) compares two
  logits dumps (KL, top-1 agreement).

Build and run it later, with the GPU free. The make target is at
`dev/native.mk:1030-1035`, the build rule at `:649`, and `MODEL_ROOT` at
`Makefile:36`.

**Caveat: the make writes under the checkout.** It creates
`build/engine-tests/`, and its `$(TARGET)` and `$(LIB)` prerequisites may
relink `build/splash` and `build/splash.metallib`. The benchmark server runs
from that same checkout. Run it after the benchmark finishes, or from a
separate clone at `5ec5eb71`.

**KV format.** Use `bf16`. Splash's int8 KV quantiser (the serving default) is
not specified in these files, so a from-scratch engine cannot match it.
Whether bf16 KV is accepted for this model is unconfirmed until the first run;
`--kv-format` lists int8|bf16|nvfp4.

```sh
# Prereq: /tmp/q4e-ref/seq.u32 = prompt ids + continuation ids, uint32 LE, >= END+1 ids (here >= 1065).
mkdir -p /tmp/q4e-ref
make -C ~/src/splash-pr teacher-logits \
  MODEL='oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw' \
  TEACHER_LOGITS_ARGS='/tmp/q4e-ref/seq.u32 /tmp/q4e-ref/splash --window 1064:1024 --kv-format bf16 --state-format fp32 --activations bf16 --weights original --ple-memory off'
# -> /tmp/q4e-ref/splash-1064.f32  (1025 rows x 248320 fp32, positions 39..1063)
```

Two variables matter:

- `MODEL_ROOT` resolves through `install/models.py --model ... link`. Its
  resolved installation is
  `install/models/.resolved/9e465ed06c04612001aa031e4bdebbede2c1a645ec1eda3578b0e1c894072b89/`,
  which holds `target/`, `draft/`, `tokenizer/`, `config.json` and
  `model.json`.
- `--ple-memory off` is what the benchmark used for this model (section 4).

**UNKNOWN:** whether `make teacher-logits` builds `build/engine-tests/teacher-logits`
on its own through its prerequisite rule. The rule exists at
`dev/native.mk:649`, but the make was not run.

Use these logits for a token-identity check like this:

1. At each position, compare the new engine's greedy argmax with splash's.
2. Treat positions where splash's top-1/top-2 fp32 margin is tiny (e.g.
   < 1e-2) as near-ties and report them separately. Splash itself is not
   bitwise stable there (section 3).

### 2.2 Secondary: free-running greedy text via the server

Use this when you need an end-to-end greedy continuation, for example to build
the sequence for 2.1.

```sh
~/src/splash-pr/splash serve \
  --model oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw \
  --host 127.0.0.1 --port 8124 --no-webui --offline \
  --verify-rows all \
  --kv-format bf16 --state-format fp32 --cached-states exact \
  --activations bf16 --weights original --ple-memory off
```

Each flag, with its source:

| Flag | Effect | Source |
|---|---|---|
| `--verify-rows all` | Every cycle verifies the full draft block (8 rows a lane). This removes the run-to-run variation from measured costs and learned acceptance. | `server/serve_options.py:1252-1269`; `docs/internals.md:50-68`; `docs/models.md:1322-1327`, `:1436-1440` |
| `--kv-format bf16` | `int8` is the serving default, and its quantiser is unspecified here; `bf16` is the matchable choice (unconfirmed for this model until first run). **Note:** the layout says Qwen4-35B "takes the NVFP4 KV it was trained with" (`runtime/model/Qwen4Exp.hpp:164-166`), yet the CLI default is int8. | `serve_options.py:807-819` |
| `--state-format fp32` | The default; GDN state kept in fp32. | `:820-833` |
| `--cached-states exact` | Cached GDN states are not int8-compressed (the default is `int8`). | `:834-849` |
| `--activations bf16` | Already this model's default. | `serve_options.py:1217-1232`; `docs/api.md:393-394` |
| `--weights original` | The default. BF16 projections are not converted to Q8_0. | `:792-806` |
| `--disable-ane` | Not needed: the ANE split covers dense FFN prefill only, and this is a MoE model. | `:1193-1204` |

Do **not** set `--sampling-default`, `--thinking-token-budget` or
`SPLASH_THINKING_TOKEN_BUDGET` (`serve_options.py:953`, `:999-1009`).
`--strict-thinking` stays off by default.

Per-request rules (`docs/api.md:387-442`; `serve_options.py:1257-1262`):

- Send **one request at a time**, on an otherwise idle server with memory to
  spare.
- Give each request a fresh, unique `cache_salt`, so that no prefix-cache or
  KV-block reuse happens. "A repeat the prefix cache serves can differ, so
  compare cold runs."
- Set `temperature: 0` **explicitly**. Omitted sampling fields default to the
  family's `generation_config` values: 1.0 / top_p 0.95 / top_k 20
  (`docs/api.md:309-316`).
- Leave the penalties at their defaults: `presence_penalty` 0,
  `frequency_penalty` 0, `repetition_penalty` 1. They apply to greedy requests
  too (`docs/api.md:326-331`).
- **Seed** is irrelevant for greedy.
- Greedy ties go to the lowest token id (`sampling.metal:2008-2047`).
- A chat or text request with `n` other than 1, `logprobs`, `echo` or
  `best_of` returns 400.

Use `/v1/completions` with `prompt` given as **an array of token ids**. Then
"token IDs are the prompt as sent", with no template and no BOS insertion
(`docs/api.md:148-161`). The response `text` is decoded **without special
tokens** (`:155`), so a final `<|im_end|>` (248046) is not visible. Read
`finish_reason` instead. `max_tokens` defaults to 16 on this endpoint, so set
it.

**Output ids cannot be recovered exactly from text.** `<think>` (248068) and
`</think>` (248069) are `special: true` in `tokenizer.json`. With
`skip_special_tokens=True`, an offline HF decode of `[248068, x, 248069, x]`
dropped both tags, so a thinking run's `/v1/completions` text loses the
`</think>` boundary. BPE re-tokenisation of text is also not guaranteed to
reproduce the generated ids. Chat responses split reasoning into a separate
field, which does not restore the ids either. For identity tests, prefer
2.1 with the new engine's ids.

### 2.3 Prompt formatting (Chat path), exact strings

Template: `tokenizer.chat_template` in the GGUF (11670 chars), the same file as
`install/models/.metadata/22f6bc4cb2940f3e5fc62e0710a0b96f49204b7189beb97fdffaea0590b287e1/tokenizer/chat_template.jinja`.
The server renders it with HF `apply_chat_template(..., tokenize=False)`
(`server/frontend.py:1009-1026`, `:1050-1129`; `server/chat_templates.py:225-278`)
and then encodes the string (2.4).

Mapping from request effort to template variables (`server/chat_templates.py:153-194`):

- `reasoning_effort: "high"` becomes `{enable_thinking: True, reasoning_effort: "high", add_generation_prompt: True}`.
- `"none"` (or `"off"`, `server/chat_format.py:33`) becomes `enable_thinking: False`,
  which the template renders as effort `off`.
- The template accepts `xhigh|high|low|off` (`chat_template.jinja:98-101`).
- Aliases apply only when the template rejects an effort:
  `medium→high, high→xhigh, max→xhigh, minimal→low`. Qwen4 accepts `high`,
  so it stays `high`.
- The install manifest's default effort is `high`. Efforts offered:
  `low/high/xhigh`. The template default when unset is also `high`
  (`chat_template.jinja:102-108`).

Rendered prompt for a single user message (`chat_template.jinja:120-125`,
`:184-187`, `:221-227`). Content is verbatim (`render_content`, `:15-17`).

I rendered these offline on the CPU with splash's venv
(`.venv/bin/python -I -B`, transformers without torch). I called
`AutoTokenizer.from_pretrained(<metadata>/tokenizer)`, then
`apply_chat_template(chat_template=<that file>, tokenize=False, add_generation_prompt=True, ...)`,
then encoded with `add_special_tokens=False`, for content `"Hello"`. The
server's own `_apply_chat_template` wrapper was not exercised.

```text
effort high (enable_thinking=True, reasoning_effort="high"):
<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>
[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
 248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068]            # 23 ids

effort none/off (enable_thinking=False):
<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>
[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
 248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068, 248069]    # 24 ids
```

Template details:

- The effort system block always comes first.
- A caller's own system or developer message becomes a **second**
  `<|im_start|>system\n...<|im_end|>\n` block (`:185-187`).
- Tools, if any, are appended inside the first system block after `\n\n`
  (`:121-124`).
- In history, an assistant turn renders as
  `<|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n`
  (`:199-214`).

The thinking prefix is that the generation prompt ends with `<think>` (effort
high), so the model's first generated tokens are reasoning. At effort off it
ends `<think></think>` and the model answers directly. The server log for the
benchmark run reports "generation prompt 4-5 tokens".

The easiest exact check is to run `POST /apply-template` (`docs/api.md:227-228`)
and then `POST /tokenize` with `add_special:false` (`:224-226`) on the
reference server. These use the same template and tokenizer as generation.
Caveat: `/tokenize` treats special-token strings quoted inside message text as
special tokens, unlike generation (`:233-235`).

### 2.4 Tokenizer

- **Files.** `tokenizer.json` (10,085,554 bytes) and `tokenizer_config.json`,
  in the metadata dir above.
- **Model.** BPE with a ByteLevel pre-tokenizer after a Qwen-style split
  regex. There is no normalizer.
- **Loading.** `AutoTokenizer.from_pretrained(dir, local_files_only=True, trust_remote_code=False, fix_mistral_regex=False)`
  (`server/tokenization.py:42-49`).
- **Encoding.** `tokenizer(text, add_special_tokens=False)`
  (`server/tokenization.py:298`). Special-token strings in the rendered
  template are recognised as single tokens.
- **GGUF metadata.** `tokenizer.ggml.model` is gpt2, pre `qwen4`,
  `add_bos_token` False, `add_eos_token` False, eos 248046, padding 248044.
- **Key ids** (from `tokenizer.json` `added_tokens`, ids 248044..248076):

  | id | token | role |
  |---|---|---|
  | 248044 | `<\|endoftext\|>` | stop |
  | 248045 | `<\|im_start\|>` | |
  | 248046 | `<\|im_end\|>` | stop |
  | 248068 | `<think>` | |
  | 248069 | `</think>` | |

  Stop tokens are {248044, 248046} (`runtime/model/Qwen4Exp.hpp`, `stopTokens`).
- **Mask token.** The draft's 248077 is a head and embedding row past the
  tokenizer's tokens. No text maps to it.
- **Vocabulary.** The head and table have 248320 rows.

## 3. Why greedy can still differ, and what stays fixed

From `docs/api.md:387-442` and `docs/models.md:1322-1327`, `:1434-1440`:

- **MoE tiles.** On a GGUF MoE target, an expert that a step routes at most
  two rows to runs on the column tile, which sums in a different order than
  the staged matmul. So a row's logits depend on which other rows share the
  step: the draft's verify rows, and other lanes.
- **Attention splits.** Dense attention sums history in splits whose size the
  step sets. The draft block length matters too.
- **Chunking and state capture** change GDN rounding: a block scan restarts at
  each captured state, and prefix-cache hits resume from cached states. The
  draft context also comes back from 4-bit window codes on a cache hit.
- **`--verify-rows auto`** follows measured step costs and learned acceptance,
  so the same greedy request "can give different text from run to run, even
  alone on an idle server".
- **What is promised.** Under `--verify-rows all`, a greedy request **repeats
  its output when it runs alone with the same cached prefixes and memory to
  spare** (`docs/api.md:409-417`; `docs/internals.md:62-68`). That is
  splash-vs-splash repeatability, not draft-vs-no-draft identity.
- **Consequence for a new engine.** Expect exact agreement with splash's
  argmax wherever the margin is not a near-tie. A free-running greedy
  sequence may diverge after the first near-tie, so use 2.1 for identity
  tests.

## 4. What `/tmp/glimmer-bench` holds (read only)

`/tmp/glimmer-bench/bench/` holds `bench.py`, `prompts.json` (6 `short` and 2
`long` prompts) and `models.json`. There are three result directories under
`bench/results/`: `20261220-012419`, `20261220-012612` and
`20261220-recommended`.

- **Per-run files.** `meta.json` holds splash commit `5ec5eb71`, M5 Pro 64 GB,
  3 rounds, `max_tokens` 512 (long: 256). `requests.jsonl` has one row per
  request. `starts.jsonl` holds full `/status` at each start. `*.log` holds
  the server logs, with the exact serve command and the Done lines. `report.md`
  is present only in `012612` and `recommended`.
- **Qwen4 serve command.** Every run used `splash serve --model oracomputing/Qwen4-35B-A3B-Ora-GGUF:3.5bpw --port 8124 --host 127.0.0.1 --no-webui --offline --idle-release 30m --ple-memory off`
  (`012612/qwen4-ora-3.5bpw.log:1`). That is the default `--verify-rows auto`;
  the log line 7 warns that greedy output can differ. No saved run used
  `--verify-rows all`.
- **Request body.** Greedy runs (`012612`, `012419`) sent
  `{"messages":[{"role":"user","content":...}], "temperature":0, "reasoning_effort":"none", "max_tokens":N}`
  through `/v1/chat/completions` (`bench.py:159-168`). There was no
  `cache_salt`, but every row shows `cached_tokens` 0. The "recommended" run
  sends `reasoning_effort` with no sampling fields, so it **is sampled**
  (1.0/0.95/20) and is not a greedy reference.
- **What a row records.** `requests.jsonl` keeps only `content_sha256`
  (first 16 hex), token counts, `cycles`, `draft_n`, `draft_accepted`,
  timings, `finish_reason` and `category`. **No text, no token ids and no
  logits are saved**, so nothing there can serve as a token-level reference.
- **Repeatability evidence.** I recomputed this from
  `20261220-012612/requests.jsonl`, label `qwen4-ora-3.5bpw`, greedy, 3
  rounds. The server log shows a fresh server start per round (lines 7, 95,
  161).
  - **Different content hash in all 3 rounds:** code, json, sql (512 tokens
    each); prose (422/444/398); math (400/437/428); long-9k (235/236/236);
    long-36k (256 each).
  - **edit** matched in rounds 0 and 1 (`47e7d6ee7f63e5d9`, 102 tokens) but
    not round 2 (111 tokens).

  So under `auto`, splash's greedy output is not repeatable across server
  starts. This is consistent with the docs.
- **Run `20261220-012419`.** It holds one Qwen4 round only, then stopped
  while loading the next model (`glimmer-unsloth-q4.log` ends at
  "Stopping"). Its `meta.json` does not record the request mode. If it was
  greedy, it is a fourth round: edit again `47e7d6ee7f63e5d9`, prose 393,
  math 439, long-9k 206 tokens, with all other hashes differing too.

## 5. Open UNKNOWNs (and what was checked)

1. **Whether `make teacher-logits` builds its binary on its own.** Checked the
   `dev/native.mk` rules; did not run make.
2. **Exact rows per lane under `--verify-rows all`.** The docs say a draft's
   block, 8 rows. `runtime/ops/VerifyBudget.cpp` was not read.
3. **No measured evidence that `--verify-rows all` greedy repeats on this
   Mac.** The docs claim it; no saved run used it.
4. **Which KV format is closest to the model's training.** The layout comment
   says NVFP4 (`Qwen4Exp.hpp:164-166`, kvFormats include Nvfp4 at `:223`),
   but the CLI default is int8. Which format the new engine should match is a
   choice; pass the same `--kv-format` to both.
