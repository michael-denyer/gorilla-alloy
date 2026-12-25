#!/usr/bin/env python3
"""Harvest resumable on-policy Ora-3.5bpw rollouts for extract_kd.

Starts a single local `gorilla-alloy serve` subprocess on an ephemeral loopback
port (keeping weights resident in RAM across all prompts), calls
`/v1/chat/completions` with `reasoning_effort: "off"`, appends JSONL after every
prompt so runs can resume cleanly, and emits `rollouts.tsv` for `extract_kd --docs`.

Example:
  python3 tools/harvest_rollouts.py \\
    --bin build/gorilla-alloy \\
    --out /path/to/rollouts \\
    --max-tokens-per-prompt 512 \\
    --target-total-tokens 60000
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

# 108 diverse prompts disjoint from tools/bench_prompts.json and the 30 held-out calibration prompts.
# Heavily weighted toward prose (48/108 = 44%) since prose is DFlash2's weakest category (~22-25%).
BUILTIN_PROMPTS: list[tuple[str, str]] = [
    # --- Prose (48 prompts: explanations, essays, guides, trade-offs, narratives) ---
    (
        "prose",
        "Explain in 350 words how garbage collection works using mark-and-sweep versus reference counting, and why cycles break pure reference counting.",
    ),
    (
        "prose",
        "Write a plain-English guide to how DNS resolves a domain name from a cold browser cache down to authoritative nameservers.",
    ),
    (
        "prose",
        "Explain why databases separate buffer pools from the OS page cache, and what double buffering costs under heavy write workloads.",
    ),
    ("prose", "Describe how TLS 1.3 reduces handshake latency compared to TLS 1.2 while improving forward secrecy."),
    (
        "prose",
        "Write an onboarding note for a new backend engineer explaining idempotency keys and why retries need them in payment APIs.",
    ),
    (
        "prose",
        "Explain the difference between optimistic and pessimistic concurrency control using an inventory checkout example.",
    ),
    (
        "prose",
        "Write a 300-word explanation of how branch prediction helps pipelined CPUs and what happens on a misprediction.",
    ),
    (
        "prose",
        "Explain why hash collisions happen, compare chaining against open addressing, and describe how load factor drives resizing.",
    ),
    (
        "prose",
        "Describe the trade-offs between columnar and row-oriented storage for analytics versus transactional workloads.",
    ),
    (
        "prose",
        "Explain in plain language how Raft elects a leader and handles a network partition without accepting conflicting writes.",
    ),
    (
        "prose",
        "Write a clear summary of why SSDs wear out, what write amplification means, and how wear leveling extends drive life.",
    ),
    (
        "prose",
        "Explain how virtual memory isolates processes, what a page fault does, and why TLB misses slow down large working sets.",
    ),
    (
        "prose",
        "Describe the difference between latency-bound and bandwidth-bound workloads on modern GPUs using concrete examples.",
    ),
    (
        "prose",
        "Write a brief design memo explaining when to use a message queue versus synchronous RPC between two microservices.",
    ),
    (
        "prose",
        "Explain how Bloom filters trade a small false-positive rate for dramatic memory savings, and why deletion requires counting filters.",
    ),
    (
        "prose",
        "Describe how a log-structured merge-tree turns random writes into sequential I/O and why compaction causes tail latency spikes.",
    ),
    ("prose", "Explain what false sharing is in multicore programs and how padding or local accumulators fix it."),
    (
        "prose",
        "Write a concise explanation of how public-key signatures verify software downloads without sharing a secret key.",
    ),
    (
        "prose",
        "Explain the intuition behind consistent hashing and why virtual nodes improve load balance when servers join or leave.",
    ),
    (
        "prose",
        "Describe how HTTP/2 multiplexing eliminates head-of-line blocking at the application layer while TCP can still block packets underneath.",
    ),
    (
        "prose",
        "Write a clear guide explaining backpressure in streaming pipelines and three practical strategies when consumers fall behind.",
    ),
    (
        "prose",
        "Explain why B-trees dominate disk indexes while LSM trees often win for write-heavy telemetry ingestion.",
    ),
    (
        "prose",
        "Describe the difference between authentication and authorization, with concrete failure modes when teams confuse them.",
    ),
    (
        "prose",
        "Explain how UTF-8 remains backward compatible with ASCII while encoding arbitrary Unicode code points cleanly.",
    ),
    (
        "prose",
        "Write a short essay on why software estimates drift, focusing on hidden integration work and unknown dependencies.",
    ),
    (
        "prose",
        "Explain how rate limiting with a token bucket differs from a leaky bucket when handling short bursts of user traffic.",
    ),
    (
        "prose",
        "Describe what happens step by step when a Linux container starts using namespaces and cgroups instead of a full VM.",
    ),
    (
        "prose",
        "Explain the difference between eventual consistency and linearizability from a user's perspective in a collaborative editor.",
    ),
    (
        "prose",
        "Write a concise explanation of how speculative decoding keeps output distribution unchanged while speeding up autoregressive generation.",
    ),
    (
        "prose",
        "Explain why KV cache grows linearly with context length in Transformers and how grouped-query attention shrinks its footprint.",
    ),
    (
        "prose",
        "Describe how quantization reduces memory bandwidth pressure during LLM decode and why activation outliers complicate low-bit rounding.",
    ),
    (
        "prose",
        "Explain the intuition behind Rotary Position Embeddings (RoPE) and why relative offsets emerge from inner products.",
    ),
    (
        "prose",
        "Write a practical explanation of canary deployments, automated rollback triggers, and why health checks alone miss subtle regressions.",
    ),
    (
        "prose",
        "Describe how a two-phase commit coordinates distributed transactions and why the coordinator becomes a blocking point on crashes.",
    ),
    ("prose", "Explain what memory-mapped files do under the hood and when explicit read/write calls outperform mmap."),
    (
        "prose",
        "Write a clear overview of how SIMD vectorization speeds up array math and what alignment or branching breaks vector lanes.",
    ),
    (
        "prose",
        "Explain why databases use MVCC to keep readers from blocking writers, and what vacuum or garbage collection must clean up afterward.",
    ),
    ("prose", "Describe how zero-copy networking reduces CPU overhead when serving large static files from disk."),
    (
        "prose",
        "Explain the difference between precision, recall, and F1 score using a spam filter example where class balance is skewed.",
    ),
    (
        "prose",
        "Write a crisp explanation of how floating-point subnormal numbers prevent sudden underflow and why some hardware flushes them to zero.",
    ),
    (
        "prose",
        "Explain how a circuit breaker pattern prevents cascading failures when a downstream service starts timing out.",
    ),
    (
        "prose",
        "Describe how incremental builds use dependency graphs and content hashes to avoid recompiling unchanged source files.",
    ),
    (
        "prose",
        "Explain why distributed tracing propagates trace and span IDs across process boundaries and how sampling controls cost.",
    ),
    (
        "prose",
        "Write a plain-English summary of how compression algorithms like LZ77 combine sliding dictionaries with entropy coding.",
    ),
    (
        "prose",
        "Explain how copy-on-write forks stay cheap at process creation time and what triggers page duplication later.",
    ),
    (
        "prose",
        "Describe the trade-offs between monolithic repositories and polyrepos for a 40-engineer product organization.",
    ),
    ("prose", "Explain what cache locality means in practice using row-major versus column-major matrix traversal."),
    (
        "prose",
        "Write a clear explanation of why schema migrations in large production tables should follow an expand-and-contract workflow.",
    ),
    # --- Code (16 prompts) ---
    (
        "code",
        "Write a Python class implementing a thread-safe bounded ring buffer with put, get, and len. Include type hints and doctests. Code only.",
    ),
    (
        "code",
        "Write a Python function implementing Dijkstra's shortest path on an adjacency list using heapq. Include type hints and tests. Code only.",
    ),
    (
        "code",
        "Write a Python context manager that times a code block with perf_counter and logs elapsed ms with a label. Include tests. Code only.",
    ),
    (
        "code",
        "Write a Python function that flattens arbitrarily nested dicts using dot notation keys with collision detection. Code only.",
    ),
    (
        "code",
        "Write a Python function implementing Levenshtein edit distance with O(min(m,n)) memory. Include type hints and tests. Code only.",
    ),
    (
        "code",
        "Write a TypeScript debounce function returning a wrapped function with cancel() and flush() methods. Code only.",
    ),
    (
        "code",
        "Write a TypeScript deepClone helper handling objects, arrays, Dates, Maps, Sets, and circular references. Code only.",
    ),
    (
        "code",
        "Write a Rust function that computes running median over a slice using two BinaryHeaps. Include unit tests. Code only.",
    ),
    (
        "code",
        "Write a Rust struct implementing a simple token bucket rate limiter with refill_rate and capacity. Include tests. Code only.",
    ),
    (
        "code",
        "Write a C++20 function that splits a std::string_view on a delimiter without heap allocations returning std::vector<std::string_view>. Code only.",
    ),
    (
        "code",
        "Write a C++20 fixed-capacity circular queue template supporting push, pop, front, empty, and full. Code only.",
    ),
    (
        "code",
        "Write a Go function that fans out HTTP HEAD checks across URLs with a worker pool and context cancellation. Code only.",
    ),
    (
        "code",
        "Write a Python parser for simple cron expressions (minute, hour) returning matching (hour, minute) pairs for a day. Code only.",
    ),
    (
        "code",
        "Write a Python generator that yields sliding windows of size k over any iterable without loading it into memory. Code only.",
    ),
    (
        "code",
        "Write a Python function that validates balanced brackets (), [], {} and returns the exact mismatch index if invalid. Code only.",
    ),
    (
        "code",
        "Write a Python function that merges k sorted iterators lazily using heapq.merge and deduplicates adjacent equal values. Code only.",
    ),
    # --- Math (12 prompts) ---
    (
        "math",
        "A store marks up an item by 40%, then discounts the marked price by 25%. What is the net percentage gain or loss? Show each step.",
    ),
    (
        "math",
        "How many distinct permutations exist of the letters in the word MISSISSIPPI? Show the factorials and final integer.",
    ),
    (
        "math",
        "Find the sum of the infinite geometric series 12 + 4 + 4/3 + 4/9 + ... and verify the partial sum error after 5 terms.",
    ),
    (
        "math",
        "A car drives 180 km at 60 km/h and returns the same 180 km at 90 km/h. What is the average speed for the round trip? Explain clearly.",
    ),
    ("math", "Solve the system: 3x + 2y = 19 and 5x - 4y = 17. Show each algebraic step and verify the solution."),
    (
        "math",
        "What is the smallest positive integer divisible by 12, 15, and 18 that leaves remainder 7 when divided by 11? Show your work.",
    ),
    (
        "math",
        "Two fair six-sided dice are rolled. What is the exact probability that the sum is prime? Show every case and reduce the fraction.",
    ),
    (
        "math",
        "A loan of $10,000 accrues 6% annual interest compounded monthly. Derive the balance after 2 years and compute it to the nearest cent.",
    ),
    ("math", "Compute the derivative of f(x) = x^3 * exp(-2x) and find all critical points where f'(x) = 0."),
    (
        "math",
        "Evaluate the definite integral from 0 to 2 of (3x^2 - 4x + 5) dx step by step and double-check by differentiating.",
    ),
    (
        "math",
        "A rectangle's length is 3 cm more than twice its width, and its perimeter is 48 cm. Find its dimensions and area.",
    ),
    ("math", "Convert the binary number 110101101 to decimal and hexadecimal, showing each place value clearly."),
    # --- SQL (12 prompts) ---
    (
        "sql",
        "Given sales(id, region, rep_id, sold_at, amount), write a PostgreSQL query computing month-over-month revenue growth per region for 2025. Explain briefly.",
    ),
    (
        "sql",
        "Given logins(user_id, login_date), write a PostgreSQL query finding each user's longest consecutive-day login streak. Explain briefly.",
    ),
    (
        "sql",
        "Given tickets(id, queue, created_at, resolved_at, priority), write a PostgreSQL query returning median and p95 resolution time in minutes per queue.",
    ),
    (
        "sql",
        "Given inventory(sku, warehouse, qty, updated_at), write a PostgreSQL query selecting the latest stock row per (sku, warehouse) using DISTINCT ON and window alternatives.",
    ),
    (
        "sql",
        "Given payments(id, customer_id, status, amount, created_at), write a PostgreSQL query identifying duplicate charges of the same amount to the same customer within 5 minutes.",
    ),
    (
        "sql",
        "Given page_views(session_id, user_id, url, viewed_at), write a PostgreSQL query building a 3-step funnel count: /pricing -> /signup -> /checkout.",
    ),
    (
        "sql",
        "Given orders(id, customer_id, total, created_at), write a PostgreSQL query classifying customers into quartiles of lifetime spend using NTILE(4).",
    ),
    (
        "sql",
        "Given shipments(order_id, carrier, shipped_at, delivered_at, promised_at), write a PostgreSQL query computing on-time delivery rate by carrier and week.",
    ),
    (
        "sql",
        "Given products(id, category, price) and order_items(order_id, product_id, qty), write a PostgreSQL query finding categories where top 20% of products drive >80% of revenue.",
    ),
    (
        "sql",
        "Given audit_log(id, entity_id, changed_at, field, old_val, new_val), write a PostgreSQL query reconstructing each entity's value as of a given timestamp.",
    ),
    (
        "sql",
        "Given metrics(host, ts, cpu_pct), write a PostgreSQL query detecting 3 consecutive 1-minute samples where cpu_pct exceeded 90%.",
    ),
    (
        "sql",
        "Given users(id, email, signup_at) and referrals(referrer_id, referred_id), write a PostgreSQL query listing the top 10 referrers with direct and second-hop referral counts.",
    ),
    # --- JSON (10 prompts) ---
    (
        "json",
        "Return a JSON object defining an OpenAPI 3.1 snippet for GET /v1/tasks with pagination query params, 200 response, and 401/429 errors. JSON only.",
    ),
    (
        "json",
        "Return a JSON array of 10 fictional observability alert rules with name, expr, for_duration, severity, team, and runbook_url. JSON only.",
    ),
    (
        "json",
        "Return a JSON object representing a feature-flag configuration with 8 flags, rollout percentages, targeting rules, and fallback values. JSON only.",
    ),
    (
        "json",
        "Return a JSON array of 8 fictional ML benchmark runs with model, quant, hardware, ttft_ms, decode_tps, accepted_per_cycle, and notes. JSON only.",
    ),
    (
        "json",
        "Return a JSON Schema validating a CI workflow file with triggers, jobs, runner OS enum, steps array, env map, and timeout_minutes. JSON only.",
    ),
    (
        "json",
        "Return a JSON object describing a multi-region PostgreSQL topology with primary, replicas, failover priorities, and backup retention policies. JSON only.",
    ),
    (
        "json",
        "Return a JSON array of 10 fictional restaurant menu items with id, name, category, price, allergens array, and vegetarian boolean. JSON only.",
    ),
    (
        "json",
        "Return a JSON object mapping 6 HTTP error codes to structured client retry strategies including retryable boolean, backoff_ms, and max_retries. JSON only.",
    ),
    (
        "json",
        "Return a JSON array of 8 synthetic customer support tickets with id, priority, channel, created_at, tags, and summary. JSON only.",
    ),
    (
        "json",
        "Return a JSON object representing a Terraform-style module summary with variables, outputs, providers, and estimated monthly costs. JSON only.",
    ),
    # --- Edit / Refactor (10 prompts) ---
    (
        "edit",
        "Refactor this Python function to use pathlib, avoid broad except, and raise a clear ValueError on invalid JSON. Return code only.\n\nimport json\ndef load_cfg(p):\n    try:\n        return json.loads(open(p).read())\n    except:\n        return {}",
    ),
    (
        "edit",
        "Rewrite this Python loop using Counter and heapq.nlargest for clarity and performance while preserving tie-breaking stability. Code only.\n\ndef top_words(text, k):\n    d = {}\n    for w in text.lower().split():\n        if w in d: d[w] += 1\n        else: d[w] = 1\n    return sorted(d.items(), key=lambda x: (-x[1], x[0]))[:k]",
    ),
    (
        "edit",
        "Fix the bug in this binary search so it returns the first index >= target (lower_bound) without integer overflow. Code only.\n\nint lower_bound(const int* a, int n, int target) {\n    int lo = 0, hi = n - 1;\n    while (lo < hi) {\n        int mid = (lo + hi) / 2;\n        if (a[mid] < target) lo = mid; else hi = mid - 1;\n    }\n    return lo;\n}",
    ),
    (
        "edit",
        "Convert this synchronous Python requests fetcher to use a reusable httpx.Client with timeout, status check, and retry on 503. Code only.\n\nimport requests\ndef get_json(url):\n    return requests.get(url).json()",
    ),
    (
        "edit",
        "Add strict input validation and immutable return values to this TypeScript cart total helper. Code only.\n\nfunction cartTotal(items: any[], taxRate: number) {\n  let sum = 0;\n  for (const it of items) sum += it.price * it.qty;\n  return sum + sum * taxRate;\n}",
    ),
    (
        "edit",
        "Rewrite this SQL query to avoid SELECT *, use explicit JOIN syntax, and filter NULL dates safely. Query only.\n\nSELECT * FROM orders o, customers c WHERE o.customer_id = c.id AND YEAR(o.created_at) = 2025 AND c.active = true;",
    ),
    (
        "edit",
        "Refactor this Go function to accept context.Context and return wrapped errors instead of panicking. Code only.\n\nfunc readConfig(path string) []byte {\n    b, err := os.ReadFile(path)\n    if err != nil { panic(err) }\n    return b\n}",
    ),
    (
        "edit",
        "Simplify this Python function using early returns and explicit typing without changing its behavior. Code only.\n\ndef discount(price, member, coupon):\n    if price > 0:\n        if member:\n            if coupon:\n                return price * 0.75\n            else:\n                return price * 0.85\n        else:\n            if coupon:\n                return price * 0.9\n            else:\n                return price\n    else:\n        return 0",
    ),
    (
        "edit",
        "Fix the mutable default argument and off-by-one chunking bug in this Python helper. Code only.\n\ndef chunk_append(seq, size, out=[]):\n    for i in range(0, len(seq) - size, size):\n        out.append(seq[i:i+size])\n    return out",
    ),
    (
        "edit",
        "Convert this Python string formatting loop to stream cleanly with StringIO or join and skip empty lines. Code only.\n\ndef format_csv(rows):\n    s = ''\n    for r in rows:\n        if len(r) > 0:\n            s = s + ','.join(str(x) for x in r) + '\\n'\n    return s",
    ),
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _read_stderr_tail(stderr_file: tempfile.TemporaryFile, limit: int = 4000) -> str:
    stderr_file.flush()
    stderr_file.seek(0)
    data = stderr_file.read()
    if len(data) > limit:
        return "...\n" + data[-limit:]
    return data


def wait_ready(url: str, proc: subprocess.Popen, stderr_file: tempfile.TemporaryFile, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            err = _read_stderr_tail(stderr_file).strip()
            detail = f"\n{err}" if err else ""
            raise RuntimeError(f"gorilla-alloy serve exited early with code {proc.returncode}{detail}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (OSError, urllib.error.URLError, http.client.HTTPException):
            time.sleep(0.25)
    err = _read_stderr_tail(stderr_file).strip()
    detail = f"\n{err}" if err else ""
    raise TimeoutError(f"server did not become ready at {url} within {timeout_s}s{detail}")


def post_chat(base_url: str, prompt: str, max_tokens: int) -> tuple[str, dict, str]:
    body = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    content = choice["message"].get("content") or ""
    finish_reason = choice.get("finish_reason") or ""
    return content, data.get("timings", {}), finish_reason


def format_chat_text(prompt: str, completion: str, finish_reason: str) -> str:
    """Format a single-turn rollout to match chatPrompt() in src/chat.mm byte-for-byte."""
    eos = "<|im_end|>\n" if finish_reason == "stop" else ""
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think></think>{completion}{eos}"
    )


def write_docs_tsv(jsonl_path: str, tsv_path: str) -> int:
    n = 0
    with open(jsonl_path) as fin, open(tsv_path, "wb") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            text = format_chat_text(row["prompt"], row["completion"], row.get("finish_reason", ""))
            b = text.encode("utf-8")
            fout.write(f"onpolicy_harvest_{row['category']}\t{len(b)}\n".encode())
            fout.write(b)
            fout.write(b"\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest on-policy rollouts via gorilla-alloy serve.")
    ap.add_argument("--bin", default="build/gorilla-alloy", help="path to gorilla-alloy binary")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--prompts", default="", help="optional JSONL of {category, prompt}")
    ap.add_argument("--max-tokens-per-prompt", type=int, default=512)
    ap.add_argument("--target-total-tokens", type=int, default=60000)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument(
        "--extra-serve-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="extra flags forwarded to gorilla-alloy serve (must be the last flag)",
    )
    args = ap.parse_args()
    extra_serve_args = list(args.extra_serve_args)
    if extra_serve_args and extra_serve_args[0] == "--":
        extra_serve_args = extra_serve_args[1:]

    os.makedirs(args.out, exist_ok=True)
    jsonl_path = os.path.join(args.out, "rollouts.jsonl")
    tsv_path = os.path.join(args.out, "rollouts.tsv")

    prompts = list(BUILTIN_PROMPTS)
    if args.prompts:
        prompts = []
        with open(args.prompts) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    prompts.append((r["category"], r["prompt"]))

    done_prompts: set[str] = set()
    total_gen = 0
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done_prompts.add(r["prompt"])
                    total_gen += int(r.get("completion_tokens", 0))
        print(f"Resuming: {len(done_prompts)} prompts, {total_gen:,d} tokens already saved")

    todo = [(c, p) for (c, p) in prompts if p not in done_prompts]
    if not todo or total_gen >= args.target_total_tokens:
        n = write_docs_tsv(jsonl_path, tsv_path)
        print(f"Nothing to harvest; wrote {n} docs to {tsv_path}")
        return

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [args.bin, "--max-context", str(args.max_context), "serve", "--host", "127.0.0.1", "--port", str(port)]
    cmd.extend(extra_serve_args)
    print(f"Starting: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stderr_file:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_file, text=True)
        try:
            wait_ready(f"{base_url}/ready", proc, stderr_file)
            with open(jsonl_path, "a") as out_f:
                for idx, (cat, prompt) in enumerate(todo, 1):
                    if total_gen >= args.target_total_tokens:
                        break
                    content, timings, finish_reason = post_chat(base_url, prompt, args.max_tokens_per_prompt)
                    pred_n = int(timings.get("predicted_n", max(1, len(content) // 4)))
                    tps = float(timings.get("predicted_per_second", 0.0))
                    rec = {
                        "category": cat,
                        "prompt": prompt,
                        "completion": content,
                        "completion_tokens": pred_n,
                        "finish_reason": finish_reason,
                        "decode_tps": round(tps, 1),
                    }
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    total_gen += pred_n
                    elapsed = time.time() - t0
                    if idx % 10 == 0 or idx == 1 or total_gen >= args.target_total_tokens:
                        print(
                            f"[{idx:3d}/{len(todo)}] {cat:5s} +{pred_n:3d} tok ({tps:5.1f} tok/s) | "
                            f"total={total_gen:,d} tok | {elapsed:.1f}s",
                            flush=True,
                        )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    n = write_docs_tsv(jsonl_path, tsv_path)
    print(f"DONE: {n} docs, {total_gen:,d} generated tokens -> {tsv_path}")


if __name__ == "__main__":
    main()
