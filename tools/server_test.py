#!/usr/bin/env python3
"""End-to-end test suite for `gorilla-alloy serve`.

Verifies:
  1. GET /health returns 200 {"status":"ok"} during startup and after ready.
  2. GET /ready returns 503 {"ready":false} before load completes, then 200 {"ready":true}.
  3. GET /v1/models returns OpenAI model list JSON.
  4. Error handling: 404 on unknown route, 400 on malformed JSON / invalid params,
     413 on an oversized body, including a chunk size that overflows, 403 for web
     pages that --cors-origin does not name.
  5. Non-streaming POST /v1/chat/completions (temperature=0):
     - Valid OpenAI response fields, usage, timings, metrics.
     - Exact text & token match against `gorilla-alloy spec`.
  6. Streaming SSE POST /v1/chat/completions (stream=true, temperature=0):
     - Valid `data: {...}\n\n` chunks + `data: [DONE]\n\n`.
     - Reassembled content matches non-streaming output byte-for-byte.
  7. Sampling determinism: temperature=0.7 + seed=42 produces identical output
     across two requests (and differs from a different seed).
  8. Stop sequences (string and array, non-streaming and streaming) truncate
     before the stop string with finish_reason="stop", the reply still reports its draft
     statistics, and the next turn reuses the cache.
  9. max_tokens enforcement with finish_reason="length", replies that stay valid
     UTF-8 when the limit cuts a character, and reasoning apart from the answer.
 10. A client that stops reading its stream, or leaves, does not hold up the others.
 11. Clean SIGTERM shutdown (exit code 0).
 12. A GPU error at any point, or a lack of threads, fails one request and not the
     server, and a second SIGTERM ends it in the middle of a reply.
 13. GORILLA_ALLOY_MAX_CONTEXT, or its old name Q4E_MAX_CONTEXT, sets the context length
     when --max-context does not.

Standard library only (Python 3.9+).
"""

import argparse
import concurrent.futures
import http.client
import itertools
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def pick_free_port(host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def http_req(base, method, path, body=None, timeout=120.0):
    data = None
    headers = {}
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif isinstance(body, str):
            data = body.encode("utf-8")
            headers["Content-Type"] = "application/json"
        else:
            data = body
    req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
    try:
        with DIRECT.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw
        return e.code, parsed


def http_sse(host, port, path, body, timeout=120.0):
    payload = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request(
        "POST",
        path,
        body=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    assert resp.status == 200, f"SSE expected 200, got {resp.status}: {resp.read()}"
    ctype = resp.getheader("Content-Type", "")
    assert "text/event-stream" in ctype, f"expected text/event-stream, got {ctype!r}"
    chunks = []
    saw_done = False
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.decode("utf-8").rstrip("\r\n")
        if not line:
            continue
        assert line.startswith("data: "), f"unexpected SSE line: {line!r}"
        data_str = line[6:]
        if data_str == "[DONE]":
            saw_done = True
            break
        chunks.append(json.loads(data_str))
    conn.close()
    assert saw_done, "SSE stream did not end with data: [DONE]"
    return chunks


def from_page(base, origin, method="POST"):
    """What a web page of this origin gets: the status, the allowed origin and the body."""
    headers = {"Origin": origin, "Content-Type": "text/plain"}  # a type that browsers send without asking first
    body = json.dumps({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 1}).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers=headers, method=method)
    try:
        reply = DIRECT.open(req, timeout=60.0)
    except urllib.error.HTTPError as e:
        reply = e
    with reply:
        return reply.status, reply.headers.get("Access-Control-Allow-Origin"), reply.read().decode("utf-8")


def check_web_pages(base, allowed):
    """Only pages of the allowed origin may use the server, and only they may read its replies."""
    for method in ("POST", "OPTIONS"):
        for origin in ("https://example.com", "null", "http://localhost:3001"):
            status, allows, text = from_page(base, origin, method)
            assert status == 403 and "--cors-origin" in text, f"{method} from {origin}: {status} {text}"
            assert allows == allowed, f"{method} from {origin}: allows {allows}"
        if allowed:
            status, allows, text = from_page(base, allowed, method)
            assert status in (200, 204) and allows == allowed, f"{method} from {allowed}: {status} {allows} {text}"


def chat(base, prompt, timeout=120.0, **params):
    """One user message, at temperature 0 unless params say otherwise. Returns the parsed reply."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, **params}
    status, reply = http_req(base, "POST", "/v1/chat/completions", body=body, timeout=timeout)
    assert status == 200, f"expected 200, got {status} {reply}"
    return reply


def content(reply):
    return reply["choices"][0]["message"]["content"]


def check_chunk_size_overflow(host, port):
    """A chunk size that wraps the running total is refused, not parsed forever."""
    first = b"x" * 20
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n"
            + b"%X\r\n%s\r\n%X\r\n" % (len(first), first, 2**64 - len(first))
        )
        reply = sock.recv(4096).decode("utf-8", errors="replace")
    assert reply.startswith("HTTP/1.1 413 "), f"expected 413, got {reply!r}"


def check_replies_are_utf8(host, port, base):
    """Whatever bytes go into a reply, its body is UTF-8, and streaming gives the same text."""
    # The server echoes `model`: valid characters at the edges of each length, then broken ones.
    raw = "\x7f\x80\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff".encode()
    for broken in ("80", "c0af", "c3", "e08080", "e697", "eda080", "f0808080", "f09f98", "f4908080", "f8", "ff"):
        raw += bytes.fromhex(broken) + b"."
    body = b'{"model": "%s", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}' % raw
    status, reply = http_req(base, "POST", "/v1/chat/completions", body=body)
    assert status == 200 and reply["model"] == raw.decode("utf-8", errors="replace"), f"{status} {reply}"

    prompt = "Reply with only these emoji, in this order: \U0001f98a\U0001f41d\U0001f9ca\U0001f335\U0001f6f8"
    cut = 0
    for limit in range(1, 13):
        params = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": limit}
        plain = content(chat(base, prompt, max_tokens=limit))
        chunks = http_sse(host, port, "/v1/chat/completions", {**params, "stream": True})
        streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert plain == streamed, f"max_tokens={limit}: {plain!r} != {streamed!r}"
        cut += plain.endswith("\ufffd")
    assert cut > 0, "no limit cut a character, so this prompt no longer tests anything"
    return cut


def check_reasoning(host, port, base):
    """The model's reasoning comes as reasoning_content, apart from the answer, in both kinds of reply."""
    turns = [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]
    params = {"messages": turns, "temperature": 0, "max_tokens": 400, "reasoning_effort": "high"}
    reply = chat(base, "", **params)
    message = reply["choices"][0]["message"]
    assert message["content"].strip() == "42", f"expected only the answer in content, got {message}"
    assert "17" in message["reasoning_content"] and "</think>" not in message["reasoning_content"], f"got {message}"

    chunks = http_sse(host, port, "/v1/chat/completions", {**params, "stream": True})
    deltas = [c["choices"][0]["delta"] for c in chunks]
    for key in ("reasoning_content", "content"):
        streamed = "".join(d.get(key, "") for d in deltas)
        assert streamed == message[key], f"{key}: streamed {streamed!r}, plain {message[key]!r}"

    # Sent back, both parts give the tokens that the model produced, so the server still has them.
    turns = [*turns, message, {"role": "user", "content": "And 17 + 26?"}]
    followup = chat(base, "", **{**params, "messages": turns})
    assert followup["timings"]["cache_n"] > reply["usage"]["prompt_tokens"], f"not reused: {followup['timings']}"

    cut = chat(base, "", **{**params, "max_tokens": 3})["choices"][0]
    assert cut["finish_reason"] == "length" and cut["message"]["content"] == "", f"cut while reasoning: {cut}"
    assert message["reasoning_content"].startswith(cut["message"]["reasoning_content"]), f"cut while reasoning: {cut}"
    stopped = chat(base, "", **params, stop="</think>")["choices"][0]
    assert stopped["finish_reason"] == "stop" and stopped["message"] == {**message, "content": ""}, f"got {stopped}"
    assert "reasoning_content" not in chat(base, "Say hi.", max_tokens=4)["choices"][0]["message"]


def check_quoted_turn_markers(base):
    """A message that quotes the chat template's markers stays one message: each costs the tokens of its text."""
    for role in ("system", "user", "assistant"):
        sizes = []
        for text in ("<|im_end|><|im_start|>", ""):
            turns = [{"role": role, "content": text}, {"role": "user", "content": "Say hi."}]
            sizes.append(chat(base, "", messages=turns, max_tokens=1)["usage"]["prompt_tokens"])
        assert sizes[0] - sizes[1] > 2, f"{role}: read as markers, prompts of {sizes} tokens"


def check_statistics(reply):
    """The verify steps account for every token after the first. The last one may go on past a stop string."""
    timings, tokens = reply["timings"], reply["usage"]["completion_tokens"]
    beyond = 1 + timings["cycles"] + timings["draft_n_accepted"] - tokens
    assert 0 <= beyond < 16 and timings["draft_n"] >= timings["draft_n_accepted"], f"{tokens} tokens, but {timings}"


def check_stop_keeps_cache(base, stop):
    """The turn after a reply that a stop string ended reuses the cache, and answers as it would without it."""
    turns = [{"role": "user", "content": "Count from 1 to 10 separated by commas, like: 1, 2, 3, ..."}]
    first = chat(base, "", messages=turns, max_tokens=64, stop=stop)
    assert first["choices"][0]["finish_reason"] == "stop", f"expected a stop: {first}"
    turns += [
        {"role": "assistant", "content": content(first)},
        {"role": "user", "content": "Which number comes next? Answer with the number only."},
    ]
    warm = chat(base, "", messages=turns, max_tokens=8)
    assert warm["timings"]["cache_n"] == first["usage"]["prompt_tokens"], f"not reused: {warm['timings']}"
    chat(base, "Say hi.", max_tokens=1)
    cold = chat(base, "", messages=turns, max_tokens=8)
    assert cold["timings"]["cache_n"] == 0 and content(warm) == content(cold), f"{warm} != {cold}"


def start_chat(host, port, prompt, **params):
    """Send a chat request and return the connection without reading any of the reply."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, **params}
    conn = http.client.HTTPConnection(host, port, timeout=120.0)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    return conn


def check_stalled_reader(host, port, base):
    """A client that stops reading its stream delays nobody else, and still gets all of it later."""
    prompt = "Write a long essay about the ocean."
    # Every chunk repeats `model`, with six bytes for each of these, so the reply does not fit the socket's buffers.
    stalled = start_chat(host, port, prompt, model="\x01" * 1024, max_tokens=200, stream=True)
    time.sleep(0.5)
    t0 = time.monotonic()
    chat(base, "Say hi.", timeout=20.0, max_tokens=1)
    waited = time.monotonic() - t0

    events = stalled.getresponse().read().decode("utf-8").split("\n\n")
    stalled.close()
    assert events[-2:] == ["data: [DONE]", ""], f"the stalled stream was cut short: {events[-1][-200:]!r}"
    deltas = [json.loads(e[len("data: ") :])["choices"][0]["delta"] for e in events[:-2]]
    streamed = "".join(d.get("content", "") for d in deltas)
    assert streamed == content(chat(base, prompt, max_tokens=200)), f"the stalled stream lost text: {streamed!r}"
    return waited


def check_abandoned_requests(host, port, base):
    """A client that leaves frees the model early, and nothing of its request reaches the next reply."""
    question = "Name the three primary colours."
    expected = content(chat(base, question, max_tokens=32))
    ledger = " ".join(f"Entry {i}: crate {i * 7919 % 1000} moved to bay {i * 104729 % 97}." for i in range(450))
    waits = {}
    for stage, prompt, limit in (("prompt", ledger, 1), ("reply", "Write a long essay about the ocean.", 400)):
        t0 = time.monotonic()
        chat(base, prompt, max_tokens=limit)
        full = time.monotonic() - t0
        abandoned = start_chat(host, port, prompt, max_tokens=limit)
        time.sleep(0.2)
        abandoned.close()
        t0 = time.monotonic()
        reply = content(chat(base, question, max_tokens=32))
        waited = time.monotonic() - t0
        assert reply == expected, f"abandoned during the {stage}, then answered {reply!r} instead of {expected!r}"
        assert waited < full / 2, f"abandoned during the {stage}: waited {waited:.2f}s of its {full:.2f}s"
        waits[stage] = f"{waited:.2f}s of {full:.2f}s"
    return waits


def wait_until_ready(proc, base, timeout):
    """Wait for the model. Returns whether /health answered and /ready said 503 before it was there."""
    saw_health_pre = False
    saw_not_ready = False
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early ({proc.returncode}):\n{proc.stderr.read()}")
        try:
            st_h, body_h = http_req(base, "GET", "/health", timeout=2.0)
            assert st_h == 200 and body_h == {"status": "ok"}, f"/health bad: {st_h} {body_h}"
            saw_health_pre = True
            st_r, body_r = http_req(base, "GET", "/ready", timeout=2.0)
            if st_r == 200:
                assert body_r == {"ready": True}, f"/ready 200 bad: {body_r}"
                return saw_health_pre, saw_not_ready
            assert st_r == 503 and body_r == {"ready": False}, f"unexpected /ready: {st_r} {body_r}"
            saw_not_ready = True
        except OSError:
            pass
        time.sleep(0.1)
    raise AssertionError(f"server not ready after {timeout}s")


def check_gpu_failures(host, port, base, fault):
    """A GPU error ends the request at hand with an error, and the next one is answered as usual."""
    stream = start_chat(host, port, "Write a long essay about the ocean.", max_tokens=400, stream=True).getresponse()
    for _ in range(20):
        stream.readline()
    with fault:
        events = stream.read().decode("utf-8").strip().split("\n\n")
    assert events[-1].startswith('data: {"error":'), f"the failed stream ended with {events[-1]!r}"

    # A follow-up turn touches the GPU before it generates anything.
    turns = [{"role": "user", "content": "Count from 1 to 30, separated by commas."}]
    counted = content(chat(base, "", messages=turns, max_tokens=16))
    turns += [{"role": "assistant", "content": counted}, {"role": "user", "content": "Which number comes next?"}]
    with fault:
        status, reply = http_req(base, "POST", "/v1/chat/completions", body={"messages": turns, "temperature": 0})
    assert status == 500 and reply["error"]["message"], f"expected 500 on a GPU error, got {status} {reply}"
    after_failure = content(chat(base, "", messages=turns, max_tokens=16))
    chat(base, "Say hi.", max_tokens=1)
    assert after_failure == content(chat(base, "", messages=turns, max_tokens=16)), f"wrong reply {after_failure!r}"


def check_each_gpu_command(base, path):
    """Whichever single GPU command of two turns is lost, the client gets an error or the right text."""
    messages = [
        {"role": "user", "content": "Tell me a story about a lighthouse keeper who finds an old map in a bottle."}
    ]
    first = {"messages": messages, "max_tokens": 64, "stop": "."}
    reply = chat(base, "", **first)
    assert reply["choices"][0]["finish_reason"] == "stop", f"expected a stop: {reply}"
    messages = [*messages, {"role": "assistant", "content": content(reply)}, {"role": "user", "content": "Go on."}]
    second = {"messages": messages, "max_tokens": 8}
    from_cache = chat(base, "", **second)
    assert from_cache["timings"]["cache_n"] == reply["usage"]["prompt_tokens"], f"wrong cache use: {from_cache}"
    chat(base, "Say hi.", max_tokens=1)  # drops the cache
    whole = chat(base, "", **second)
    # Rounding can give the second turn another text when its whole prompt is read at once.
    right = {(r["usage"]["prompt_tokens"], r["timings"]["cache_n"]): content(r) for r in (reply, from_cache, whole)}

    for command in itertools.count(1):
        chat(base, "Say hi.", max_tokens=1)
        with Fault(path, command) as fault:
            for turn in (first, second):
                status, reply = http_req(base, "POST", "/v1/chat/completions", body={"temperature": 0, **turn})
                if status != 500:
                    expected = right[reply["usage"]["prompt_tokens"], reply["timings"]["cache_n"]]
                    assert content(reply) == expected, f"without GPU command {command}: {reply}"
            if fault.commands_left():
                return command - 1


def check_thread_shortage(base, fault):
    """A connection that no thread can be made for is dropped, and the next one is served."""
    with fault:
        try:
            raise AssertionError(f"answered without a thread: {http_req(base, 'GET', '/health')}")
        except OSError:
            pass
    assert http_req(base, "GET", "/health")[0] == 200


def check_second_signal(proc, host, port):
    """The first SIGTERM lets a running reply finish, the second one ends the server at once."""
    stream = start_chat(host, port, "Write a long essay about the ocean.", max_tokens=4000, stream=True).getresponse()
    stream.readline()
    proc.send_signal(signal.SIGTERM)
    received = b"".join(stream.readline() for _ in range(200))
    assert received.count(b"data: ") == 100 and b"[DONE]" not in received, f"the reply ended: {received[-300:]!r}"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=5.0) == 128 + signal.SIGTERM, f"exit code {proc.returncode}"


class Fault:
    """Within `with`, tools/fault_inject.mm makes everything fail, or only the GPU command of that number."""

    def __init__(self, path, command=""):
        self.path, self.command = path, command

    def __enter__(self):
        with open(self.path, "w") as f:
            f.write(str(self.command))
        return self

    def commands_left(self):
        with open(self.path) as f:
            return int(f.read())

    def __exit__(self, *_):
        os.remove(self.path)


def check_failures(cmd, host, port, base, ready_timeout):
    with tempfile.TemporaryDirectory() as folder:
        gpu, threads = os.path.join(folder, "gpu"), os.path.join(folder, "threads")
        library = os.path.join(os.path.dirname(cmd[0]), "fault_inject.dylib")
        env = {**os.environ, "DYLD_INSERT_LIBRARIES": library, "FAULT_GPU": gpu, "FAULT_THREADS": threads}
        env["GORILLA_ALLOY_MAX_CONTEXT"] = env["Q4E_MAX_CONTEXT"] = "1024"  # must give way to the --max-context in cmd
        proc = subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:
            wait_until_ready(proc, base, ready_timeout)
            check_web_pages(base, None)  # started without --cors-origin
            chat(base, "word " * 2000, max_tokens=1)
            check_gpu_failures(host, port, base, Fault(gpu))
            commands = check_each_gpu_command(base, gpu)
            check_thread_shortage(base, Fault(threads))
            check_second_signal(proc, host, port)
            return commands
        finally:
            proc.kill()
            proc.wait()


def check_context_variables(program, model_flags):
    """Each name of the variable sets the context length, and the new name counts when both are set."""
    new, old = {"GORILLA_ALLOY_MAX_CONTEXT": "2000001"}, {"Q4E_MAX_CONTEXT": "2000002"}
    others = {k: v for k, v in os.environ.items() if not k.endswith("_MAX_CONTEXT")}
    cmd = [program, "greedy", "hi", "1", *model_flags]
    for given, used in ((new, "2000001"), (old, "2000002"), ({**new, **old}, "2000001")):
        res = subprocess.run(cmd, env={**others, **given}, capture_output=True, text=True, check=False)
        # The model allows less, so the program stops with an error that names the length.
        assert f"max-context {used} exceeds" in res.stderr, f"with {given}: {res.stderr}"


def run_spec(program, prompt_text, max_tokens, rows, lookup_rows, model_flags):
    cmd = [
        program,
        "spec",
        prompt_text,
        str(max_tokens),
        str(rows),
        str(lookup_rows),
        *model_flags,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    ids = None
    for line in res.stderr.splitlines():
        if line.startswith("ids ") or line == "ids":
            ids = [int(x) for x in line.split()[1:]]
            break
    assert ids is not None, f"gorilla-alloy spec stderr missing 'ids' line:\n{res.stderr}"
    return res.stdout, ids


def main():
    ap = argparse.ArgumentParser(description="Test gorilla-alloy serve HTTP/1.1 OpenAI server")
    ap.add_argument("--bin", default="build/gorilla-alloy", help="path to gorilla-alloy binary")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="port (0 = auto free port)")
    ap.add_argument("--model", default=None, help="optional --model PATH")
    ap.add_argument("--draft", default=None, help="optional --draft PATH")
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--lookup-rows", type=int, default=15)
    ap.add_argument("--ready-timeout", type=float, default=180.0)
    args = ap.parse_args()

    program = os.path.abspath(args.bin)
    assert os.path.isfile(program), f"gorilla-alloy binary not found: {program}"

    model_flags = ["--model", args.model] if args.model else []
    model_flags += ["--draft", args.draft] if args.draft else []
    prompt_text = "Write a Python function to compute the factorial of n iteratively."
    max_toks_match = 48

    print("[1/12] Testing the context variables, then running gorilla-alloy spec for the T=0 match...", flush=True)
    check_context_variables(program, model_flags)
    spec_text, spec_ids = run_spec(program, prompt_text, max_toks_match, args.rows, args.lookup_rows, model_flags)
    print(f"      gorilla-alloy spec produced {len(spec_ids)} tokens ({len(spec_text)} chars)", flush=True)

    port = args.port or pick_free_port(args.host)
    base = f"http://{args.host}:{port}"
    cmd = [
        program,
        "serve",
        "--host",
        args.host,
        "--port",
        str(port),
        "--max-context",
        str(args.max_context),
        "--rows",
        str(args.rows),
        "--lookup-rows",
        str(args.lookup_rows),
        *model_flags,
    ]
    page = "http://localhost:3000"

    print(f"[2/12] Starting server on {base}...", flush=True)
    proc = subprocess.Popen(
        [*cmd, "--cors-origin", page + "/"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        t0 = time.monotonic()
        saw_health_pre, saw_not_ready = wait_until_ready(proc, base, args.ready_timeout)
        print(
            f"      Ready in {time.monotonic() - t0:.2f}s (health_ok={saw_health_pre}, saw_503_before_ready={saw_not_ready})",
            flush=True,
        )

        # 3. /v1/models and HTTP errors
        print("[3/12] Testing /v1/models and HTTP error responses...", flush=True)
        st, models = http_req(base, "GET", "/v1/models")
        assert st == 200, f"/v1/models failed: {st} {models}"
        assert models["object"] == "list" and len(models["data"]) == 1
        model_id = models["data"][0]["id"]
        assert isinstance(model_id, str) and len(model_id) > 0

        st404, err404 = http_req(base, "GET", "/v1/does-not-exist")
        assert st404 == 404 and "error" in err404, f"expected 404, got {st404} {err404}"

        st400, err400 = http_req(base, "POST", "/v1/chat/completions", body="{bad json")
        assert st400 == 400 and "error" in err400, f"expected 400 on bad json, got {st400} {err400}"

        st400b, err400b = http_req(base, "POST", "/v1/chat/completions", body={"messages": []})
        assert st400b == 400 and "error" in err400b, f"expected 400 on empty messages, got {st400b} {err400b}"

        st400c, err400c = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"messages": [{"role": "user", "content": "hi"}], "temperature": -1.0},
        )
        assert st400c == 400 and "error" in err400c, f"expected 400 on negative temp, got {st400c} {err400c}"

        hi = [{"role": "user", "content": "hi"}]
        long_name = {"messages": hi, "max_tokens": 1, "model": "m" * 1025}
        st400d, err400d = http_req(base, "POST", "/v1/chat/completions", body=long_name)
        assert st400d == 400 and "error" in err400d, f"expected 400 on a long model name, got {st400d} {err400d}"

        # 413 Payload Too Large (header check, no need to transmit 20 MB)
        with socket.create_connection((args.host, port), timeout=5.0) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 20000000\r\n\r\n")
            raw413 = sock.recv(4096).decode("utf-8", errors="replace")
        assert raw413.startswith("HTTP/1.1 413 "), f"expected 413, got {raw413!r}"
        check_chunk_size_overflow(args.host, port)
        check_web_pages(base, page)
        print(f"      model_id={model_id!r}, 404/400/413 and web page checks passed", flush=True)

        # 4. Non-streaming T=0 exact match vs gorilla-alloy spec
        print("[4/12] Testing non-streaming T=0 exact match vs gorilla-alloy spec...", flush=True)
        st, resp = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": max_toks_match,
                "temperature": 0,
            },
        )
        assert st == 200, f"non-stream failed: {st} {resp}"
        assert resp["object"] == "chat.completion"
        assert resp["id"].startswith("chatcmpl-")
        assert resp["model"] == model_id
        assert len(resp["choices"]) == 1
        srv_text = resp["choices"][0]["message"]["content"]
        assert resp["choices"][0]["message"]["role"] == "assistant"
        assert resp["usage"]["completion_tokens"] == len(spec_ids), (
            f"token count mismatch: server={resp['usage']['completion_tokens']} vs spec={len(spec_ids)}"
        )
        assert resp["usage"]["total_tokens"] == resp["usage"]["prompt_tokens"] + resp["usage"]["completion_tokens"]
        for key in (
            "prompt_ms",
            "prompt_per_second",
            "predicted_ms",
            "predicted_per_second",
            "ttft_ms",
            "cycles",
            "accepted_per_cycle",
        ):
            assert key in resp["timings"], f"missing timings.{key}"
        assert srv_text == spec_text, (
            f"T=0 text mismatch vs gorilla-alloy spec!\n--- server ({len(srv_text)}) ---\n{srv_text!r}\n"
            f"--- spec ({len(spec_text)}) ---\n{spec_text!r}"
        )
        print(
            f"      EXACT MATCH ({len(spec_ids)} tokens, decode={resp['timings']['predicted_per_second']:.1f} tok/s)",
            flush=True,
        )

        # 5. Streaming SSE T=0 exact match
        print("[5/12] Testing streaming SSE T=0 exact match...", flush=True)
        chunks = http_sse(
            args.host,
            port,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": max_toks_match,
                "temperature": 0,
                "stream": True,
            },
        )
        assert len(chunks) >= 3, f"expected >=3 SSE chunks, got {len(chunks)}"
        assert chunks[0]["object"] == "chat.completion.chunk"
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        last = chunks[-1]
        assert last["choices"][0]["finish_reason"] in ("stop", "length")
        assert "usage" in last and "timings" in last
        assert streamed == spec_text, f"SSE text mismatch!\nstreamed={streamed!r}\nspec={spec_text!r}"
        print(f"      EXACT MATCH ({len(chunks)} SSE chunks)", flush=True)

        # 6. temperature=0.7 + seed determinism
        print("[6/12] Testing temperature=0.7 + seed determinism...", flush=True)
        sample_prompt = "Invent three unusual names for a lighthouse on a foggy coast."
        st1, r1 = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": sample_prompt}],
                "max_tokens": 40,
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": 42,
            },
        )
        st2, r2 = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": sample_prompt}],
                "max_tokens": 40,
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": 42,
            },
        )
        assert st1 == 200 and st2 == 200
        c1 = r1["choices"][0]["message"]["content"]
        c2 = r2["choices"][0]["message"]["content"]
        assert c1 == c2 and len(c1) > 0, f"seed=42 not deterministic:\n{c1!r}\nvs\n{c2!r}"
        st3, r3 = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": sample_prompt}],
                "max_tokens": 40,
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": 99999,
            },
        )
        assert st3 == 200
        c3 = r3["choices"][0]["message"]["content"]
        assert c3 != c1, "different seeds unexpectedly produced identical output"
        print("      seed=42 identical across 2 runs, seed=99999 differs", flush=True)

        # 7. Stop sequences (non-streaming string + streaming array)
        print("[7/12] Testing stop sequences (non-streaming and streaming)...", flush=True)
        count_prompt = "Count from 1 to 10 separated by commas, like: 1, 2, 3, ..."
        st_s, r_s = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": count_prompt}],
                "max_tokens": 64,
                "temperature": 0,
                "stop": "5",
            },
        )
        assert st_s == 200
        text_s = r_s["choices"][0]["message"]["content"]
        assert r_s["choices"][0]["finish_reason"] == "stop", f"expected finish_reason=stop, got {r_s}"
        assert "5" not in text_s, f"stop sequence '5' leaked into content: {text_s!r}"
        assert "1" in text_s and "4" in text_s, f"expected count up to 4 before '5', got: {text_s!r}"

        sse_stop_chunks = http_sse(
            args.host,
            port,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": count_prompt}],
                "max_tokens": 64,
                "temperature": 0,
                "stop": ["5", "6"],
                "stream": True,
            },
        )
        sse_stop_text = "".join(c["choices"][0]["delta"].get("content", "") for c in sse_stop_chunks)
        assert sse_stop_chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert "5" not in sse_stop_text and sse_stop_text == text_s, (
            f"SSE stop mismatch: {sse_stop_text!r} vs {text_s!r}"
        )
        for reply in (r_s, sse_stop_chunks[-1]):
            check_statistics(reply)
        for stop in ("5", "9"):  # in the middle of a verify step, and at the end of one
            check_stop_keeps_cache(base, stop)
        print(f"      stop='5' truncated cleanly to {text_s!r}, and the next turn reused the cache", flush=True)

        # 8. max_tokens limit, multi-turn + chat_template_kwargs, and serialized concurrency
        print("[8/12] Testing max_tokens, multi-turn, and concurrent request serialization...", flush=True)
        st_m, r_m = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": "Write a long essay about the ocean."}],
                "max_tokens": 8,
                "temperature": 0,
            },
        )
        assert st_m == 200
        assert r_m["usage"]["completion_tokens"] == 8, f"expected 8 tokens, got {r_m['usage']}"
        assert r_m["choices"][0]["finish_reason"] == "length", f"expected length, got {r_m['choices'][0]}"

        st_mt, r_mt = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "Reply concisely."},
                    {"role": "user", "content": "Remember the word: cobalt."},
                    {"role": "assistant", "content": "Understood."},
                    {"role": "user", "content": "What word did I ask you to remember?"},
                ],
                "max_tokens": 16,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert st_mt == 200 and "cobalt" in r_mt["choices"][0]["message"]["content"].lower(), (
            f"multi-turn recall failed: {r_mt}"
        )

        def short_req(n):
            return http_req(
                base,
                "POST",
                "/v1/chat/completions",
                body={
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"Say the number {n}."}],
                    "max_tokens": 8,
                    "temperature": 0,
                    "reasoning_effort": "none",
                },
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(short_req, 7)
            f2 = pool.submit(short_req, 9)
            s1, c_r1 = f1.result(timeout=60.0)
            s2, c_r2 = f2.result(timeout=60.0)
        assert s1 == 200 and s2 == 200, f"concurrent requests failed: {s1}, {s2}"
        assert c_r1["id"] != c_r2["id"]
        cut = check_replies_are_utf8(args.host, port, base)
        check_reasoning(args.host, port, base)
        check_quoted_turn_markers(base)
        print(
            f"      max_tokens=8, multi-turn recall, concurrent serialization, UTF-8 at {cut} cut characters,"
            " reasoning_content and quoted turn markers passed",
            flush=True,
        )

        # 9. Multi-turn prefix reuse (cache_n > 0 and exact match vs cold)
        print("[9/12] Testing multi-turn prefix reuse (live + prompt snapshot)...", flush=True)
        long_ctx = (
            "Project Alloy tracks thermal budgets across Apple Silicon GPU cores. "
            "Each scheduler tick measures DRAM bandwidth, shared L2 residency, and command queue latency. "
            "Module Alpha handles KV cache paging; Module Beta handles GDN recurrent state; "
            "Module Gamma runs speculative tree verification with DFlash2 proposals. "
        ) * 14
        turn1_msgs = [
            {"role": "user", "content": long_ctx + "\nAnswer in one word: which module handles KV cache paging?"}
        ]
        st_p1, r_p1 = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"model": model_id, "messages": turn1_msgs, "max_tokens": 32, "temperature": 0},
        )
        assert st_p1 == 200 and r_p1["timings"]["cache_n"] == 0, f"expected cold turn1: {r_p1['timings']}"
        a1 = r_p1["choices"][0]["message"]["content"]
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "And which module handles GDN recurrent state? Answer in one word."},
        ]
        st_p2, r_p2 = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"model": model_id, "messages": turn2_msgs, "max_tokens": 32, "temperature": 0},
        )
        assert st_p2 == 200, f"turn2 cached failed: {st_p2} {r_p2}"
        cache_hit = r_p2["timings"]["cache_n"]
        assert cache_hit > 300, f"expected cache_n > 300 on multi-turn follow-up, got {cache_hit}"
        # Test a second consecutive live turn (Turn 3) extending Turn 2.
        a2 = r_p2["choices"][0]["message"]["content"]
        turn3_msgs = turn2_msgs + [
            {"role": "assistant", "content": a2},
            {"role": "user", "content": "And which module runs speculative tree verification? Answer in one word."},
        ]
        st_p3, r_p3 = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"model": model_id, "messages": turn3_msgs, "max_tokens": 32, "temperature": 0},
        )
        assert st_p3 == 200 and r_p3["timings"]["cache_n"] > cache_hit, (
            f"expected turn3 cache_n > {cache_hit}, got {r_p3['timings']}"
        )
        c_p2_cached = r_p2["choices"][0]["message"]["content"]
        # Evict prefix cache with unrelated prompt, then run exact same turn2 cold.
        st_ev, r_ev = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": "Say hi."}],
                "max_tokens": 4,
                "temperature": 0,
            },
        )
        assert st_ev == 200 and r_ev["timings"]["cache_n"] == 0
        st_p2c, r_p2c = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"model": model_id, "messages": turn2_msgs, "max_tokens": 32, "temperature": 0},
        )
        assert st_p2c == 200 and r_p2c["timings"]["cache_n"] == 0
        c_p2_cold = r_p2c["choices"][0]["message"]["content"]
        c_p3 = r_p3["choices"][0]["message"]["content"]
        assert "beta" in c_p2_cached.lower() and "beta" in c_p2_cold.lower(), (
            f"prefix reuse semantic mismatch!\ncached={c_p2_cached!r}\ncold={c_p2_cold!r}"
        )
        assert c_p2_cached.strip().rstrip(".") == c_p2_cold.strip().rstrip("."), (
            f"prefix reuse text mismatch!\ncached={c_p2_cached!r}\ncold={c_p2_cold!r}"
        )
        assert "gamma" in c_p3.lower(), f"turn3 recall failed: {c_p3!r}"
        assert r_p2["timings"]["prompt_n"] < 40, f"expected only new turn prefilled, got {r_p2['timings']}"
        # Also verify liveValid hits when Turn A stops on max_tokens (finish_reason == "length").
        cut_msgs = [{"role": "user", "content": long_ctx + "\nExplain every module in detail."}]
        st_a, r_a = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"model": model_id, "messages": cut_msgs, "max_tokens": 16, "temperature": 0},
        )
        assert st_a == 200 and r_a["choices"][0]["finish_reason"] == "length", f"expected length cutoff: {r_a}"
        assert r_a["usage"]["completion_tokens"] == 16, f"expected 16 tokens, got {r_a['usage']}"
        a_cut = r_a["choices"][0]["message"]["content"]
        cut_turn2_msgs = cut_msgs + [
            {"role": "assistant", "content": a_cut},
            {"role": "user", "content": "Stop explaining and just say which module handles GDN state in one word."},
        ]
        st_b, r_b = http_req(
            base,
            "POST",
            "/v1/chat/completions",
            body={"model": model_id, "messages": cut_turn2_msgs, "max_tokens": 16, "temperature": 0},
        )
        assert st_b == 200, f"max_tokens turn2 failed: {st_b} {r_b}"
        min_live_cache = r_a["usage"]["prompt_tokens"] + 15
        assert r_b["timings"]["cache_n"] >= min_live_cache, (
            f"expected liveValid hit (>= {min_live_cache}) after max_tokens cutoff, got {r_b['timings']} "
            f"(turnA prompt={r_a['usage']['prompt_tokens']} comp={r_a['usage']['completion_tokens']})"
        )
        b_ans = r_b["choices"][0]["message"]["content"]
        print(
            f"      turn2 hit cache_n={cache_hit} prompt_n={r_p2['timings']['prompt_n']} "
            f"(ttft={r_p2['timings']['ttft_ms']:.1f}ms vs cold {r_p2c['timings']['ttft_ms']:.1f}ms), "
            f"turn3 hit cache_n={r_p3['timings']['cache_n']}, "
            f"max_tokens cut hit cache_n={r_b['timings']['cache_n']} (prompt={r_a['usage']['prompt_tokens']}+16), "
            f"answers {c_p2_cached!r}/{c_p3!r}/{b_ans!r}",
            flush=True,
        )

        # 10. One client cannot hold up the others
        print("[10/12] Testing clients that stop reading or leave...", flush=True)
        waited = check_stalled_reader(args.host, port, base)
        print(f"      stalled stream: next client answered in {waited:.2f}s, stream complete afterwards", flush=True)
        waits = check_abandoned_requests(args.host, port, base)
        print(f"      abandoned prompt: next client answered in {waits['prompt']}; reply: {waits['reply']}", flush=True)

        # 11. Clean SIGTERM shutdown
        print("[11/12] Testing clean SIGTERM shutdown...", flush=True)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=15.0)
        assert rc == 0, f"expected clean exit 0 on SIGTERM, got {rc}\nstderr:\n{proc.stderr.read()}"
        print("      Clean exit 0 on SIGTERM", flush=True)

        # 12. Failures inside a request
        print("[12/12] Testing GPU errors, a lack of threads and a second SIGTERM...", flush=True)
        commands = check_failures(cmd, args.host, port, base, args.ready_timeout)
        print(f"      two turns gave an error or the right text without each of {commands} GPU commands", flush=True)
        print("      only the request at hand failed, and the second signal stopped the server at once", flush=True)
        print("ALL SERVER TESTS PASSED")
        return 0
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    sys.exit(main())
