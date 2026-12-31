#!/usr/bin/env python3
"""Checks how gorilla-alloy takes its arguments, without the model: python3 tools/cli_test.py [PROGRAM]"""

import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time

PROGRAM = sys.argv[1] if len(sys.argv) > 1 else "build/gorilla-alloy"
HOME = {"HOME": "/nowhere"}
MODEL = "/models--oracomputing--Qwen4-35B-A3B-Ora-GGUF/"

# arguments, environment, what the error must say
CASES = [
    ("bench --rounds", HOME, "missing value for --rounds"),
    ("bench --rounds five", HOME, "--rounds: not a valid number: five"),
    ("bench --nonce-seed", HOME, "missing value for --nonce-seed"),
    ("bench --nonce-seed abc", HOME, "--nonce-seed: not a valid number: abc"),
    ("bench --nonce-seed -1", HOME, "--nonce-seed: not a valid number: -1"),
    ("bench --nonce-seed 18446744073709551616", HOME, "--nonce-seed: not a valid number"),
    ("bench --nonce-seed 18446744073709551615", HOME, "cannot open /nowhere/"),
    ("bench --rows -1", HOME, "--rows: not a valid number: -1"),
    ("bench --adaptive-rows yes", HOME, "--adaptive-rows: not 0 or 1: yes"),
    ("bench --temperature 0.7x", HOME, "--temperature: not a valid number: 0.7x"),
    ("bench --row-cost nan", HOME, "--row-cost: not a valid number: nan"),
    ("bench --r16-cost -1", HOME, "--r16-cost: must not be negative: -1"),
    ("bench --min-rows 16", HOME, "--min-rows must be at most 15"),
    ("bench --min-rows 4294967295", HOME, "--min-rows must be at most 15"),
    ("bench --base-cost -1", HOME, "--base-cost: must not be negative: -1"),
    ("bench --speed 1", HOME, "unknown flag --speed"),
    ("bandwidth nan", HOME, "GiB: not a valid number: nan"),
    ("bandwidth 0", HOME, "GiB: must be above 0"),
    ("ref-greedy hi -1", HOME, "N: not a valid number: -1"),
    ("tokenize -- --model", HOME, f"cannot open /nowhere/.cache/huggingface/hub{MODEL}"),
    ("greedy hi 64k", HOME, "N: not a valid number: 64k"),
    ("greedy Why is the sky blue", HOME, "unexpected argument the (put the prompt in quotes)"),
    ("spec hi 64 7 15 2", HOME, "unexpected argument 2 (put the prompt in quotes)"),
    ("serve --port 80a80", HOME, "--port: not a valid number: 80a80"),
    ("serve --port 0", HOME, "--port must be 1 to 65535"),
    ("serve --port 65536", HOME, "--port: not a valid number: 65536"),
    ("tokenize hi --max-context 32k", HOME, "--max-context: not a valid number: 32k"),
    ("tokenize hi --max-context 0", HOME, "--max-context must be above 0"),
    ("greedy hi", {**HOME, "GORILLA_ALLOY_MAX_CONTEXT": "128k"}, "GORILLA_ALLOY_MAX_CONTEXT: not a valid number: 128k"),
    ("spec hi", {**HOME, "Q4E_MAX_CONTEXT": "131,072"}, "Q4E_MAX_CONTEXT: not a valid number: 131,072"),
    ("serve", {**HOME, "GORILLA_ALLOY_MAX_CONTEXT": "4295032832"}, "GORILLA_ALLOY_MAX_CONTEXT: not a valid number"),
    ("bench", {**HOME, "GORILLA_ALLOY_MAX_CONTEXT": "0", "Q4E_MAX_CONTEXT": "auto"}, "Q4E_MAX_CONTEXT: not a valid"),
    ("greedy hi", {**HOME, "GORILLA_ALLOY_MAX_CONTEXT": "", "Q4E_MAX_CONTEXT": ""}, "cannot open /nowhere/"),
    # A bad value is not read when a setting that comes before it counts.
    ("greedy hi", {**HOME, "GORILLA_ALLOY_MAX_CONTEXT": "4096", "Q4E_MAX_CONTEXT": "auto"}, "cannot open /nowhere/"),
    ("greedy hi --max-context 4096", {**HOME, "GORILLA_ALLOY_MAX_CONTEXT": "128k"}, "cannot open /nowhere/"),
    ("tokenize hi --model /nowhere/a.gguf", HOME, "cannot open /nowhere/a.gguf"),
    ("tokenize hello world", HOME, "unexpected argument world (put the prompt in quotes)"),
    ("tokenize hi --model=/nowhere/a.gguf", HOME, "unexpected argument --model=/nowhere/a.gguf"),
    ("tokenize hi", {}, "HOME is not set, so name the model files with --model and --draft"),
    ("tokenize hi", HOME, f"cannot open /nowhere/.cache/huggingface/hub{MODEL}"),
    ("tokenize hi", {**HOME, "HF_HOME": "/hf"}, f"cannot open /hf/hub{MODEL}"),
    ("tokenize hi", {"HF_HOME": "/hf", "HF_HUB_CACHE": "/hub"}, f"cannot open /hub{MODEL}"),
]


def quickstart() -> list[str]:
    """The arguments of each command that the DMG's app shows."""
    with open(os.path.join(os.path.dirname(__file__), "../packaging/build-dmg.sh")) as script:
        shown = re.findall(r'^echo "  gorilla-alloy (.+)"$', script.read(), re.MULTILINE)
    if not shown:
        sys.exit("cli_test.py finds no command in packaging/build-dmg.sh")
    return [arguments.replace('\\"', '"') for arguments in shown]


def unlisted() -> list[str]:
    """The commands and flags that src/main.mm takes and --help leaves out, apart from second names such as -h."""
    with open(os.path.join(os.path.dirname(__file__), "../src/main.mm")) as source:
        taken = re.findall(r'if \((cmd|flag) == "([a-z-]+)"', source.read())
    if not taken:
        sys.exit("cli_test.py finds no command in src/main.mm")
    shown = subprocess.run([PROGRAM, "--help"], capture_output=True, text=True, timeout=5, check=True).stderr
    return [name for kind, name in taken if (f"gorilla-alloy {name} " if kind == "cmd" else f"{name} ") not in shown]


def preflight() -> str:
    """What serve answers when a browser asks whether a page of an allowed origin may send a request.

    The model is a pipe that nobody writes to, so the server stays at loading it.
    """
    with tempfile.TemporaryDirectory() as folder, socket.create_server(("127.0.0.1", 0)) as free:
        model, port = os.path.join(folder, "model.gguf"), free.getsockname()[1]
        os.mkfifo(model)
        free.close()
        command = [os.path.abspath(PROGRAM), "--model", model, "--draft", model]
        command += ["serve", "--port", str(port), "--cors-origin", "http://localhost:3000"]
        server = subprocess.Popen(command, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
                        client.sendall(
                            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://localhost:3000\r\n\r\n"
                        )
                        return client.recv(4096).decode()
                except ConnectionRefusedError:
                    time.sleep(0.1)
            return "no server"
        finally:
            server.kill()
            server.wait()


def main() -> int:
    failed = 0
    # Each gets past its arguments, to a model that is missing or a port that is in use.
    accepted = [(arguments, HOME, ": cannot ") for arguments in quickstart()]
    for arguments, env, expected in CASES + accepted:
        command = [os.path.abspath(PROGRAM), *shlex.split(arguments)]
        try:
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=5, check=False)
            outcome = f"exit {result.returncode}: {result.stderr.strip()}"
            ok = result.returncode == 1 and expected in result.stderr
        except subprocess.TimeoutExpired:
            outcome, ok = "still running after 5 s", False
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {' '.join(f'{k}={v}' for k, v in env.items())} {arguments}: {outcome}")
    # Pages that use OpenAI's library send headers of its own. * lets them in, but does not cover Authorization.
    headers = re.findall(r"Access-Control-Allow-Headers: (.*)\r", preflight())
    ok = headers == ["*, Authorization"]
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'} headers a web page may send: {headers}")
    missing = unlisted()
    print(f"{'FAIL' if missing else 'PASS'} --help leaves out: {', '.join(missing) or 'nothing'}")
    return 1 if failed or missing else 0


if __name__ == "__main__":
    sys.exit(main())
