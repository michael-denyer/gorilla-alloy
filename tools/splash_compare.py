# Compares the engine's greedy output with a splash server's, token for token,
# on the bench's short prompts (thinking off, temperature 0).
#
#   python3 tools/splash_compare.py fetch URL PROMPTS OUT_JSON [MAX_TOKENS]
#       asks the server at URL for each short prompt, one at a time, each with
#       a cache_salt of its own, and saves the text and token counts;
#   python3 tools/splash_compare.py compare PROGRAM SPLASH_JSON PROMPTS OUT_JSON [MAX_TOKENS]
#       runs `PROGRAM greedy` on each prompt, tokenizes splash's text with
#       `PROGRAM tokenize`, and reports where the two first differ and the
#       engine's top-two logit margin there.

import json
import subprocess
import sys
import urllib.request


def short_prompts(path):
    with open(path) as f:
        return json.load(f)["short"]


def fetch(url, prompts_path, out_path, max_tokens):
    model = json.load(urllib.request.urlopen(f"{url}/v1/models"))["data"][0]["id"]
    rows = []
    for i, p in enumerate(short_prompts(prompts_path)):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": p["text"]}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning_effort": "none",
            "cache_salt": f"gorilla-alloy-compare-{i}",
        }
        req = urllib.request.Request(
            f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        data = json.load(urllib.request.urlopen(req, timeout=600))
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        rows.append(
            {
                "category": p["category"],
                "content": choice["message"].get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
        )
        print(p["category"], usage.get("prompt_tokens"), usage.get("completion_tokens"), choice.get("finish_reason"))
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)


def line_values(stderr, key):
    for line in stderr.splitlines():
        if line.startswith(key + " ") or line == key:
            return line.split()[1:]
    raise ValueError(f'no "{key}" line')


def compare(program, splash_path, prompts_path, out_path, max_tokens):
    with open(splash_path) as f:
        splash = json.load(f)
    report = []
    for p, s in zip(short_prompts(prompts_path), splash):
        run = subprocess.run(
            [program, "greedy", p["text"], str(max_tokens)], capture_output=True, text=True, check=True
        )
        ids = [int(x) for x in line_values(run.stderr, "ids")]
        margins = [float(x) for x in line_values(run.stderr, "margins")]
        prompt_tokens = None
        for line in run.stderr.splitlines():
            if line.startswith("prompt ") and " tokens, TTFT" in line:
                prompt_tokens = int(line.split()[1])
        theirs = [
            int(x)
            for x in subprocess.run(
                [program, "tokenize", s["content"]], capture_output=True, text=True, check=True
            ).stdout.split()
        ]
        n = min(len(ids), len(theirs))
        first = next((i for i in range(n) if ids[i] != theirs[i]), None)
        same_text = run.stdout.rstrip("\n") == s["content"]
        row = {
            "category": p["category"],
            "prompt_tokens": [prompt_tokens, s["prompt_tokens"]],
            "tokens": [len(ids), len(theirs)],
            "first_difference": first,
            "same_text": same_text,
        }
        if first is not None:
            row["margin_there"] = margins[first]
            row["smallest_margin_before"] = min(margins[:first]) if first else None
            row["engine_next"] = ids[first : first + 4]
            row["splash_next"] = theirs[first : first + 4]
        report.append(row)
        print(json.dumps(row))
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 128)
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 128)
