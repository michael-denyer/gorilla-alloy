"""Bench score (median over rounds of the mean of per-prompt decode_tps) against pooled rates.

python3 tools/score_vs_pooled.py JSONL...
"""

import json
import statistics
import sys


def load(path):
    """Return a bench JSONL file's rows, and the same rows grouped by round."""
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rounds = {}
    for r in rows:
        rounds.setdefault(r["round"], []).append(r)
    return rows, rounds


for path in sys.argv[1:]:
    rows, rounds = load(path)
    score = statistics.median(statistics.mean(x["decode_tps"] for x in rs) for rs in rounds.values())
    tokens = sum(r["decode_tps"] * r["decode_s"] for r in rows)
    cycles = sum(r["cycles"] for r in rows)
    decode_s = sum(r["decode_s"] for r in rows)
    draft_s = sum(r["draft_s"] for r in rows)
    verify_s = sum(r["verify_s"] for r in rows)
    tpc = tokens / cycles
    cyc_ms = 1e3 * (draft_s + verify_s) / cycles
    print(
        f"{path.split('/')[-1]}: score {score:.1f} tok/s; pooled {tokens / decode_s:.1f} tok/s; "
        f"tokens a cycle {tpc:.2f}; draft {1e3 * draft_s / cycles:.2f} + verify {1e3 * verify_s / cycles:.2f} ms a cycle; "
        f"tokens a cycle / (draft + verify) = {tpc / cyc_ms * 1e3:.1f} tok/s; score / that = {score / (tpc / cyc_ms * 1e3):.3f}"
    )

# The tokens a cycle the score sees: each round's mean over prompts of tokens / cycles, median over rounds,
# and each prompt's own ms a cycle.
for path in sys.argv[1:]:
    rows, rounds = load(path)
    mean_tpc = statistics.median(
        statistics.mean(x["decode_tps"] * x["decode_s"] / x["cycles"] for x in rs) for rs in rounds.values()
    )
    cyc = [1e3 * (x["draft_s"] + x["verify_s"]) / x["cycles"] for x in rows]
    print(
        f"{path.split('/')[-1]}: per-prompt-mean tokens a cycle {mean_tpc:.2f}; ms a cycle by prompt "
        f"{min(cyc):.1f}-{max(cyc):.1f}; 300 tok/s on the score needs {1e3 * mean_tpc / 300:.2f} ms a cycle"
    )
