# Replays speculative decoding cycles offline from `gorilla-alloy ref-target-dump` and
# `gorilla-alloy ref-draft-dump` files: a selector chain and a best-first tree of the
# draft's lattice, at several row budgets, walked by the target's greedy tokens.
# python3 -I tools/spec_replay.py TARGET_DUMP DRAFT_DUMP [ROWS ...]
# With --emit-trees OUT POLICY CYCLES (POLICY "chain" or a row budget) it also
# writes the first CYCLES cycles' verify rows for `gorilla-alloy ref-tree-routes`.
import math
import struct
import sys

P, C, CHILDREN = 7, 16, 4
# Splash's prior calibration of a draft step's chance (VerifyBudget::kPrior).
SLOPE, INTERCEPTS = 0.7, (0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45)


def read_target(path):
    with open(path, "rb") as f:
        magic, prompt, total = struct.unpack("<3I", f.read(12))
        assert magic in (0x44543451, 0x45543451)
        tokens = struct.unpack(f"<{total}I", f.read(4 * total))
    return prompt, list(tokens)


def read_lattices(path):
    lattices = {}
    with open(path, "rb") as f:
        magic, _, _ = struct.unpack("<3I", f.read(12))
        assert magic == 0x4C443451
        size = 4 * (1 + 2 * P * C + P * C * C)
        while chunk := f.read(size):
            if len(chunk) < size:
                break
            values = struct.unpack(f"<I{P * C}I{P * C}f{P * C * C}f", chunk)
            anchor, rest = values[0], values[1:]
            ids = [list(rest[p * C : (p + 1) * C]) for p in range(P)]
            logits = [list(rest[P * C + p * C : P * C + (p + 1) * C]) for p in range(P)]
            e = rest[2 * P * C :]
            edges = [[list(e[(p * C + i) * C : (p * C + i + 1) * C]) for i in range(C)] for p in range(P)]
            lattices[anchor] = (ids, logits, edges)
    return lattices


def probabilities(logits, edges, p, pred):
    scores = [logits[p][c] + edges[p][pred][c] for c in range(C)]
    top = max(scores)
    weights = [math.exp(s - top) for s in scores]
    mass = sum(weights)
    return scores, [w / mass for w in weights]


def chance(q, p):
    q = min(max(q, 1e-6), 1 - 1e-6)
    return 1 / (1 + math.exp(-(SLOPE * math.log(q / (1 - q)) + INTERCEPTS[p])))


def chain(lattice, anchor_token):
    ids, logits, edges = lattice
    out, pred = [], 0
    for p in range(P):
        scores, _ = probabilities(logits, edges, p, pred)
        best = max(range(C), key=lambda c: (scores[c], -c))
        out.append(ids[p][best])
        pred = best
    return out


def tree(lattice, budget):
    """Rows of a best-first tree: (parent row, token, depth), the anchor row 0."""
    ids, logits, edges = lattice
    rows = [(-1, None, 0, 0, 1.0)]  # parent, token, depth, candidate index, estimate
    entries = []

    def expand(row):
        _, _, depth, index, estimate = rows[row]
        if depth >= P:
            return
        scores, q = probabilities(logits, edges, depth, index if depth else 0)
        order = sorted(range(C), key=lambda c: (-scores[c], c))[:CHILDREN]
        left, previous = 1.0, 1.0
        for c in order:
            own = min(chance(q[c], depth), left, previous)
            left -= own
            previous = own
            entries.append((estimate * own, row, c, depth + 1))

    expand(0)
    while len(rows) < budget + 1 and entries:
        at = max(range(len(entries)), key=lambda i: (entries[i][0], -i))
        score, parent, c, depth = entries.pop(at)
        rows.append((parent, ids[depth - 1][c], depth, c, score))
        expand(len(rows) - 1)
    return rows


def accepted_in_tree(rows, truth):
    row, accepted = 0, 0
    while accepted < len(truth):
        child = next(
            (r for r, (parent, token, *_rest) in enumerate(rows) if parent == row and token == truth[accepted]), None
        )
        if child is None:
            break
        row, accepted = child, accepted + 1
    return accepted


def lookup(history, longest=64, shortest=3, depth=15):
    """Splash's lookup chain: the tokens after the latest earlier occurrence of
    the longest suffix of `history` (3 to 64 tokens)."""
    end = len(history)
    for length in range(min(longest, end - 1), shortest - 1, -1):
        suffix = history[end - length :]
        for start in range(end - length - 1, -1, -1):
            if history[start : start + length] == suffix:
                return history[start + length : start + length + depth]
    return []


def matched(proposal, truth):
    n = 0
    while n < len(proposal) and n < len(truth) and proposal[n] == truth[n]:
        n += 1
    return n


def replay(prompt, tokens, lattices, propose):
    anchor, cycles, accepted_total, drafted_total = prompt, 0, 0, 0
    while anchor + 1 < len(tokens) and anchor in lattices:
        truth = tokens[anchor + 1 : anchor + 16]
        accepted, drafted = propose(lattices[anchor], truth, tokens[: anchor + 1])
        cycles += 1
        accepted_total += accepted
        drafted_total += drafted
        anchor += accepted + 1
    return cycles, accepted_total, drafted_total


def verify_rows(lattice, anchor_token, policy):
    """(token, parent row) of each verify row, the anchor first."""
    if policy == "chain":
        drafted = chain(lattice, None)
        return [(anchor_token, -1)] + [(t, r) for r, t in enumerate(drafted)]
    rows = tree(lattice, int(policy))
    return [(anchor_token if r == 0 else token, parent) for r, (parent, token, *_rest) in enumerate(rows)]


def emit_trees(path, prompt, tokens, lattices, policy, count):
    """Q4TR: count, then per cycle anchor, accepted, rows, tokens[rows], parents[rows] (i32)."""
    cycles, anchor = [], prompt
    while anchor + 1 < len(tokens) and anchor in lattices and len(cycles) < count:
        rows = verify_rows(lattices[anchor], tokens[anchor], policy)
        truth = tokens[anchor + 1 : anchor + 16]
        row, accepted = 0, 0
        while accepted < len(truth):
            child = next((r for r, (t, parent) in enumerate(rows) if parent == row and t == truth[accepted]), None)
            if child is None:
                break
            row, accepted = child, accepted + 1
        cycles.append((anchor, accepted, rows))
        anchor += accepted + 1
    with open(path, "wb") as f:
        f.write(struct.pack("<2I", 0x52543451, len(cycles)))
        for anchor, accepted, rows in cycles:
            f.write(struct.pack("<3I", anchor, accepted, len(rows)))
            f.write(struct.pack(f"<{len(rows)}I", *(t for t, _ in rows)))
            f.write(struct.pack(f"<{len(rows)}i", *(p for _, p in rows)))
    print(f"wrote {len(cycles)} cycles of {policy} rows to {path}")


def main():
    args = sys.argv[1:]
    emit = None
    if "--emit-trees" in args:
        at = args.index("--emit-trees")
        emit, args = args[at + 1 : at + 4], args[:at] + args[at + 4 :]
    prompt, tokens = read_target(args[0])
    lattices = read_lattices(args[1])
    if emit:
        emit_trees(emit[0], prompt, tokens, lattices, emit[1], int(emit[2]))
        return
    budgets = [int(b) for b in args[2:]] or [7, 9, 10, 12, 15]
    generated = len(tokens) - prompt
    print(f"{generated} generated tokens, {len(lattices)} anchors")

    def by_chain(lattice, truth, history):
        return matched(chain(lattice, None), truth), P

    def by_tree(budget, with_lookup):
        def policy(lattice, truth, history):
            accepted = accepted_in_tree(tree(lattice, budget), truth[:P])
            if with_lookup:
                accepted = max(accepted, matched(lookup(history), truth))
            return accepted, budget

        return policy

    policies = [("chain of 7", by_chain)]
    for b in budgets:
        policies.append((f"tree of {b} rows", by_tree(b, False)))
        policies.append(("  or lookup", by_tree(b, True)))
    for name, policy in policies:
        cycles, accepted, drafted = replay(prompt, tokens, lattices, policy)
        print(
            f"{name:18s} cycles {cycles:4d}  accepted/cycle {accepted / cycles:5.2f}  "
            f"tokens/cycle {(accepted + cycles) / cycles:5.2f}  drafted/cycle {drafted / cycles:5.1f}"
        )

    # How often the lookup chain proposes anything, and beats a 10-row tree, per anchor.
    proposes = beats = 0
    for anchor in sorted(lattices):
        if anchor + 1 >= len(tokens):
            break
        proposal = lookup(tokens[: anchor + 1])
        truth = tokens[anchor + 1 : anchor + 16]
        proposes += bool(proposal)
        beats += matched(proposal, truth) > accepted_in_tree(tree(lattices[anchor], 10), truth[:P])
    print(f"lookup proposes at {proposes} of {len(lattices)} anchors, beats a 10-row tree at {beats}")


if __name__ == "__main__":
    main()
