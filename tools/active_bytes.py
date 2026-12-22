# Sums the weight bytes one decode step reads, from a tools/gguf_dump.py listing.

import collections
import re
import sys

bpw = {
    0: 32,
    1: 16,
    8: 8.5,
    12: 4.5,
    13: 5.5,
    14: 6.5625,
    17: 2.3125,
    18: 3.0625,
    20: 4.5,
    21: 3.4375,
    22: 2.5,
    23: 4.25,
    30: 16,
}
tot = 0
act = 0
cat = collections.Counter()
catall = collections.Counter()
for line in open(sys.argv[1]):
    if not line.startswith("T "):
        continue
    m = re.match(r"T (\S+) \(([^)]*)\) (\d+) (\d+)", line)
    name = m[1]
    dims = [int(x) for x in m[2].split(",") if x.strip()]
    ty = int(m[3])
    n = 1
    for d in dims:
        n *= d
    b = n * bpw[ty] / 8
    tot += b
    if name.startswith("blk.40."):
        k = "mtp"
        a = b * (8 / 256 if "_exps" in name else 1)
    elif "_exps" in name:
        k = "experts(8/256)"
        a = b * 8 / 256
    elif name == "token_embd.weight":
        k = "embd row"
        a = 2048 * 2
    elif name.startswith("per_layer"):
        k = "ple rows"
        a = 16 * 128 * 4.5 / 8 * 40 / 40
    elif name == "output.weight":
        k = "lm head"
        a = b
    else:
        k = "dense " + re.sub(r"blk\.\d+\.", "", name).split(".")[0]
        a = b
    catall[k] += b
    cat[k] += a
    act += a if k != "mtp" else 0
print("total GB", tot / 1e9, "active MB/token (no mtp)", act / 1e6)
for k, v in sorted(cat.items(), key=lambda x: -x[1]):
    print(f"{k:40s} active {v / 1e6:8.1f} MB   stored {catall[k] / 1e6:9.1f} MB")
