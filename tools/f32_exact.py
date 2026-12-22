# Counts the F32 values of each tensor role that bf16 cannot hold exactly.
# uv run --no-project --with numpy python -I tools/f32_exact.py 'MODEL-0000*-of-00002.gguf'
import collections
import glob
import struct
import sys

import numpy as np

T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    s = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(s))


def rs(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def rv(f, t):
    if t == 8:
        return rs(f)
    if t == 9:
        (et, n) = rd(f, "IQ")
        return [rv(f, et) for _ in range(n)]
    return rd(f, T[t])[0]


stats = collections.defaultdict(lambda: [0, 0, 0])
for p in sorted(glob.glob(sys.argv[1])):
    f = open(p, "rb")
    f.read(4)
    ver, nt, nkv = rd(f, "IQQ")
    align = 32
    for _ in range(nkv):
        k = rs(f)
        (t,) = rd(f, "I")
        v = rv(f, t)
        if k == "general.alignment":
            align = v
    tensors = []
    for _ in range(nt):
        name = rs(f)
        (nd,) = rd(f, "I")
        dims = rd(f, "Q" * nd)
        (ty, off) = rd(f, "IQ")
        tensors.append((name, dims, ty, off))
    base = (f.tell() + align - 1) // align * align
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    for name, dims, ty, off in tensors:
        if ty != 0:
            continue
        n = int(np.prod(dims))
        a = mm[base + off : base + off + 4 * n].view(np.uint32)
        key = name.split(".", 2)[-1] if name.startswith("blk.") else name
        s = stats[key]
        s[0] += n
        s[1] += int(np.count_nonzero(a & 0xFFFF))
        s[2] += 4 * n
for k, (n, inexact, b) in sorted(stats.items(), key=lambda x: -x[1][2]):
    print(f"{k:36s} {b / 1e6:9.1f} MB  values {n:>11d}  not bf16-exact {inexact:>11d}")
