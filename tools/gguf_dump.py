import collections
import struct
import sys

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
        if n > 64:
            # skip
            vals = [rv(f, et) for _ in range(n)]
            return ("ARR", et, n, vals[:5])
        return [rv(f, et) for _ in range(n)]
    return rd(f, T[t])[0]


for p in sys.argv[1:]:
    f = open(p, "rb")
    magic = f.read(4)
    ver, nt, nkv = rd(f, "IQQ")
    print(p, magic, ver, nt, nkv)
    for _ in range(nkv):
        k = rs(f)
        (t,) = rd(f, "I")
        v = rv(f, t)
        print("KV", k, repr(v)[:300])
    tc = collections.Counter()
    for _ in range(nt):
        name = rs(f)
        (nd,) = rd(f, "I")
        dims = rd(f, "Q" * nd)
        (ty, off) = rd(f, "IQ")
        print("T", name, dims, ty, off)
