# Bytes and multiply-accumulates of one target step at R rows, from a
# tools/gguf_dump.py listing, against the measured bandwidth and matrix-unit
# peak. The matrix kernels pad a dense matmul's rows to 8 or 16 columns and
# each routed expert's slots to 8 (16 above 8 slots).
# python3 tools/step_floor.py DUMP ROWS DISTINCT_EXPERTS_A_LAYER [GB/s] [TMAC/s]

import re
import sys

BITS = {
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
    22: 2.5625,
    23: 4.25,
    30: 16,
}

dump, rows, distinct = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
gbps = float(sys.argv[4]) if len(sys.argv) > 4 else 273.5
tmacs = float(sys.argv[5]) if len(sys.argv) > 5 else 3.16

dense_bytes = dense_macs = expert_bytes = expert_macs = 0.0
for line in open(dump):
    m = re.match(r"T (\S+) \(([^)]*)\) (\d+) (\d+)", line)
    if not m:
        continue
    name, dims, kind = m[1], [int(x) for x in m[2].split(",") if x.strip()], int(m[3])
    if len(dims) < 2 or not name.startswith(("blk.", "output.")) or name.startswith("blk.40."):
        continue  # norms, embeddings looked up by row, and the unused next-token block
    if "conv1d" in name:
        continue
    k, n = dims[0], dims[1]
    if len(dims) == 3:  # routed experts: per expert
        expert_bytes += k * n * BITS[kind] / 8 * distinct
        expert_macs += k * n * 8  # a row's 8 experts
        continue
    dense_bytes += k * n * BITS[kind] / 8
    dense_macs += k * n

pad = 8 if rows <= 8 else 16
slots = rows * 8 / distinct
expert_cols = 8 if slots <= 8 else 16
expert_padded = expert_macs / 8 * distinct * expert_cols  # every distinct expert at full tile width
byte_ms = (dense_bytes + expert_bytes) / gbps / 1e6
print(f"rows {rows}, {distinct:.1f} distinct experts a layer, {slots:.2f} slots an expert")
print(f"bytes: dense {dense_bytes / 1e6:.0f} MB, experts {expert_bytes / 1e6:.0f} MB, {byte_ms:.2f} ms at {gbps} GB/s")
useful = (dense_macs + expert_macs) * rows
print(
    f"useful MACs: dense {dense_macs * rows / 1e9:.2f} G, experts {expert_macs * rows / 1e9:.2f} G; "
    f"{useful / 3.95e12 * 1e3:.2f} ms at the 3.95 TMAC/s FMA peak"
)
mma_dense = dense_macs * pad / 1e9
print(
    f"matrix-unit MACs (padded): dense {mma_dense:.2f} G ({pad} columns), "
    f"experts {expert_padded / 1e9:.2f} G; {(mma_dense * 1e9 + expert_padded) / tmacs / 1e9:.2f} ms at {tmacs} TMAC/s"
)
