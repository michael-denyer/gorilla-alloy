# Distinct routed experts per layer over windows of w consecutive generated
# positions, from a "Q4TE" `gorilla-alloy ref-target-dump` file: the experts a verify of
# w chain rows reads, and their bytes at 1.17 MB an expert's gate, up and down.
# python3 -I tools/expert_union.py TARGET_DUMP [MAX_WINDOW]
import statistics
import struct
import sys

LAYERS, ROUTED, EXPERT_MB = 40, 8, 1.17


def main():
    with open(sys.argv[1], "rb") as f:
        magic, prompt, total = struct.unpack("<3I", f.read(12))
        if magic != 0x45543451:
            sys.exit("not a target dump with routes (Q4TE)")
        f.seek(12 + 4 * total + 4 * (total - 1) * 5 * 2048)
        raw = f.read((total - 1) * LAYERS * ROUTED)
    routes = [
        [set(raw[(i * LAYERS + layer) * ROUTED : (i * LAYERS + layer + 1) * ROUTED]) for layer in range(LAYERS)]
        for i in range(total - 1)
    ]
    generated = range(prompt, total - 1)
    for w in range(1, int(sys.argv[2]) + 1 if len(sys.argv) > 2 else 17):
        unions = []
        for start in generated:
            if start + w > total - 1:
                break
            unions.append(
                statistics.fmean(
                    len(set().union(*(routes[i][layer] for i in range(start, start + w)))) for layer in range(LAYERS)
                )
            )
        if not unions:
            break
        mean = statistics.fmean(unions)
        print(
            f"window {w:2d}: {mean:6.1f} experts a layer (range {min(unions):.1f}-{max(unions):.1f}), "
            f"{mean * LAYERS * EXPERT_MB:7.0f} MB, {len(unions)} windows"
        )


if __name__ == "__main__":
    main()
