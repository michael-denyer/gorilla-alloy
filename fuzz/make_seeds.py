"""Write the seed inputs that the fuzz targets start from.

    python3 fuzz/make_seeds.py build/fuzz/seeds

Each target gets a folder of small, valid inputs, so that fuzzing starts past the magic numbers and
the length fields instead of having to guess them.
"""

import json
import struct
import sys
from collections.abc import Sequence
from pathlib import Path

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALARS = {
    U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f",
    BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d",
}  # fmt: skip


def string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def scalar(kind: int, value: object) -> bytes:
    return string(str(value)) if kind == STRING else struct.pack(SCALARS[kind], value)


def pair(key: str, kind: int, value: object) -> bytes:
    return string(key) + struct.pack("<I", kind) + scalar(kind, value)


def array(key: str, kind: int, values: list) -> bytes:
    head = struct.pack("<IIQ", ARRAY, kind, len(values))
    return string(key) + head + b"".join(scalar(kind, value) for value in values)


def gguf(pairs: list[bytes], tensors: Sequence[tuple] = (), alignment: int = 32) -> bytes:
    """Build a GGUF file from encoded pairs and (name, dims, type, data bytes) tensors."""
    infos, offset = b"", 0
    for name, dims, kind, size in tensors:
        infos += string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
        offset += -(-size // alignment) * alignment
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + b"".join(pairs) + infos
    if tensors:
        header += bytes(-len(header) % alignment)
    return header + bytes(offset)


def safetensors(tensors: dict[str, tuple[str, list[int], int]], **extra: object) -> bytes:
    """Build a .safetensors file from name: (dtype, shape, data bytes)."""
    header, offset = dict(extra), 0
    for name, (dtype, shape, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + bytes(offset)


def vocabulary(tokens: list[str], merges: list[str], types: list[int], text: str) -> bytes:
    """Lay an input out as fuzz_vocabulary.cpp draws it: strings from the front, numbers from the end."""
    strings = "".join(f"{s}\\ " for s in [*tokens, *merges])
    numbers = [len(tokens), len(merges), len(types), *(kind - 1 for kind in types)]
    return (strings + text).encode() + bytes(reversed(numbers))


SEEDS = {
    "fuzz_gguf": {
        "empty": gguf([]),
        "scalars": gguf([pair(f"k{kind}", kind, 1) for kind in SCALARS] + [pair("s", STRING, "v")]),
        "arrays": gguf([array(f"a{kind}", kind, [0, 1]) for kind in SCALARS]),
        # One tensor for each block size, and the 3-D shape that the experts use.
        "tensors": gguf(
            [pair("general.alignment", U32, 64)],
            [
                ("f32", [3], 0, 12),
                ("bf16", [4, 2], 30, 16),
                ("q8_0", [32, 1], 8, 34),
                ("q5_k", [256, 1, 2], 13, 352),
            ],
            alignment=64,
        ),
        "split": gguf([pair("split.count", U16, 2)], [("f16", [2], 1, 4)]),
        "strings": gguf([array("tokenizer.ggml.tokens", STRING, ["a", "", "Ġ"])]),
    },
    "fuzz_safetensors": {
        "empty": safetensors({}),
        "tensors": safetensors({"w": ("BF16", [2, 3], 12), "bias": ("F32", [1], 4)}),
        "metadata": safetensors(
            {"w": ("BF16", [1], 2)},
            __metadata__={"format": "pt", "note": 'a "quoted" \\ word', "list": [1, [], {"k": None}]},
        ),
    },
    "fuzz_tokenizer": {
        "words": b"Hello, the llama's hat isn't 1234 years old.\n\n  Indented\ttext \r\n",
        "chat": b"<|im_start|>user\nthe 2 + 2 = 4\n<|im_end|><|im <b>",
        "unicode": "日本語テスト 🚀 naïve e\u0301 \u00a0\u2003x".encode(),
        "invalid": b"\xff\xfe \xc3( \xe6\x97 \xf0\x9f\x9a",
    },
    "fuzz_vocabulary": {
        "merge": vocabulary(["a", "b", "ab", "Ġ"], ["a b"], [1, 1, 1, 1], "ab a"),
        "special": vocabulary(["a", "<x>", "<", ""], [], [1, 3, 1, 1], "a<x>a<a"),
    },
    "fuzz_server": {
        "chat": json.dumps(
            {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [{"type": "text", "text": "2 + 2 = ?"}]},
                    {"role": "assistant", "reasoning_content": "add", "content": "4"},
                ],
                "max_tokens": 16,
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.9,
                "min_p": 0.05,
                "seed": 42,
                "stream": True,
                "stop": ["\n", "<|im_end|>"],
                "reasoning_effort": "medium",
            }
        ).encode(),
        "chunked": b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
        "http": b"POST /v1/chat/completions?foo=1 HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked",
        "utf8": "日本語テスト 🚀 ".encode() + b"\xff\xc0\xaf\xed\xa0\x80\xf0\x9f\x9a",
    },
    "fuzz_draft_config": {
        "specforge": json.dumps(
            {
                "head_dim": 128,
                "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077},
            }
        ).encode(),
        "speculators": json.dumps(
            {
                "transformer_layer_config": {"head_dim": 256},
                "aux_hidden_state_layer_ids": [0, 3, 28, 35, 39],
                "mask_token_id": 248044,
                "sliding_window_non_causal": True,
            }
        ).encode(),
    },
    "fuzz_chat": {
        "basic": json.dumps(
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 16,
                "stop": ["END"],
            }
        ).encode(),
        "multipart": json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                    {"role": "assistant", "reasoning_content": "ok", "content": "Hello"},
                ],
                "temperature": 0.7,
                "top_p": 0.95,
                "chat_template_kwargs": {"enable_thinking": True},
            }
        ).encode(),
    },
}


def main() -> None:
    root = Path(sys.argv[1])
    for target, seeds in SEEDS.items():
        (root / target).mkdir(parents=True, exist_ok=True)
        for name, data in seeds.items():
            (root / target / name).write_bytes(data)


if __name__ == "__main__":
    main()
