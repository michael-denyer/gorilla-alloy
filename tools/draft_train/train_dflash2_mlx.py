#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.22", "numpy>=1.26"]
# ///
"""Fine-tune DFlash2 on target-captured GDEX or q4kd-v1 datasets using Apple MLX.

Implements the DFlash2 architecture from src/draft_ref.cpp and src/draft.mm
(5 layers, NeoX RoPE theta=1e7, dynamic 2-tap group-16 attention/MLP conv with
residual stage 1, GQA 16Q/2KV via fast SDPA, SwiGLU 6144, optional trainable
candidate_selector hidden_projection with narrow-vocab or top-16 selector loss,
soft top-K teacher KL distillation on q4kd-v1 exports, frozen target embedding
+ optional AF4G32-simulated narrow LM head). Default BF16 compute uses float32
master weights (runtime kernels run 4-bit AF4G64 body and FP32 logits). Writes
an atomic drop-in 81-tensor BF16 model.safetensors compatible with
`gorilla-alloy --draft <out>/model.safetensors`.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import shutil
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_map
except ImportError:
    mx = None  # type: ignore[assignment]
    optim = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    tree_map = None  # type: ignore[assignment]

H = 2048
HEADS = 16
KV_HEADS = 2
HEAD_DIM = 128
KV_DIM = KV_HEADS * HEAD_DIM
INTER = 6144
SEL_DIM = 256
LAYERS = 5
BLOCK = 8
PROPOSALS = BLOCK - 1
TOP_K_CANDS = 16
MASK_ID = 248077
EPS = 1e-6
ROPE_THETA = 1e7
WINDOW = 2048
NARROW_LOW = 95744
NARROW_HIGH = 248000
VOCAB_SIZE = 248320
NARROW_V = NARROW_LOW + (VOCAB_SIZE - NARROW_HIGH)
CAPTURE_W = 5 * H
GDEX_MAGIC = b"GDEX"
GDEX_VERSION = 1
GDEX_HEADER_BYTES = 16
GDEX_SEQ_HEADER_BYTES = 8
Q4KD_FORMAT = "q4kd-v1"
Q4KD_DEFAULT_MIN_CTX = 8
Q4KD_DEFAULT_EXCLUDE_PREFIXES = ("onpolicy_bench_", "onpolicy_heldout_")
QWEN4_ASSISTANT_PREFIX = (248045, 74455, 198)  # <|im_start|>assistant\n
QWEN4_EMPTY_THINK = (248068, 248069)  # <think></think>


@dataclass(frozen=True)
class GdexEntry:
    prompt_len: int
    total_len: int
    ids_offset: int
    caps_offset: int


def index_gdex(path: Path) -> list[GdexEntry]:
    """Parse and validate GDEX v1 sequence headers and byte offsets without reading captures."""
    file_size = path.stat().st_size
    if file_size < GDEX_HEADER_BYTES:
        raise ValueError(f"{path}: truncated header ({file_size} bytes < {GDEX_HEADER_BYTES})")
    entries: list[GdexEntry] = []
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GDEX_MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        version, n_seqs, cap_w = struct.unpack("<III", f.read(12))
        if version != GDEX_VERSION or cap_w != CAPTURE_W:
            raise ValueError(f"{path}: unsupported version={version} cap_w={cap_w}")
        offset = GDEX_HEADER_BYTES
        for i in range(n_seqs):
            if offset + GDEX_SEQ_HEADER_BYTES > file_size:
                raise ValueError(f"{path}: truncated sequence header at index {i}")
            f.seek(offset)
            prompt_len, total_len = struct.unpack("<II", f.read(GDEX_SEQ_HEADER_BYTES))
            if prompt_len > total_len:
                raise ValueError(f"{path}: seq {i} has prompt_len={prompt_len} > total_len={total_len}")
            ids_offset = offset + GDEX_SEQ_HEADER_BYTES
            caps_offset = ids_offset + total_len * 4
            next_offset = caps_offset + total_len * CAPTURE_W * 2
            if next_offset > file_size:
                raise ValueError(
                    f"{path}: truncated sequence payload at index {i} (need {next_offset} bytes, have {file_size})"
                )
            entries.append(GdexEntry(int(prompt_len), int(total_len), ids_offset, caps_offset))
            offset = next_offset
        if offset != file_size:
            raise ValueError(f"{path}: unexpected trailing bytes ({file_size - offset} bytes past last sequence)")
    return entries


class GdexDataset:
    """Read-only np.memmap-backed GDEX v1 dataset.

    Indexes lightweight sequence offsets up front and serves (prompt_len,
    token_ids[L] int32, captures[L, 10240] uint16 BF16 bits) lazily per sequence
    so multi-GB datasets never load all BF16 captures into RAM at once.
    """

    def __init__(self, path: Path) -> None:
        if np is None:
            raise ImportError("numpy is required for GdexDataset; run with uv run")
        self.path = Path(path)
        self.entries = index_gdex(self.path)
        self._mm: np.memmap | None = np.memmap(self.path, dtype=np.uint8, mode="r") if self.entries else None

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[int, np.ndarray, np.ndarray]:
        if idx < 0:
            idx += len(self.entries)
        if idx < 0 or idx >= len(self.entries):
            raise IndexError(f"GDEX sequence index out of range: {idx}")
        if self._mm is None:
            raise RuntimeError("GDEX dataset is closed")
        e = self.entries[idx]
        raw_ids = np.frombuffer(self._mm, dtype="<u4", count=e.total_len, offset=e.ids_offset)
        if raw_ids.size and int(raw_ids.max()) >= VOCAB_SIZE:
            raise ValueError(f"{self.path}: seq {idx} has out-of-range token id {int(raw_ids.max())} >= {VOCAB_SIZE}")
        ids = raw_ids.astype(np.int32)
        caps_u16 = np.frombuffer(self._mm, dtype="<u2", count=e.total_len * CAPTURE_W, offset=e.caps_offset).reshape(
            e.total_len, CAPTURE_W
        )
        return e.prompt_len, ids, caps_u16

    def __iter__(self):
        for i in range(len(self.entries)):
            yield self[i]

    def close(self) -> None:
        # Release our reference without force-unmapping so any kept capture views stay memory-safe.
        self._mm = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_gdex(path: Path) -> GdexDataset:
    """Open a GDEX v1 file as a read-only np.memmap-backed dataset."""
    return GdexDataset(path)


class MultiGdexDataset:
    """Read-only concatenation of one or more GDEX v1 shard files."""

    def __init__(self, paths: Sequence[Path]) -> None:
        if not paths:
            raise ValueError("at least one GDEX path is required")
        self.datasets: list[GdexDataset] = []
        seen_paths: set[Path] = set()
        try:
            for p in paths:
                resolved = Path(p).resolve()
                if resolved in seen_paths:
                    raise ValueError(f"duplicate GDEX shard path: {p}")
                seen_paths.add(resolved)
                self.datasets.append(GdexDataset(Path(p)))
        except Exception:
            for ds in self.datasets:
                ds.close()
            raise
        self.entries: list[GdexEntry] = [e for ds in self.datasets for e in ds.entries]
        self._active: list[GdexDataset] = []
        self._offsets: list[int] = []
        total = 0
        for ds in self.datasets:
            if len(ds) > 0:
                self._active.append(ds)
                self._offsets.append(total)
                total += len(ds)
        self._total = total
        self._closed = False

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> tuple[int, np.ndarray, np.ndarray]:
        if self._closed:
            raise RuntimeError("GDEX dataset is closed")
        if idx < 0:
            idx += self._total
        if idx < 0 or idx >= self._total:
            raise IndexError(f"GDEX sequence index out of range: {idx}")
        shard_idx = bisect.bisect_right(self._offsets, idx) - 1
        return self._active[shard_idx][idx - self._offsets[shard_idx]]

    def __iter__(self):
        for i in range(self._total):
            yield self[i]

    def close(self) -> None:
        self._closed = True
        for ds in self.datasets:
            ds.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_gdex_many(paths: Sequence[Path]) -> MultiGdexDataset:
    """Open one or more GDEX v1 shard files as a unified read-only dataset."""
    return MultiGdexDataset(paths)


@dataclass(frozen=True)
class Q4kdEntry:
    doc_idx: int
    tag: str
    start: int
    length: int


@dataclass(frozen=True)
class Q4kdIndex:
    total_tokens: int
    num_docs: int
    top_k: int
    excluded_docs: int
    entries: list[Q4kdEntry]


def index_q4kd(
    kd_dir: Path,
    *,
    exclude_prefixes: Sequence[str] = Q4KD_DEFAULT_EXCLUDE_PREFIXES,
) -> Q4kdIndex:
    """Parse and validate q4kd-v1 metadata, file sizes, and document boundaries without loading arrays."""
    kd_dir = Path(kd_dir)
    meta_path = kd_dir / "kd_meta.json"
    if not meta_path.exists():
        raise ValueError(f"{kd_dir}: missing kd_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fmt = meta.get("format")
    if fmt != Q4KD_FORMAT:
        raise ValueError(f"{kd_dir}: unsupported format {fmt!r}, expected {Q4KD_FORMAT!r}")
    cap_w = int(meta.get("capture_width", -1))
    vocab = int(meta.get("vocab_size", -1))
    top_k = int(meta.get("top_k", -1))
    num_docs = int(meta.get("num_docs", -1))
    total_tokens = int(meta.get("total_tokens", -1))
    if cap_w != CAPTURE_W:
        raise ValueError(f"{kd_dir}: unsupported capture_width={cap_w}, expected {CAPTURE_W}")
    if vocab != VOCAB_SIZE:
        raise ValueError(f"{kd_dir}: unsupported vocab_size={vocab}, expected {VOCAB_SIZE}")
    if top_k < 1:
        raise ValueError(f"{kd_dir}: invalid top_k={top_k}")
    if num_docs < 0 or total_tokens < 0:
        raise ValueError(f"{kd_dir}: invalid num_docs={num_docs} or total_tokens={total_tokens}")

    expected_sizes = {
        "tokens.u32": total_tokens * 4,
        "doc_offsets.u64": (num_docs + 1) * 8,
        "captures.bf16": total_tokens * CAPTURE_W * 2,
        "topk_ids.u32": total_tokens * top_k * 4,
        "topk_vals.f16": total_tokens * top_k * 2,
    }
    for fname, exp_bytes in expected_sizes.items():
        fpath = kd_dir / fname
        if not fpath.exists():
            raise ValueError(f"{kd_dir}: missing required file {fname}")
        actual = fpath.stat().st_size
        if actual != exp_bytes:
            raise ValueError(f"{kd_dir}/{fname}: size mismatch ({actual} bytes, expected {exp_bytes})")

    doc_meta_path = kd_dir / "doc_meta.jsonl"
    if not doc_meta_path.exists():
        raise ValueError(f"{kd_dir}: missing required file doc_meta.jsonl")

    raw_offsets = (kd_dir / "doc_offsets.u64").read_bytes()
    offsets = struct.unpack(f"<{num_docs + 1}Q", raw_offsets)
    if offsets[0] != 0 or offsets[-1] != total_tokens:
        raise ValueError(f"{kd_dir}: doc_offsets endpoints ({offsets[0]}, {offsets[-1]}) != (0, {total_tokens})")
    for i in range(num_docs):
        if offsets[i] > offsets[i + 1]:
            raise ValueError(f"{kd_dir}: non-monotonic doc_offsets at index {i}: {offsets[i]} > {offsets[i + 1]}")

    active_prefixes = tuple(p for p in exclude_prefixes if p)
    entries: list[Q4kdEntry] = []
    excluded = 0
    lines = [ln for ln in doc_meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != num_docs:
        raise ValueError(f"{kd_dir}/doc_meta.jsonl: line count {len(lines)} != num_docs {num_docs}")
    for i, line in enumerate(lines):
        row = json.loads(line)
        doc_idx = int(row["doc_idx"])
        tag = str(row["tag"])
        start = int(row["start"])
        length = int(row["length"])
        if doc_idx != i:
            raise ValueError(f"{kd_dir}/doc_meta.jsonl: line {i} has doc_idx={doc_idx}, expected {i}")
        if start != offsets[i] or start + length != offsets[i + 1]:
            raise ValueError(
                f"{kd_dir}/doc_meta.jsonl: doc {i} span [{start}, {start + length}) "
                f"disagrees with doc_offsets [{offsets[i]}, {offsets[i + 1]})"
            )
        if any(tag.startswith(p) for p in active_prefixes):
            excluded += 1
            continue
        entries.append(Q4kdEntry(doc_idx=doc_idx, tag=tag, start=start, length=length))
    return Q4kdIndex(
        total_tokens=total_tokens,
        num_docs=num_docs,
        top_k=top_k,
        excluded_docs=excluded,
        entries=entries,
    )


class Q4kdDataset:
    """Read-only np.memmap-backed q4kd-v1 dataset exported by `tools/extract_kd`.

    Validates `kd_meta.json`, `doc_offsets.u64`, `doc_meta.jsonl`, and binary file sizes
    up front, excludes documents matching `exclude_prefixes` (default: `onpolicy_bench_`),
    and serves strictly per-document slices `(tag, token_ids[L] int32, captures[L, 10240]
    uint16, topk_ids[L, K] uint32, topk_vals[L, K] float16)` so attention and convolutions
    never cross document boundaries and multi-GB captures stay off the Python heap.
    """

    def __init__(
        self,
        kd_dir: Path,
        *,
        exclude_prefixes: Sequence[str] = Q4KD_DEFAULT_EXCLUDE_PREFIXES,
    ) -> None:
        if np is None:
            raise ImportError("numpy is required for Q4kdDataset; run with uv run")
        self.kd_dir = Path(kd_dir)
        self.index = index_q4kd(self.kd_dir, exclude_prefixes=exclude_prefixes)
        self.entries = self.index.entries
        self.top_k = self.index.top_k
        self.total_tokens = self.index.total_tokens
        self.excluded_docs = self.index.excluded_docs
        n = self.index.total_tokens
        k = self.index.top_k
        if n > 0:
            self._tokens_mm: np.memmap | None = np.memmap(self.kd_dir / "tokens.u32", dtype="<u4", mode="r", shape=(n,))
            self._caps_mm: np.memmap | None = np.memmap(
                self.kd_dir / "captures.bf16", dtype="<u2", mode="r", shape=(n, CAPTURE_W)
            )
            self._topk_ids_mm: np.memmap | None = np.memmap(
                self.kd_dir / "topk_ids.u32", dtype="<u4", mode="r", shape=(n, k)
            )
            self._topk_vals_mm: np.memmap | None = np.memmap(
                self.kd_dir / "topk_vals.f16", dtype="<f2", mode="r", shape=(n, k)
            )
        else:
            self._tokens_mm = None
            self._caps_mm = None
            self._topk_ids_mm = None
            self._topk_vals_mm = None
        self._closed = False

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._closed:
            raise RuntimeError("Q4KD dataset is closed")
        if idx < 0:
            idx += len(self.entries)
        if idx < 0 or idx >= len(self.entries):
            raise IndexError(f"Q4KD document index out of range: {idx}")
        e = self.entries[idx]
        s, end = e.start, e.start + e.length
        if e.length == 0:
            return (
                e.tag,
                np.empty((0,), dtype=np.int32),
                np.empty((0, CAPTURE_W), dtype=np.uint16),
                np.empty((0, self.top_k), dtype=np.uint32),
                np.empty((0, self.top_k), dtype=np.float16),
            )
        assert (
            self._tokens_mm is not None
            and self._caps_mm is not None
            and self._topk_ids_mm is not None
            and self._topk_vals_mm is not None
        )
        raw_ids = self._tokens_mm[s:end]
        if int(raw_ids.max()) >= VOCAB_SIZE:
            raise ValueError(
                f"{self.kd_dir}: doc {e.doc_idx} ({e.tag}) has out-of-range token id "
                f"{int(raw_ids.max())} >= {VOCAB_SIZE}"
            )
        topk_ids = self._topk_ids_mm[s:end]
        if int(topk_ids.max()) >= VOCAB_SIZE:
            raise ValueError(
                f"{self.kd_dir}: doc {e.doc_idx} ({e.tag}) has out-of-range topk_id "
                f"{int(topk_ids.max())} >= {VOCAB_SIZE}"
            )
        ids = raw_ids.astype(np.int32)
        caps_u16 = self._caps_mm[s:end]
        topk_vals = self._topk_vals_mm[s:end]
        return e.tag, ids, caps_u16, topk_ids, topk_vals

    def __iter__(self):
        for i in range(len(self.entries)):
            yield self[i]

    def close(self) -> None:
        self._closed = True
        self._tokens_mm = None
        self._caps_mm = None
        self._topk_ids_mm = None
        self._topk_vals_mm = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_q4kd(
    kd_dir: Path,
    *,
    exclude_prefixes: Sequence[str] = Q4KD_DEFAULT_EXCLUDE_PREFIXES,
) -> Q4kdDataset:
    """Open a q4kd-v1 dataset directory as a read-only np.memmap-backed dataset."""
    return Q4kdDataset(kd_dir, exclude_prefixes=exclude_prefixes)


def find_kd_start_anchor(
    ids: Sequence[int] | np.ndarray,
    *,
    min_ctx: int = Q4KD_DEFAULT_MIN_CTX,
    assistant_only: bool = True,
) -> int:
    """Return the first usable anchor index for a q4kd-v1 document.

    When `assistant_only` is True and the document contains Qwen4's chat assistant turn
    header (`<|im_start|>assistant\\n`, optionally followed by `<think></think>`), anchor
    sampling starts right after the header (matching GDEX v1's `prompt_len`) so training
    and eval do not spend gradient on user-prompt or chat-template tokens. Non-chat docs
    without that header fall back cleanly to `max(1, min_ctx)`.
    """
    base = max(1, int(min_ctx))
    if not assistant_only:
        return base
    n = len(ids)
    if n < 3:
        return base
    p0, p1, p2 = QWEN4_ASSISTANT_PREFIX
    if np is not None and isinstance(ids, np.ndarray):
        candidates = np.flatnonzero(ids[:-2] == p0)
    else:
        candidates = [i for i in range(n - 2) if int(ids[i]) == p0]
    for raw_i in candidates:
        i = int(raw_i)
        if int(ids[i + 1]) == p1 and int(ids[i + 2]) == p2:
            start = i + 3
            if (
                start + 2 <= n
                and int(ids[start]) == QWEN4_EMPTY_THINK[0]
                and int(ids[start + 1]) == QWEN4_EMPTY_THINK[1]
            ):
                start += 2
            return max(base, start)
    return base


def sliding_window_mask(
    anchor_pos: int,
    s_len: int,
    r_len: int = BLOCK,
    window: int = WINDOW,
) -> tuple[list[list[bool]], list[list[bool]]]:
    """Pure-Python sliding-window attention mask matching DFlash2Layer.forward_blocks."""
    ctx_ok = [[(j < anchor_pos) and (j + window > anchor_pos + r) for j in range(s_len)] for r in range(r_len)]
    blk_ok = [[j <= r for j in range(r_len)] for r in range(r_len)]
    return ctx_ok, blk_ok


def bf16_u16_to_mx(arr_u16: np.ndarray) -> mx.array:
    """View raw uint16 BF16 bits as float32 via bit shift, then cast to bfloat16."""
    f32 = (arr_u16.astype(np.uint32) << 16).view(np.float32)
    return mx.array(f32).astype(mx.bfloat16)


def to_narrow_target(token_id: int) -> int:
    if token_id < NARROW_LOW:
        return token_id
    if token_id >= NARROW_HIGH:
        return NARROW_LOW + (token_id - NARROW_HIGH)
    return -1


def map_narrow_targets_np(ids_arr: np.ndarray) -> np.ndarray:
    """Vectorized full-vocab to narrow-vocab target mapping (-1 for out-of-narrow tokens)."""
    low = (ids_arr >= 0) & (ids_arr < NARROW_LOW)
    high = (ids_arr >= NARROW_HIGH) & (ids_arr < VOCAB_SIZE)
    out = np.full(ids_arr.shape, -1, dtype=np.int32)
    out[low] = ids_arr[low].astype(np.int32)
    out[high] = (ids_arr[high] - (NARROW_HIGH - NARROW_LOW)).astype(np.int32)
    return out


def full_to_narrow_mx(
    ids: mx.array,
    *,
    narrow_low: int = NARROW_LOW,
    narrow_high: int = NARROW_HIGH,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[mx.array, mx.array]:
    """Map full-vocab token IDs to narrow-vocab indices and a boolean validity mask.

    Narrow vocab is [0, narrow_low) U [narrow_high, vocab_size). Out-of-narrow IDs map
    to index 0 with valid=False so downstream gathers never index out of bounds.
    """
    low = (ids >= 0) & (ids < narrow_low)
    high = (ids >= narrow_high) & (ids < vocab_size)
    valid = low | high
    mapped = mx.where(high, ids - (narrow_high - narrow_low), ids)
    mapped = mx.where(valid, mapped, mx.zeros_like(mapped))
    return mapped.astype(mx.int32), valid


def quantize_af4g32_dequant(w: mx.array, chunk_rows: int = 16384) -> mx.array:
    """Simulate runtime AF4G32 quantization (32-weight groups, FP16 min/step, 4-bit codes).

    Matches packAf4G32TileRowF32 in src/draft.mm so the frozen narrow head seen during
    training matches the 4-bit quantized head executed on GPU at inference time.
    """
    orig_shape = w.shape
    if orig_shape[-1] % 32 != 0:
        raise ValueError(f"AF4G32 requires last dim divisible by 32, got {orig_shape[-1]}")

    def quant_block(blk: mx.array) -> mx.array:
        shape = blk.shape
        wf = blk.astype(mx.float32).reshape(*shape[:-1], shape[-1] // 32, 32)
        mn = mx.min(wf, axis=-1, keepdims=True)
        mx_v = mx.max(wf, axis=-1, keepdims=True)
        step = mx.maximum((mx_v - mn) / 15.0, mx.array(1e-7, dtype=mx.float32))
        inv_step = mx.array(1.0, dtype=mx.float32) / step
        # Match packAf4G32TileRowF32 in src/draft.mm: multiply by invStep and round halves away from zero.
        code = mx.clip(mx.floor((wf - mn) * inv_step + mx.array(0.5, dtype=mx.float32)), 0.0, 15.0)
        step_h = step.astype(mx.float16).astype(mx.float32)
        mn_h = mn.astype(mx.float16).astype(mx.float32)
        return (code * step_h + mn_h).reshape(shape)

    if len(orig_shape) == 2 and orig_shape[0] > chunk_rows:
        parts = []
        for start in range(0, orig_shape[0], chunk_rows):
            part = quant_block(w[start : start + chunk_rows]).astype(w.dtype)
            mx.eval(part)
            parts.append(part)
        return mx.concatenate(parts, axis=0)
    return quant_block(w).astype(w.dtype)


def make_lr_schedule(lr: float, total_steps: int, warmup_frac: float = 0.05):
    """Linear warmup from lr/warmup -> lr (nonzero step 0) followed by cosine decay to 0."""
    total = max(1, int(total_steps))
    if warmup_frac <= 0.0 or total <= 1:
        return optim.cosine_decay(lr, total)
    warmup = min(total - 1, max(1, round(total * warmup_frac)))
    if warmup <= 1:
        return optim.cosine_decay(lr, total)
    return optim.join_schedules(
        [optim.linear_schedule(lr / warmup, lr, warmup - 1), optim.cosine_decay(lr, max(1, total - warmup + 1))],
        [warmup - 1],
    )


def _linear(x: mx.array, weight: mx.array) -> mx.array:
    """Cast FP32 master weights to activation dtype so BF16 compute preserves FP32 updates."""
    return x @ weight.astype(x.dtype).T


def rms_norm(x: mx.array, w: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (xf * inv).astype(x.dtype) * w.astype(x.dtype)


def precompute_rope(max_pos: int) -> tuple[mx.array, mx.array]:
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    freq = 1.0 / (ROPE_THETA ** (np.arange(0, 64, dtype=np.float64)[None, :] / 64.0))
    ang = pos * freq
    return mx.array(np.cos(ang), dtype=mx.float32), mx.array(np.sin(ang), dtype=mx.float32)


def apply_neox_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x: [..., HEAD_DIM], cos/sin broadcastable to [..., 64]."""
    xf = x.astype(mx.float32)
    a = xf[..., :64]
    b = xf[..., 64:]
    out = mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)
    return out.astype(x.dtype)


def dyn_conv(
    stage: int,
    inp: mx.array,
    dyn: mx.array,
    base: mx.array,
    res: mx.array | None,
) -> mx.array:
    """inp: [B, R, H], dyn: [B, R, 512], base: [2, 2, H], res: [B, R, H] | None."""
    b_sz, r_len, _ = inp.shape
    base_d = base.astype(inp.dtype)
    w0 = base_d[stage, 0][None, None, :] + mx.repeat(
        dyn[:, :, (2 * stage + 0) * 128 : (2 * stage + 1) * 128], 16, axis=-1
    )
    out = inp * w0
    if r_len > 1:
        w1 = base_d[stage, 1][None, None, :] + mx.repeat(
            dyn[:, 1:, (2 * stage + 1) * 128 : (2 * stage + 2) * 128], 16, axis=-1
        )
        tap1 = inp[:, :-1, :] * w1
        pad = mx.zeros((b_sz, 1, H), dtype=out.dtype)
        out = out + mx.concatenate([pad, tap1], axis=1)
    if res is not None:
        out = out + res
    return out


if nn is not None:

    class DFlash2Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(H, eps=EPS)
            self.post_attention_layernorm = nn.RMSNorm(H, eps=EPS)
            self.q_norm = nn.RMSNorm(HEAD_DIM, eps=EPS)
            self.k_norm = nn.RMSNorm(HEAD_DIM, eps=EPS)
            self.attn_base = mx.zeros((2, 2, H), dtype=mx.float32)
            self.mlp_base = mx.zeros((2, 2, H), dtype=mx.float32)
            self.attn_dyn = nn.Linear(H, 512, bias=False)
            self.mlp_dyn = nn.Linear(H, 512, bias=False)
            self.q_proj = nn.Linear(H, H, bias=False)
            self.k_proj = nn.Linear(H, KV_DIM, bias=False)
            self.v_proj = nn.Linear(H, KV_DIM, bias=False)
            self.o_proj = nn.Linear(H, H, bias=False)
            self.gate_proj = nn.Linear(H, INTER, bias=False)
            self.up_proj = nn.Linear(H, INTER, bias=False)
            self.down_proj = nn.Linear(INTER, H, bias=False)

        def context_kv(self, hc: mx.array, cos_ctx: mx.array, sin_ctx: mx.array) -> tuple[mx.array, mx.array]:
            """hc: [S, H] -> K, V each [S, KV_HEADS, HEAD_DIM]."""
            s_len = hc.shape[0]
            k = _linear(hc, self.k_proj.weight).reshape(s_len, KV_HEADS, HEAD_DIM)
            v = _linear(hc, self.v_proj.weight).reshape(s_len, KV_HEADS, HEAD_DIM)
            k = rms_norm(k, self.k_norm.weight)
            k = apply_neox_rope(k, cos_ctx[:, None, :], sin_ctx[:, None, :])
            return k, v

        def forward_blocks(
            self,
            h: mx.array,
            k_ctx: mx.array,
            v_ctx: mx.array,
            anchor_pos: mx.array,
            cos_tbl: mx.array,
            sin_tbl: mx.array,
        ) -> mx.array:
            """h: [B, 8, H], k_ctx/v_ctx: [S, KV_HEADS, HEAD_DIM], anchor_pos: [B] int32."""
            b_sz, r_len, _ = h.shape
            s_len = k_ctx.shape[0]

            x = rms_norm(h, self.input_layernorm.weight)
            dyn = _linear(x, self.attn_dyn.weight)
            c = dyn_conv(0, x, dyn, self.attn_base, None)

            q = _linear(c, self.q_proj.weight).reshape(b_sz, r_len, HEADS, HEAD_DIM)
            k_blk = _linear(c, self.k_proj.weight).reshape(b_sz, r_len, KV_HEADS, HEAD_DIM)
            v_blk = _linear(c, self.v_proj.weight).reshape(b_sz, r_len, KV_HEADS, HEAD_DIM)
            q = rms_norm(q, self.q_norm.weight)
            k_blk = rms_norm(k_blk, self.k_norm.weight)

            blk_pos = anchor_pos[:, None] + mx.arange(r_len, dtype=mx.int32)[None, :]  # [B, 8]
            cos_b = cos_tbl[blk_pos][:, :, None, :]
            sin_b = sin_tbl[blk_pos][:, :, None, :]
            q = apply_neox_rope(q, cos_b, sin_b)
            k_blk = apply_neox_rope(k_blk, cos_b, sin_b)

            # Shared context K/V [1, S, KV, D] broadcast across B + block K/V [B, 8, KV, D].
            k_ctx_b = mx.broadcast_to(k_ctx.astype(h.dtype)[None, :, :, :], (b_sz, s_len, KV_HEADS, HEAD_DIM))
            v_ctx_b = mx.broadcast_to(v_ctx.astype(h.dtype)[None, :, :, :], (b_sz, s_len, KV_HEADS, HEAD_DIM))
            k_all = mx.concatenate([k_ctx_b, k_blk], axis=1).transpose(0, 2, 1, 3)  # [B, KV_HEADS, S+8, D]
            v_all = mx.concatenate([v_ctx_b, v_blk], axis=1).transpose(0, 2, 1, 3)
            q_t = q.transpose(0, 2, 1, 3)  # [B, HEADS, 8, D]

            # Mask: allow context j < anchor within the 2,048 sliding window and block j <= r.
            ctx_j = mx.arange(s_len, dtype=mx.int32)[None, None, :]  # [1, 1, S]
            blk_r = mx.arange(r_len, dtype=mx.int32)[None, :, None]
            anc = anchor_pos[:, None, None]
            ctx_ok = mx.broadcast_to((ctx_j < anc) & (ctx_j + WINDOW > anc + blk_r), (b_sz, r_len, s_len))
            blk_j = mx.arange(r_len, dtype=mx.int32)[None, None, :]
            blk_ok = mx.broadcast_to(blk_j <= blk_r, (b_sz, r_len, r_len))
            valid = mx.concatenate([ctx_ok, blk_ok], axis=-1)[:, None, :, :]  # [B, 1, 8, S+8]

            attn = mx.fast.scaled_dot_product_attention(q_t, k_all, v_all, scale=1.0 / math.sqrt(HEAD_DIM), mask=valid)
            attn = attn.transpose(0, 2, 1, 3).reshape(b_sz, r_len, H)
            o = _linear(attn, self.o_proj.weight)
            h1 = dyn_conv(1, o, dyn, self.attn_base, h)

            x2 = rms_norm(h1, self.post_attention_layernorm.weight)
            dyn2 = _linear(x2, self.mlp_dyn.weight)
            c2 = dyn_conv(0, x2, dyn2, self.mlp_base, None)
            act = nn.silu(_linear(c2, self.gate_proj.weight)) * _linear(c2, self.up_proj.weight)
            m = _linear(act, self.down_proj.weight)
            return dyn_conv(1, m, dyn2, self.mlp_base, h1)

    class DFlash2Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(CAPTURE_W, H, bias=False)
            self.hidden_norm = nn.RMSNorm(H, eps=EPS)
            self.norm = nn.RMSNorm(H, eps=EPS)
            self.sel_proj = nn.Linear(H, SEL_DIM, bias=False)
            self.layers = [DFlash2Layer() for _ in range(LAYERS)]

        def forward_seq(
            self,
            captures: mx.array,
            anchor_emb: mx.array,
            mask_emb: mx.array,
            anchor_pos: mx.array,
            cos_tbl: mx.array,
            sin_tbl: mx.array,
        ) -> mx.array:
            """Returns normed proposal states [B, 7, H] in captures.dtype."""
            s_len = captures.shape[0]
            hc = rms_norm(_linear(captures, self.fc.weight), self.hidden_norm.weight)
            cos_ctx = cos_tbl[:s_len]
            sin_ctx = sin_tbl[:s_len]

            b_sz = anchor_emb.shape[0]
            mask_rows = mx.broadcast_to(mask_emb.astype(captures.dtype)[None, None, :], (b_sz, PROPOSALS, H))
            h = mx.concatenate([anchor_emb.astype(captures.dtype)[:, None, :], mask_rows], axis=1)  # [B, 8, H]

            for layer in self.layers:
                k_ctx, v_ctx = layer.context_kv(hc, cos_ctx, sin_ctx)
                h = layer.forward_blocks(h, k_ctx, v_ctx, anchor_pos, cos_tbl, sin_tbl)
            return rms_norm(h[:, 1:, :], self.norm.weight)


def read_safetensors_bf16(path: Path) -> dict[str, np.ndarray]:
    """Read BF16 tensors directly as uint16 numpy arrays (avoids numpy's lack of bfloat16 dtype)."""
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if meta["dtype"] != "BF16":
                raise ValueError(f"{path}: tensor {k} has dtype {meta['dtype']}, expected BF16")
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            arr = np.frombuffer(f.read(end - start), dtype=np.uint16).reshape(meta["shape"]).copy()
            out[k] = arr
    return out


def load_weights_into(model: DFlash2Model, ckpt_path: Path) -> dict[str, np.ndarray]:
    raw = read_safetensors_bf16(ckpt_path)

    def get_mx(name: str) -> mx.array:
        # Keep float32 master weights so AdamW updates don't round away in BF16; export rounds back to BF16.
        return bf16_u16_to_mx(raw[name]).astype(mx.float32)

    model.fc.weight = get_mx("fc.weight")
    model.hidden_norm.weight = get_mx("hidden_norm.weight")
    model.norm.weight = get_mx("norm.weight")
    model.sel_proj.weight = get_mx("candidate_selector.hidden_projection.weight")
    for i, layer in enumerate(model.layers):
        p = f"layers.{i}."
        layer.input_layernorm.weight = get_mx(p + "input_layernorm.weight")
        layer.post_attention_layernorm.weight = get_mx(p + "post_attention_layernorm.weight")
        layer.q_norm.weight = get_mx(p + "self_attn.q_norm.weight")
        layer.k_norm.weight = get_mx(p + "self_attn.k_norm.weight")
        layer.attn_base = get_mx(p + "attention_conv.base_kernel")
        layer.mlp_base = get_mx(p + "mlp_conv.base_kernel")
        layer.attn_dyn.weight = get_mx(p + "attention_conv.kernel_projection.weight")
        layer.mlp_dyn.weight = get_mx(p + "mlp_conv.kernel_projection.weight")
        layer.q_proj.weight = get_mx(p + "self_attn.q_proj.weight")
        layer.k_proj.weight = get_mx(p + "self_attn.k_proj.weight")
        layer.v_proj.weight = get_mx(p + "self_attn.v_proj.weight")
        layer.o_proj.weight = get_mx(p + "self_attn.o_proj.weight")
        layer.gate_proj.weight = get_mx(p + "mlp.gate_proj.weight")
        layer.up_proj.weight = get_mx(p + "mlp.up_proj.weight")
        layer.down_proj.weight = get_mx(p + "mlp.down_proj.weight")
    return raw


def soup_model_in_place(
    model: DFlash2Model,
    raw_orig: dict[str, np.ndarray],
    soup_alpha: float,
    *,
    skip_sel_proj: bool = False,
) -> None:
    """Interpolate model FP32 master weights toward stock checkpoint in place (`alpha * cur + (1 - alpha) * orig`)."""
    if not (0.0 < soup_alpha <= 1.0):
        raise ValueError(f"soup_alpha must be in (0, 1], got {soup_alpha}")
    if soup_alpha == 1.0:
        return
    a = mx.array(soup_alpha, dtype=mx.float32)
    b = mx.array(1.0 - soup_alpha, dtype=mx.float32)

    def blend(cur: mx.array, name: str) -> mx.array:
        orig = bf16_u16_to_mx(raw_orig[name]).astype(mx.float32)
        return a * cur.astype(mx.float32) + b * orig

    model.fc.weight = blend(model.fc.weight, "fc.weight")
    model.hidden_norm.weight = blend(model.hidden_norm.weight, "hidden_norm.weight")
    model.norm.weight = blend(model.norm.weight, "norm.weight")
    if not skip_sel_proj:
        model.sel_proj.weight = blend(model.sel_proj.weight, "candidate_selector.hidden_projection.weight")
    for i, layer in enumerate(model.layers):
        p = f"layers.{i}."
        layer.input_layernorm.weight = blend(layer.input_layernorm.weight, p + "input_layernorm.weight")
        layer.post_attention_layernorm.weight = blend(
            layer.post_attention_layernorm.weight, p + "post_attention_layernorm.weight"
        )
        layer.q_norm.weight = blend(layer.q_norm.weight, p + "self_attn.q_norm.weight")
        layer.k_norm.weight = blend(layer.k_norm.weight, p + "self_attn.k_norm.weight")
        layer.attn_base = blend(layer.attn_base, p + "attention_conv.base_kernel")
        layer.mlp_base = blend(layer.mlp_base, p + "mlp_conv.base_kernel")
        layer.attn_dyn.weight = blend(layer.attn_dyn.weight, p + "attention_conv.kernel_projection.weight")
        layer.mlp_dyn.weight = blend(layer.mlp_dyn.weight, p + "mlp_conv.kernel_projection.weight")
        layer.q_proj.weight = blend(layer.q_proj.weight, p + "self_attn.q_proj.weight")
        layer.k_proj.weight = blend(layer.k_proj.weight, p + "self_attn.k_proj.weight")
        layer.v_proj.weight = blend(layer.v_proj.weight, p + "self_attn.v_proj.weight")
        layer.o_proj.weight = blend(layer.o_proj.weight, p + "self_attn.o_proj.weight")
        layer.gate_proj.weight = blend(layer.gate_proj.weight, p + "mlp.gate_proj.weight")
        layer.up_proj.weight = blend(layer.up_proj.weight, p + "mlp.up_proj.weight")
        layer.down_proj.weight = blend(layer.down_proj.weight, p + "mlp.down_proj.weight")
    mx.eval(model.parameters())


def export_model(
    model: DFlash2Model,
    raw_orig: dict[str, np.ndarray],
    out_dir: Path,
    src_dir: Path,
    *,
    soup_alpha: float = 1.0,
    skip_sel_proj: bool = False,
) -> None:
    if not (0.0 < soup_alpha <= 1.0):
        raise ValueError(f"soup_alpha must be in (0, 1], got {soup_alpha}")
    out_dir.mkdir(parents=True, exist_ok=True)
    updated: dict[str, mx.array] = {
        "fc.weight": model.fc.weight,
        "hidden_norm.weight": model.hidden_norm.weight,
        "norm.weight": model.norm.weight,
    }
    if not skip_sel_proj:
        updated["candidate_selector.hidden_projection.weight"] = model.sel_proj.weight
    for i, layer in enumerate(model.layers):
        p = f"layers.{i}."
        updated[p + "input_layernorm.weight"] = layer.input_layernorm.weight
        updated[p + "post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight
        updated[p + "self_attn.q_norm.weight"] = layer.q_norm.weight
        updated[p + "self_attn.k_norm.weight"] = layer.k_norm.weight
        updated[p + "attention_conv.base_kernel"] = layer.attn_base
        updated[p + "mlp_conv.base_kernel"] = layer.mlp_base
        updated[p + "attention_conv.kernel_projection.weight"] = layer.attn_dyn.weight
        updated[p + "mlp_conv.kernel_projection.weight"] = layer.mlp_dyn.weight
        updated[p + "self_attn.q_proj.weight"] = layer.q_proj.weight
        updated[p + "self_attn.k_proj.weight"] = layer.k_proj.weight
        updated[p + "self_attn.v_proj.weight"] = layer.v_proj.weight
        updated[p + "self_attn.o_proj.weight"] = layer.o_proj.weight
        updated[p + "mlp.gate_proj.weight"] = layer.gate_proj.weight
        updated[p + "mlp.up_proj.weight"] = layer.up_proj.weight
        updated[p + "mlp.down_proj.weight"] = layer.down_proj.weight

    out_tensors: dict[str, np.ndarray] = {}
    for k, arr_u16 in raw_orig.items():
        if k in updated:
            f32 = np.array(updated[k].astype(mx.float32))
            if soup_alpha < 1.0:
                orig_f32 = (arr_u16.astype(np.uint32) << 16).view(np.float32)
                f32 = (np.float32(soup_alpha) * f32 + np.float32(1.0 - soup_alpha) * orig_f32).astype(np.float32)
            # Round-to-nearest-even FP32 -> BF16 uint16.
            bits = f32.view(np.uint32)
            bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
            bf16_bits = ((bits + bias) >> np.uint32(16)).astype(np.uint16)
            out_tensors[k] = bf16_bits
        else:
            out_tensors[k] = arr_u16

    header = {}
    offset = 0
    ordered_keys = sorted(out_tensors.keys())
    for k in ordered_keys:
        arr = np.ascontiguousarray(out_tensors[k])
        nbytes = arr.nbytes
        header[k] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    tmp_path = out_dir / "model.safetensors.tmp"
    final_path = out_dir / "model.safetensors"
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered_keys:
            f.write(np.ascontiguousarray(out_tensors[k]).tobytes())
    tmp_path.replace(final_path)
    if (src_dir / "config.json").exists():
        shutil.copy2(src_dir / "config.json", out_dir / "config.json")


def load_selector_codebooks(raw_orig: dict[str, np.ndarray]) -> tuple[mx.array, mx.array]:
    """Load frozen candidate selector codebooks (pred [V, SEL], narrow succ [NARROW_V, SEL]) as float32."""
    pred = bf16_u16_to_mx(raw_orig["candidate_selector.predecessor_codebook"]).astype(mx.float32)
    succ_full = raw_orig["candidate_selector.successor_codebook"]
    succ_narrow = np.concatenate([succ_full[:NARROW_LOW], succ_full[NARROW_HIGH:]], axis=0)
    return pred, bf16_u16_to_mx(succ_narrow).astype(mx.float32)


def l2_anchor_penalty(trainable_params, init_params) -> mx.array:
    """Compute 0.5 * sum((p - p0)^2) over matching parameter trees."""
    diffs = tree_map(lambda a, b: mx.sum((a - b) ** 2), trainable_params, init_params)
    sq = mx.array(0.0, dtype=mx.float32)
    stack = [diffs]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
        else:
            sq = sq + cur
    return mx.array(0.5, dtype=mx.float32) * sq


def compute_dflash_loss(
    normed: mx.array,
    head_mx: mx.array,
    sel_proj_w: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    prev_ids: mx.array,
    tgt: mx.array,
    valid_w: mx.array,
    *,
    loss_mode: str = "top16",
    base_weight: float = 0.25,
    sel_weight: float = 1.0,
    detach_unary: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Compute DFlash2 training loss in `top16` (candidate-restricted) or `full` (96K narrow-vocab joint) mode.

    `l_std` and `e_std` are per-position candidate stds over the uninjected top-16 set,
    averaged across valid (unmasked) slots only so constant per-position offsets and
    out-of-vocab targets cannot distort the scale statistics.

    Returns (total_loss, base_loss, sel_loss, l_std, e_std).
    """
    base = _linear(normed, head_mx).astype(mx.float32)  # [B, P, V_narrow]
    zero = mx.array(0.0, dtype=mx.float32)
    denom_raw = mx.sum(valid_w)
    has_valid = denom_raw > 0.0
    safe_denom = mx.where(has_valid, denom_raw, mx.array(1.0, dtype=mx.float32))
    ce_base = nn.losses.cross_entropy(base, tgt, reduction="none")
    base_loss = mx.where(has_valid, mx.sum(ce_base * valid_w) / safe_denom, zero)

    v_dim = base.shape[-1]
    k_cands = min(TOP_K_CANDS, v_dim)
    if k_cands < v_dim:
        top_k = mx.stop_gradient(mx.argpartition(-base, kth=k_cands, axis=-1)[..., :k_cands])
    else:
        top_k = mx.stop_gradient(mx.broadcast_to(mx.arange(k_cands, dtype=mx.int32), base.shape[:-1] + (k_cands,)))

    sel = _linear(normed, sel_proj_w).astype(mx.float32)  # [B, P, SEL]
    pred_v = sel_pred[prev_ids].astype(mx.float32)  # [B, P, SEL]
    sel_pred_prod = sel * pred_v  # [B, P, SEL]

    # Per-position std over uninjected top-16 candidates (matches TreePolicy per-position softmax).
    unary_rt = mx.take_along_axis(base, top_k, axis=-1)  # [B, P, K]
    succ_rt = sel_succ_narrow[top_k].astype(mx.float32)  # [B, P, K, SEL]
    edge_rt = mx.sum(sel_pred_prod[..., None, :] * succ_rt, axis=-1)  # [B, P, K]

    valid_mask = (valid_w > 0.0).astype(mx.float32)
    n_valid = mx.sum(valid_mask)
    has_mask = n_valid > 0.0
    safe_n = mx.where(has_mask, n_valid, mx.array(1.0, dtype=mx.float32))
    eps_var = mx.array(1e-12, dtype=mx.float32)
    u_var = mx.mean((unary_rt - mx.mean(unary_rt, axis=-1, keepdims=True)) ** 2, axis=-1)
    e_var = mx.mean((edge_rt - mx.mean(edge_rt, axis=-1, keepdims=True)) ** 2, axis=-1)
    l_std = mx.where(has_mask, mx.sum(mx.sqrt(u_var + eps_var) * valid_mask) / safe_n, zero)
    e_std = mx.where(has_mask, mx.sum(mx.sqrt(e_var + eps_var) * valid_mask) / safe_n, zero)

    if loss_mode == "full":
        edge_full = (sel_pred_prod.astype(normed.dtype) @ sel_succ_narrow.astype(normed.dtype).T).astype(mx.float32)
        joint_ce = nn.losses.cross_entropy(base + edge_full, tgt, reduction="none")
        sel_loss = mx.where(has_valid, mx.sum(joint_ce * valid_w) / safe_denom, zero)
    elif loss_mode == "top16":
        tgt_exp = tgt[..., None]
        in_top = mx.any(top_k == tgt_exp, axis=-1, keepdims=True)
        cands = mx.where(in_top, top_k, mx.concatenate([tgt_exp, top_k[..., :-1]], axis=-1))
        labels = mx.argmax((cands == tgt_exp).astype(mx.int32), axis=-1)
        unary = mx.take_along_axis(base, cands, axis=-1)
        succ_v = sel_succ_narrow[cands].astype(mx.float32)
        edge = mx.sum(sel_pred_prod[..., None, :] * succ_v, axis=-1)
        unary_for_sel = mx.stop_gradient(unary) if detach_unary else unary
        sel_ce = nn.losses.cross_entropy(unary_for_sel + edge, labels, reduction="none")
        sel_loss = mx.where(has_valid, mx.sum(sel_ce * valid_w) / safe_denom, zero)
    else:
        raise ValueError(f"unknown loss_mode: {loss_mode!r}")

    total_loss = (base_weight * base_loss if base_weight > 0.0 else zero) + (
        sel_weight * sel_loss if sel_weight > 0.0 else zero
    )
    return total_loss, base_loss, sel_loss, l_std, e_std


def compute_topk_kl_loss(
    base_logits: mx.array,
    tk_ids: mx.array,
    tk_vals: mx.array,
    pos_w: mx.array,
    *,
    kd_temp: float = 1.0,
    fallback_ce: mx.array | None = None,
    fallback_valid: mx.array | None = None,
    narrow_low: int = NARROW_LOW,
    narrow_high: int = NARROW_HIGH,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[mx.array, mx.array]:
    """Compute top-K soft teacher KL(teacher_narrow || draft_narrow) over surviving narrow tokens.

    Maps teacher `tk_ids` into narrow vocab, masks out-of-narrow entries cleanly, and
    renormalizes the teacher distribution over surviving narrow top-K entries. When a
    position has zero surviving narrow teacher tokens, falls back to `fallback_ce` if
    `fallback_valid` is True; otherwise masks the position out with zero loss and gradient.

    Returns (kl_loss, active_mask).
    """
    tk_narrow, tk_valid = full_to_narrow_mx(
        tk_ids,
        narrow_low=narrow_low,
        narrow_high=narrow_high,
        vocab_size=vocab_size,
    )
    has_teacher = mx.any(tk_valid, axis=-1)
    inv_t = mx.array(1.0 / kd_temp, dtype=mx.float32)
    zero = mx.array(0.0, dtype=mx.float32)

    scaled_t = tk_vals.astype(mx.float32) * inv_t
    very_neg = mx.array(-1e30, dtype=mx.float32)
    t_max = mx.where(
        has_teacher[..., None],
        mx.max(mx.where(tk_valid, scaled_t, very_neg), axis=-1, keepdims=True),
        zero,
    )
    shifted_t = mx.where(tk_valid, scaled_t - t_max, zero)
    exp_t = mx.where(tk_valid, mx.exp(shifted_t), zero)
    sum_exp_t = mx.sum(exp_t, axis=-1, keepdims=True)
    safe_sum_exp_t = mx.where(has_teacher[..., None], sum_exp_t, mx.array(1.0, dtype=mx.float32))
    t_probs = exp_t / safe_sum_exp_t
    t_log_p = mx.where(tk_valid, shifted_t - mx.log(safe_sum_exp_t), zero)

    student_scaled = base_logits.astype(mx.float32) * inv_t
    log_p = student_scaled - mx.logsumexp(student_scaled, axis=-1, keepdims=True)
    gathered_log_p = mx.take_along_axis(log_p, tk_narrow, axis=-1)
    kl_pos = mx.sum(t_probs * (t_log_p - gathered_log_p), axis=-1) * mx.array(kd_temp * kd_temp, dtype=mx.float32)

    if fallback_ce is not None and fallback_valid is not None:
        use_fb = (~has_teacher) & fallback_valid
        slot_loss = mx.where(has_teacher, kl_pos, mx.where(use_fb, fallback_ce, zero))
        active = has_teacher | use_fb
    else:
        slot_loss = mx.where(has_teacher, kl_pos, zero)
        active = has_teacher

    eff_w = pos_w.astype(mx.float32) * active.astype(mx.float32)
    denom_raw = mx.sum(eff_w)
    has_any = denom_raw > 0.0
    safe_denom = mx.where(has_any, denom_raw, mx.array(1.0, dtype=mx.float32))
    kl_loss = mx.where(has_any, mx.sum(slot_loss * eff_w) / safe_denom, zero)
    return kl_loss, active & (pos_w > 0.0)


def compute_dflash_kd_loss(
    normed: mx.array,
    head_mx: mx.array,
    sel_proj_w: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    prev_ids: mx.array,
    tgt: mx.array,
    tgt_valid: mx.array,
    tk_ids: mx.array,
    tk_vals: mx.array,
    pos_w: mx.array,
    *,
    loss_mode: str = "top16",
    kl_mode: str = "base",
    kl_weight: float = 1.0,
    ce_weight: float = 0.0,
    sel_weight: float = 0.0,
    kd_temp: float = 1.0,
    detach_unary: bool = False,
    narrow_low: int = NARROW_LOW,
    narrow_high: int = NARROW_HIGH,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Compute DFlash2 soft top-K teacher KL + optional hard CE + optional selector edge loss.

    When `kl_mode="joint"`, top-K KL is computed against `base + edge_full` so the student
    conditions on `prev_id` via the bilinear candidate selector just like the teacher and
    verify tree; `kl_mode="base"` computes KL on unary `base` logits alone.

    Returns (total_loss, kl_loss, ce_loss, sel_loss, l_std, e_std).
    """
    if kl_mode not in ("base", "joint"):
        raise ValueError(f"unknown kl_mode: {kl_mode!r}")
    base = _linear(normed, head_mx).astype(mx.float32)
    zero = mx.array(0.0, dtype=mx.float32)

    tgt_valid_bool = tgt_valid.astype(mx.bool_)
    ce_w = pos_w.astype(mx.float32) * tgt_valid_bool.astype(mx.float32)
    ce_denom_raw = mx.sum(ce_w)
    has_ce = ce_denom_raw > 0.0
    safe_ce_denom = mx.where(has_ce, ce_denom_raw, mx.array(1.0, dtype=mx.float32))
    ce_base = nn.losses.cross_entropy(base, tgt, reduction="none")
    ce_loss = mx.where(has_ce, mx.sum(ce_base * ce_w) / safe_ce_denom, zero)

    v_dim = base.shape[-1]
    k_cands = min(TOP_K_CANDS, v_dim)
    if k_cands < v_dim:
        top_k = mx.stop_gradient(mx.argpartition(-base, kth=k_cands, axis=-1)[..., :k_cands])
    else:
        top_k = mx.stop_gradient(mx.broadcast_to(mx.arange(k_cands, dtype=mx.int32), base.shape[:-1] + (k_cands,)))

    sel = _linear(normed, sel_proj_w).astype(mx.float32)
    pred_v = sel_pred[prev_ids].astype(mx.float32)
    sel_pred_prod = sel * pred_v

    need_edge_full = (kl_mode == "joint") or (sel_weight > 0.0 and loss_mode == "full")
    edge_full = (
        (sel_pred_prod.astype(normed.dtype) @ sel_succ_narrow.astype(normed.dtype).T).astype(mx.float32)
        if need_edge_full
        else None
    )
    joint_logits = (base + edge_full) if edge_full is not None else None

    if kl_mode == "joint":
        assert joint_logits is not None
        kl_logits = joint_logits
        kl_fallback_ce = nn.losses.cross_entropy(joint_logits, tgt, reduction="none")
    else:
        kl_logits = base
        kl_fallback_ce = ce_base

    kl_loss, kl_active = compute_topk_kl_loss(
        kl_logits,
        tk_ids,
        tk_vals,
        pos_w,
        kd_temp=kd_temp,
        fallback_ce=kl_fallback_ce,
        fallback_valid=tgt_valid_bool,
        narrow_low=narrow_low,
        narrow_high=narrow_high,
        vocab_size=vocab_size,
    )

    # Per-position std over uninjected top-16 candidates (matches TreePolicy per-position softmax).
    unary_rt = mx.take_along_axis(base, top_k, axis=-1)
    succ_rt = sel_succ_narrow[top_k].astype(mx.float32)
    edge_rt = mx.sum(sel_pred_prod[..., None, :] * succ_rt, axis=-1)

    scale_mask = (kl_active | (tgt_valid_bool & (pos_w > 0.0))).astype(mx.float32)
    n_scale = mx.sum(scale_mask)
    has_scale = n_scale > 0.0
    safe_n = mx.where(has_scale, n_scale, mx.array(1.0, dtype=mx.float32))
    eps_var = mx.array(1e-12, dtype=mx.float32)
    u_var = mx.mean((unary_rt - mx.mean(unary_rt, axis=-1, keepdims=True)) ** 2, axis=-1)
    e_var = mx.mean((edge_rt - mx.mean(edge_rt, axis=-1, keepdims=True)) ** 2, axis=-1)
    l_std = mx.where(has_scale, mx.sum(mx.sqrt(u_var + eps_var) * scale_mask) / safe_n, zero)
    e_std = mx.where(has_scale, mx.sum(mx.sqrt(e_var + eps_var) * scale_mask) / safe_n, zero)

    if sel_weight > 0.0:
        if loss_mode == "full":
            assert joint_logits is not None
            joint_ce = nn.losses.cross_entropy(joint_logits, tgt, reduction="none")
            sel_loss = mx.where(has_ce, mx.sum(joint_ce * ce_w) / safe_ce_denom, zero)
        elif loss_mode == "top16":
            tgt_exp = tgt[..., None]
            in_top = mx.any(top_k == tgt_exp, axis=-1, keepdims=True)
            cands = mx.where(in_top, top_k, mx.concatenate([tgt_exp, top_k[..., :-1]], axis=-1))
            labels = mx.argmax((cands == tgt_exp).astype(mx.int32), axis=-1)
            unary = mx.take_along_axis(base, cands, axis=-1)
            succ_v = sel_succ_narrow[cands].astype(mx.float32)
            edge = mx.sum(sel_pred_prod[..., None, :] * succ_v, axis=-1)
            unary_for_sel = mx.stop_gradient(unary) if detach_unary else unary
            sel_ce = nn.losses.cross_entropy(unary_for_sel + edge, labels, reduction="none")
            sel_loss = mx.where(has_ce, mx.sum(sel_ce * ce_w) / safe_ce_denom, zero)
        else:
            raise ValueError(f"unknown loss_mode: {loss_mode!r}")
    else:
        sel_loss = zero

    total_loss = (
        (kl_weight * kl_loss if kl_weight > 0.0 else zero)
        + (ce_weight * ce_loss if ce_weight > 0.0 else zero)
        + (sel_weight * sel_loss if sel_weight > 0.0 else zero)
    )
    return total_loss, kl_loss, ce_loss, sel_loss, l_std, e_std


def compute_top16_selector_loss(
    normed: mx.array,
    head_mx: mx.array,
    sel_proj_w: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    prev_ids: mx.array,
    tgt: mx.array,
    valid_w: mx.array,
    base_weight: float = 0.25,
    sel_weight: float = 1.0,
    detach_unary: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Top-16 candidate-restricted selector loss helper."""
    return compute_dflash_loss(
        normed,
        head_mx,
        sel_proj_w,
        sel_pred,
        sel_succ_narrow,
        prev_ids,
        tgt,
        valid_w,
        loss_mode="top16",
        base_weight=base_weight,
        sel_weight=sel_weight,
        detach_unary=detach_unary,
    )


def eval_seqs(
    model: DFlash2Model,
    seqs: GdexDataset | MultiGdexDataset | Sequence[tuple[int, np.ndarray, np.ndarray]],
    embed_mx: mx.array,
    head_mx: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    cos_tbl: mx.array,
    sin_tbl: mx.array,
    anchors_per_seq: int,
    *,
    compute_dtype=None,
    indices: Sequence[int] | None = None,
) -> dict[str, object]:
    """Evaluate top-16 candidate selection + selector edge scoring (narrow-vocab and top-16 CE)."""
    if not seqs or (indices is not None and not indices):
        return {
            "base_ce": 0.0,
            "full_ce": 0.0,
            "sel_ce": 0.0,
            "top16_rec": 0.0,
            "accs": [0.0] * PROPOSALS,
            "l_std": 0.0,
            "e_std": 0.0,
            "anchors": 0,
        }
    dt = compute_dtype if compute_dtype is not None else mx.float32
    mask_emb = embed_mx[MASK_ID].astype(dt)
    tot_base = 0.0
    tot_full = 0.0
    tot_sel = 0.0
    tot_rec = 0
    tot_cnt = 0
    used_anchors = 0
    l_std_wsum = 0.0
    e_std_wsum = 0.0
    hits = [0] * PROPOSALS
    cnts = [0] * PROPOSALS

    seq_iter = (seqs[int(i)] for i in indices) if indices is not None else seqs
    for prompt_len, ids, caps_u16 in seq_iter:
        max_a = len(ids) - BLOCK + 1
        start_a = max(1, prompt_len)
        if max_a <= start_a:
            continue
        anchors = np.linspace(start_a, max_a - 1, num=min(anchors_per_seq, max_a - start_a), dtype=np.int32)
        used_anchors += len(anchors)
        caps_mx = bf16_u16_to_mx(caps_u16).astype(dt)
        anc_emb = embed_mx[mx.array(ids[anchors])].astype(dt)
        anc_pos = mx.array(anchors, dtype=mx.int32)
        normed = model.forward_seq(caps_mx, anc_emb, mask_emb, anc_pos, cos_tbl, sin_tbl)
        prev_ids_mx = mx.array(np.stack([ids[anchors + p] for p in range(PROPOSALS)], axis=1).astype(np.int32))

        targets = np.full((len(anchors), PROPOSALS), -1, dtype=np.int32)
        for bi, a in enumerate(anchors):
            for p in range(PROPOSALS):
                targets[bi, p] = to_narrow_target(int(ids[a + 1 + p]))
        valid = targets >= 0
        safe_t = np.where(valid, targets, 0)
        tgt_mx = mx.array(safe_t, dtype=mx.int32)
        valid_mx = mx.array(valid.astype(np.float32))

        # Runtime decision rule: top-16 on base logits, then rerank with edge scores.
        base = _linear(normed, head_mx).astype(mx.float32)
        k_cands = min(TOP_K_CANDS, base.shape[-1])
        top16 = (
            mx.argpartition(-base, kth=k_cands, axis=-1)[..., :k_cands]
            if k_cands < base.shape[-1]
            else mx.broadcast_to(mx.arange(k_cands, dtype=mx.int32), base.shape[:-1] + (k_cands,))
        )
        in_top16 = mx.any(top16 == tgt_mx[..., None], axis=-1)
        unary_rt = mx.take_along_axis(base, top16, axis=-1)
        sel = _linear(normed, model.sel_proj.weight).astype(mx.float32)
        pred_v = sel_pred[prev_ids_mx].astype(mx.float32)
        succ_rt = sel_succ_narrow[top16].astype(mx.float32)
        edge_rt = mx.sum((sel * pred_v)[..., None, :] * succ_rt, axis=-1)
        best_slot = mx.argmax(unary_rt + edge_rt, axis=-1, keepdims=True)
        preds = mx.take_along_axis(top16, best_slot, axis=-1)[..., 0]

        _, b_loss, top16_loss, l_s, e_s = compute_top16_selector_loss(
            normed, head_mx, model.sel_proj.weight, sel_pred, sel_succ_narrow, prev_ids_mx, tgt_mx, valid_mx
        )
        _, _, full_loss, _, _ = compute_dflash_loss(
            normed,
            head_mx,
            model.sel_proj.weight,
            sel_pred,
            sel_succ_narrow,
            prev_ids_mx,
            tgt_mx,
            valid_mx,
            loss_mode="full",
            base_weight=0.0,
            sel_weight=1.0,
        )
        mx.eval(preds, in_top16, b_loss, top16_loss, full_loss, l_s, e_s)

        n_val = int(valid.sum())
        if n_val > 0:
            tot_base += float(b_loss.item()) * n_val
            tot_full += float(full_loss.item()) * n_val
            tot_sel += float(top16_loss.item()) * n_val
            l_std_wsum += float(l_s.item()) * n_val
            e_std_wsum += float(e_s.item()) * n_val
        tot_rec += int((np.array(in_top16) & valid).sum())
        tot_cnt += n_val

        preds_np = np.array(preds)
        for p in range(PROPOSALS):
            vm = valid[:, p]
            hits[p] += int((preds_np[:, p][vm] == targets[:, p][vm]).sum())
            cnts[p] += int(vm.sum())

    return {
        "base_ce": tot_base / max(1, tot_cnt),
        "full_ce": tot_full / max(1, tot_cnt),
        "sel_ce": tot_sel / max(1, tot_cnt),
        "top16_rec": tot_rec / max(1, tot_cnt),
        "accs": [hits[p] / max(1, cnts[p]) for p in range(PROPOSALS)],
        "l_std": l_std_wsum / max(1, tot_cnt),
        "e_std": e_std_wsum / max(1, tot_cnt),
        "anchors": used_anchors,
    }


def eval_kd_seqs(
    model: DFlash2Model,
    seqs: Q4kdDataset | Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    embed_mx: mx.array,
    head_mx: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    cos_tbl: mx.array,
    sin_tbl: mx.array,
    anchors_per_seq: int,
    *,
    compute_dtype=None,
    indices: Sequence[int] | None = None,
    kd_temp: float = 1.0,
    min_ctx: int = Q4KD_DEFAULT_MIN_CTX,
    assistant_only: bool = True,
) -> dict[str, object]:
    """Evaluate q4kd-v1 documents on soft top-K KL, hard CE, full/top16 selector CE, and p0..6 top-1."""
    if not seqs or (indices is not None and not indices):
        return {
            "kl": 0.0,
            "joint_kl": 0.0,
            "base_ce": 0.0,
            "full_ce": 0.0,
            "sel_ce": 0.0,
            "top16_rec": 0.0,
            "accs": [0.0] * PROPOSALS,
            "l_std": 0.0,
            "e_std": 0.0,
            "anchors": 0,
        }
    dt = compute_dtype if compute_dtype is not None else mx.float32
    mask_emb = embed_mx[MASK_ID].astype(dt)
    tot_kl = 0.0
    tot_jkl = 0.0
    tot_kl_cnt = 0
    tot_base = 0.0
    tot_full = 0.0
    tot_sel = 0.0
    tot_rec = 0
    tot_cnt = 0
    used_anchors = 0
    l_std_wsum = 0.0
    e_std_wsum = 0.0
    hits = [0] * PROPOSALS
    cnts = [0] * PROPOSALS

    seq_iter = (seqs[int(i)] for i in indices) if indices is not None else seqs
    for _tag, ids, caps_u16, tk_ids_u32, tk_vals_f16 in seq_iter:
        max_a = len(ids) - BLOCK + 1
        start_a = find_kd_start_anchor(ids, min_ctx=min_ctx, assistant_only=assistant_only)
        if max_a <= start_a:
            continue
        anchors = np.linspace(start_a, max_a - 1, num=min(anchors_per_seq, max_a - start_a), dtype=np.int32)
        used_anchors += len(anchors)
        caps_mx = bf16_u16_to_mx(caps_u16[: int(anchors.max())]).astype(dt)
        anc_emb = embed_mx[mx.array(ids[anchors])].astype(dt)
        anc_pos = mx.array(anchors, dtype=mx.int32)
        normed = model.forward_seq(caps_mx, anc_emb, mask_emb, anc_pos, cos_tbl, sin_tbl)

        pos_idx = anchors[:, None] + np.arange(PROPOSALS, dtype=np.int32)[None, :]
        prev_ids_mx = mx.array(ids[pos_idx].astype(np.int32))
        targets = map_narrow_targets_np(ids[pos_idx + 1])
        valid = targets >= 0
        safe_t = np.where(valid, targets, 0)
        tgt_mx = mx.array(safe_t, dtype=mx.int32)
        valid_mx = mx.array(valid.astype(np.float32))
        valid_bool_mx = mx.array(valid)
        tk_ids_mx = mx.array(tk_ids_u32[pos_idx].astype(np.int32))
        tk_vals_mx = mx.array(tk_vals_f16[pos_idx].astype(np.float32))
        ones_pos = mx.ones((len(anchors), PROPOSALS), dtype=mx.float32)

        # Runtime decision rule: top-16 on base logits, then rerank with edge scores.
        base = _linear(normed, head_mx).astype(mx.float32)
        ce_base = nn.losses.cross_entropy(base, tgt_mx, reduction="none")
        kl_loss, kl_active = compute_topk_kl_loss(
            base,
            tk_ids_mx,
            tk_vals_mx,
            ones_pos,
            kd_temp=kd_temp,
            fallback_ce=ce_base,
            fallback_valid=valid_bool_mx,
        )
        k_cands = min(TOP_K_CANDS, base.shape[-1])
        top16 = (
            mx.argpartition(-base, kth=k_cands, axis=-1)[..., :k_cands]
            if k_cands < base.shape[-1]
            else mx.broadcast_to(mx.arange(k_cands, dtype=mx.int32), base.shape[:-1] + (k_cands,))
        )
        in_top16 = mx.any(top16 == tgt_mx[..., None], axis=-1)
        unary_rt = mx.take_along_axis(base, top16, axis=-1)
        sel = _linear(normed, model.sel_proj.weight).astype(mx.float32)
        pred_v = sel_pred[prev_ids_mx].astype(mx.float32)
        sel_pred_prod = sel * pred_v
        edge_full = (sel_pred_prod.astype(dt) @ sel_succ_narrow.astype(dt).T).astype(mx.float32)
        joint_logits = base + edge_full
        joint_ce_pos = nn.losses.cross_entropy(joint_logits, tgt_mx, reduction="none")
        jkl_loss, _ = compute_topk_kl_loss(
            joint_logits,
            tk_ids_mx,
            tk_vals_mx,
            ones_pos,
            kd_temp=kd_temp,
            fallback_ce=joint_ce_pos,
            fallback_valid=valid_bool_mx,
        )
        succ_rt = sel_succ_narrow[top16].astype(mx.float32)
        edge_rt = mx.sum(sel_pred_prod[..., None, :] * succ_rt, axis=-1)
        best_slot = mx.argmax(unary_rt + edge_rt, axis=-1, keepdims=True)
        preds = mx.take_along_axis(top16, best_slot, axis=-1)[..., 0]

        _, b_loss, top16_loss, l_s, e_s = compute_top16_selector_loss(
            normed, head_mx, model.sel_proj.weight, sel_pred, sel_succ_narrow, prev_ids_mx, tgt_mx, valid_mx
        )
        denom_val = mx.sum(valid_mx)
        full_loss = mx.where(
            denom_val > 0.0,
            mx.sum(joint_ce_pos * valid_mx) / mx.where(denom_val > 0.0, denom_val, mx.array(1.0, dtype=mx.float32)),
            mx.array(0.0, dtype=mx.float32),
        )
        mx.eval(preds, in_top16, kl_loss, jkl_loss, kl_active, b_loss, top16_loss, full_loss, l_s, e_s)

        n_kl = int(np.array(kl_active).sum())
        if n_kl > 0:
            tot_kl += float(kl_loss.item()) * n_kl
            tot_jkl += float(jkl_loss.item()) * n_kl
            tot_kl_cnt += n_kl
        n_val = int(valid.sum())
        if n_val > 0:
            tot_base += float(b_loss.item()) * n_val
            tot_full += float(full_loss.item()) * n_val
            tot_sel += float(top16_loss.item()) * n_val
            l_std_wsum += float(l_s.item()) * n_val
            e_std_wsum += float(e_s.item()) * n_val
        tot_rec += int((np.array(in_top16) & valid).sum())
        tot_cnt += n_val

        preds_np = np.array(preds)
        for p in range(PROPOSALS):
            vm = valid[:, p]
            hits[p] += int((preds_np[:, p][vm] == targets[:, p][vm]).sum())
            cnts[p] += int(vm.sum())

    return {
        "kl": tot_kl / max(1, tot_kl_cnt),
        "joint_kl": tot_jkl / max(1, tot_kl_cnt),
        "base_ce": tot_base / max(1, tot_cnt),
        "full_ce": tot_full / max(1, tot_cnt),
        "sel_ce": tot_sel / max(1, tot_cnt),
        "top16_rec": tot_rec / max(1, tot_cnt),
        "accs": [hits[p] / max(1, cnts[p]) for p in range(PROPOSALS)],
        "l_std": l_std_wsum / max(1, tot_cnt),
        "e_std": e_std_wsum / max(1, tot_cnt),
        "anchors": used_anchors,
    }


def resolve_training_mode(args: argparse.Namespace) -> tuple[bool, float, float, float]:
    """Resolve GDEX vs q4kd-v1 mode and loss weights: returns (is_kd, kl_w, base_or_ce_w, sel_w)."""
    has_gdex = bool(getattr(args, "data", None))
    has_kd = getattr(args, "kd_dir", None) is not None
    if has_gdex and has_kd:
        raise ValueError("specify only one of --data (GDEX v1) or --kd-dir (q4kd-v1)")
    if not has_gdex and not has_kd:
        raise ValueError("one of --data (GDEX v1) or --kd-dir (q4kd-v1) is required")
    kl_w = getattr(args, "kl_weight", None)
    ce_w = getattr(args, "ce_weight", None)
    base_w = getattr(args, "base_weight", None)
    sel_w = getattr(args, "sel_weight", None)
    if has_kd:
        if base_w is not None:
            raise ValueError("use --ce-weight (not --base-weight) with --kd-dir")
        return (
            True,
            1.0 if kl_w is None else float(kl_w),
            0.0 if ce_w is None else float(ce_w),
            0.0 if sel_w is None else float(sel_w),
        )
    if kl_w is not None or ce_w is not None:
        raise ValueError("--kl-weight and --ce-weight are only valid with --kd-dir")
    return (
        False,
        0.0,
        0.0 if base_w is None else float(base_w),
        1.0 if sel_w is None else float(sel_w),
    )


def validate_args(args: argparse.Namespace) -> None:
    """Validate CLI hyperparameters (stdlib-only, testable without MLX/NumPy)."""
    is_kd, kl_w, ce_or_base_w, sel_w = resolve_training_mode(args)
    kd_temp = getattr(args, "kd_temp", 1.0)
    float_fields = (
        ("lr", args.lr),
        ("warmup_frac", args.warmup_frac),
        ("kl_weight", kl_w),
        ("ce_weight" if is_kd else "base_weight", ce_or_base_w),
        ("sel_weight", sel_w),
        ("kd_temp", kd_temp),
        ("scale_reg", args.scale_reg),
        ("anchor_reg", args.anchor_reg),
        ("pos_decay", args.pos_decay),
        ("soup_alpha", args.soup_alpha),
        ("eval_frac", args.eval_frac),
    )
    for name, val in float_fields:
        if not math.isfinite(val):
            raise ValueError(f"--{name.replace('_', '-')} must be finite, got {val}")
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.lr <= 0.0:
        raise ValueError("--lr must be > 0")
    if not (0.0 <= args.warmup_frac < 1.0):
        raise ValueError("--warmup-frac must be in [0, 1)")
    if is_kd:
        if kl_w < 0.0 or ce_or_base_w < 0.0 or sel_w < 0.0 or (kl_w == 0.0 and ce_or_base_w == 0.0 and sel_w == 0.0):
            raise ValueError("--kl-weight, --ce-weight, and --sel-weight must be non-negative with at least one > 0")
        if kd_temp <= 0.0:
            raise ValueError("--kd-temp must be > 0")
    elif ce_or_base_w < 0.0 or sel_w < 0.0 or (ce_or_base_w == 0.0 and sel_w == 0.0):
        raise ValueError("--base-weight and --sel-weight must be non-negative with at least one > 0")
    if args.detach_unary and args.loss_mode != "top16":
        raise ValueError("--detach-unary is only valid with --loss-mode top16")
    if args.scale_reg < 0.0 or args.anchor_reg < 0.0:
        raise ValueError("--scale-reg and --anchor-reg must be >= 0")
    if args.pos_decay <= 0.0:
        raise ValueError("--pos-decay must be > 0")
    if args.anchors_per_seq < 1:
        raise ValueError("--anchors-per-seq must be >= 1")
    if not (0.0 < args.soup_alpha <= 1.0):
        raise ValueError("--soup-alpha must be in (0, 1]")
    if not (0.0 <= args.eval_frac < 1.0):
        raise ValueError("--eval-frac must be in [0, 1)")


def _compute_per_seq_stock_scales(
    model: DFlash2Model,
    seqs: GdexDataset | MultiGdexDataset | Q4kdDataset,
    indices: Sequence[int],
    embed_mx: mx.array,
    head_mx: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    cos_tbl: mx.array,
    sin_tbl: mx.array,
    anchors_per_seq: int,
    compute_dtype,
    *,
    min_ctx: int = Q4KD_DEFAULT_MIN_CTX,
    assistant_only: bool = True,
) -> dict[int, tuple[float, float]]:
    """Precompute each training sequence's stock per-position (l_std, e_std) for `--scale-reg`."""
    mask_emb = embed_mx[MASK_ID].astype(compute_dtype)
    scales: dict[int, tuple[float, float]] = {}
    is_kd = isinstance(seqs, Q4kdDataset)
    for seq_idx in indices:
        if is_kd:
            _, ids, caps_u16, _, _ = seqs[seq_idx]
            start_a = find_kd_start_anchor(ids, min_ctx=min_ctx, assistant_only=assistant_only)
        else:
            prompt_len, ids, caps_u16 = seqs[seq_idx]
            start_a = max(1, prompt_len)
        max_a = len(ids) - BLOCK + 1
        if max_a <= start_a:
            continue
        anchors = np.linspace(start_a, max_a - 1, num=min(anchors_per_seq, max_a - start_a), dtype=np.int32)
        caps_mx = bf16_u16_to_mx(caps_u16[: int(anchors.max())]).astype(compute_dtype)
        anc_emb = embed_mx[mx.array(ids[anchors])].astype(compute_dtype)
        anc_pos = mx.array(anchors, dtype=mx.int32)
        pos_idx = anchors[:, None] + np.arange(PROPOSALS, dtype=np.int32)[None, :]
        prev_ids_mx = mx.array(ids[pos_idx].astype(np.int32))
        targets = map_narrow_targets_np(ids[pos_idx + 1])
        valid_mx = mx.array((targets >= 0).astype(np.float32))
        tgt_mx = mx.array(np.where(targets >= 0, targets, 0), dtype=mx.int32)
        normed = model.forward_seq(caps_mx, anc_emb, mask_emb, anc_pos, cos_tbl, sin_tbl)
        _, _, _, l_s, e_s = compute_top16_selector_loss(
            normed, head_mx, model.sel_proj.weight, sel_pred, sel_succ_narrow, prev_ids_mx, tgt_mx, valid_mx
        )
        mx.eval(l_s, e_s)
        scales[seq_idx] = (float(l_s.item()), float(e_s.item()))
    return scales


def _format_eval(prefix: str, ev: dict[str, object]) -> str:
    kl_part = f"kl={ev['kl']:.4f} " if "kl" in ev else ""
    jkl_part = f"joint_kl={ev['joint_kl']:.4f} " if "joint_kl" in ev else ""
    return (
        f"{prefix} {kl_part}{jkl_part}base_ce={ev['base_ce']:.4f} full_ce={ev['full_ce']:.4f} "
        f"top16_ce={ev['sel_ce']:.4f} top16_rec={100 * ev['top16_rec']:.2f}% "
        f"l_std={ev['l_std']:.2f} e_std={ev['e_std']:.2f} "
        f"p0..6 top1={[round(100 * a, 1) for a in ev['accs']]}%"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", type=Path, required=True, help="Stock DFlash2 model.safetensors")
    ap.add_argument("--io", type=Path, required=True, help="target_io.safetensors from `draft_export io`")
    ap.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=None,
        help="One or more GDEX v1 files from `draft_export data`",
    )
    ap.add_argument(
        "--kd-dir",
        type=Path,
        default=None,
        help="q4kd-v1 dataset directory exported by `tools/extract_kd`",
    )
    ap.add_argument(
        "--exclude-prefix",
        action="append",
        default=None,
        help="Document tag prefix(es) to exclude in --kd-dir mode (default: onpolicy_bench_, onpolicy_heldout_)",
    )
    ap.add_argument(
        "--assistant-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="KD mode: start anchor sampling after Qwen4 assistant turn header when present (default: True)",
    )
    ap.add_argument("--out", type=Path, default=Path("out_draft"), help="Output directory for model.safetensors")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.05, help="Linear LR warmup fraction of optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=4, help="Cross-prompt gradient accumulation micro-steps")
    ap.add_argument(
        "--loss-mode",
        choices=("full", "top16"),
        default="full",
        help="full: joint narrow-vocab CE(base+edge); top16: candidate-restricted top-16 selector CE",
    )
    ap.add_argument(
        "--base-weight",
        type=float,
        default=None,
        help="GDEX mode: extra weight on marginal narrow-vocab base CE (default: 0.0)",
    )
    ap.add_argument(
        "--kl-mode",
        choices=("joint", "base"),
        default="joint",
        help="KD mode: joint computes KL(teacher || base+edge_full); base computes KL(teacher || base)",
    )
    ap.add_argument(
        "--kl-weight",
        type=float,
        default=None,
        help="KD mode: weight on soft top-K teacher KL loss (default: 1.0)",
    )
    ap.add_argument(
        "--ce-weight",
        type=float,
        default=None,
        help="KD mode: weight on hard narrow-vocab CE loss (default: 0.0)",
    )
    ap.add_argument(
        "--sel-weight",
        type=float,
        default=None,
        help="Weight on selector CE (`full` or `top16`; default: 1.0 for --data, 0.0 for --kd-dir)",
    )
    ap.add_argument(
        "--kd-temp",
        type=float,
        default=1.0,
        help="KD mode: softmax temperature for teacher/student KL divergence (default: 1.0)",
    )
    ap.add_argument(
        "--detach-unary",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stop gradient through unary logits in top16 selector CE",
    )
    ap.add_argument(
        "--freeze-sel-proj",
        action="store_true",
        help="Keep candidate_selector.hidden_projection.weight frozen",
    )
    ap.add_argument(
        "--scale-reg",
        type=float,
        default=0.0,
        help="Optional quadratic penalty keeping each prompt's per-position (l_std, e_std) near its stock scale",
    )
    ap.add_argument(
        "--anchor-reg",
        type=float,
        default=0.0,
        help="Optional L2 penalty toward initial stock weights",
    )
    ap.add_argument(
        "--pos-decay", type=float, default=0.65, help="Per-proposal-position weight decay factor (e.g. 0.65 or 1.0)"
    )
    ap.add_argument(
        "--soup-alpha",
        type=float,
        default=1.0,
        help="Weight interpolation factor with stock weights before final eval and export (1.0 = pure FT, 0.5 = soup)",
    )
    ap.add_argument("--dtype", choices=("bf16", "f32"), default="bf16", help="Activation/GEMM compute dtype")
    ap.add_argument(
        "--af4g32-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simulate runtime AF4G32 quantization on frozen narrow LM head",
    )
    ap.add_argument("--anchors-per-seq", type=int, default=16)
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20, help="Log train metrics every N optimizer steps")
    ap.add_argument("--verify-only", action="store_true", help="Only run baseline eval (no weight updates)")
    args = ap.parse_args()

    try:
        validate_args(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if mx is None or np is None:
        raise SystemExit("mlx and numpy are required; run with `uv run tools/draft_train/train_dflash2_mlx.py`")

    is_kd, kl_w, ce_or_base_w, sel_w = resolve_training_mode(args)
    exclude_prefixes = tuple(args.exclude_prefix) if args.exclude_prefix is not None else Q4KD_DEFAULT_EXCLUDE_PREFIXES
    compute_dtype = mx.bfloat16 if args.dtype == "bf16" else mx.float32
    pos_w_np = np.array([args.pos_decay**p for p in range(PROPOSALS)], dtype=np.float32)
    pos_w_np /= float(pos_w_np.mean())

    dataset_ctx = load_q4kd(args.kd_dir, exclude_prefixes=exclude_prefixes) if is_kd else load_gdex_many(args.data)
    with dataset_ctx as seqs:
        if not seqs:
            raise SystemExit("empty dataset")
        max_len = max((e.length if is_kd else e.total_len) for e in seqs.entries) + BLOCK
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(seqs))
        n_eval = (
            min(len(seqs) - 1, max(1, round(len(seqs) * args.eval_frac)))
            if (args.eval_frac > 0.0 and len(seqs) > 1)
            else 0
        )
        eval_indices = [int(i) for i in order[:n_eval]]
        train_indices = [int(i) for i in order[n_eval:]] if n_eval < len(seqs) else list(range(len(seqs)))

        if is_kd:
            assert isinstance(seqs, Q4kdDataset)
            print(
                f"Loaded {len(seqs)} q4kd-v1 docs from {args.kd_dir} "
                f"(excluded={seqs.excluded_docs}, top_k={seqs.top_k}, train={len(train_indices)}, "
                f"eval={len(eval_indices)}, max_len={max_len}, kl_mode={args.kl_mode}, kl_w={kl_w}, "
                f"ce_w={ce_or_base_w}, sel_w={sel_w}, kd_temp={args.kd_temp}, loss_mode={args.loss_mode}, "
                f"assistant_only={args.assistant_only}, pos_decay={args.pos_decay}, dtype={args.dtype}, "
                f"af4g32_head={args.af4g32_head}, grad_accum={args.grad_accum}, scale_reg={args.scale_reg}, "
                f"anchor_reg={args.anchor_reg}, soup_alpha={args.soup_alpha})"
            )
        else:
            print(
                f"Loaded {len(seqs)} seqs from {len(args.data)} file(s) "
                f"(train={len(train_indices)}, eval={len(eval_indices)}, max_len={max_len}, "
                f"loss_mode={args.loss_mode}, pos_decay={args.pos_decay}, dtype={args.dtype}, "
                f"af4g32_head={args.af4g32_head}, grad_accum={args.grad_accum}, "
                f"scale_reg={args.scale_reg}, anchor_reg={args.anchor_reg}, soup_alpha={args.soup_alpha})"
            )

        io_tensors = read_safetensors_bf16(args.io)
        embed_mx = bf16_u16_to_mx(io_tensors["embed_tokens"])
        head_mx = bf16_u16_to_mx(io_tensors["narrow_head"]).astype(compute_dtype)
        if args.af4g32_head:
            head_mx = quantize_af4g32_dequant(head_mx).astype(compute_dtype)

        model = DFlash2Model()
        raw_orig = load_weights_into(model, args.draft)
        sel_pred, sel_succ_narrow = load_selector_codebooks(raw_orig)
        sel_succ_narrow = sel_succ_narrow.astype(compute_dtype)
        cos_tbl, sin_tbl = precompute_rope(max_len)
        mx.eval(model.parameters(), embed_mx, head_mx, sel_pred, sel_succ_narrow)

        ev_indices = eval_indices if eval_indices else train_indices

        def run_eval() -> dict[str, object]:
            if is_kd:
                assert isinstance(seqs, Q4kdDataset)
                return eval_kd_seqs(
                    model,
                    seqs,
                    embed_mx,
                    head_mx,
                    sel_pred,
                    sel_succ_narrow,
                    cos_tbl,
                    sin_tbl,
                    args.anchors_per_seq,
                    compute_dtype=compute_dtype,
                    indices=ev_indices,
                    kd_temp=args.kd_temp,
                    assistant_only=args.assistant_only,
                )
            return eval_seqs(
                model,
                seqs,
                embed_mx,
                head_mx,
                sel_pred,
                sel_succ_narrow,
                cos_tbl,
                sin_tbl,
                args.anchors_per_seq,
                compute_dtype=compute_dtype,
                indices=ev_indices,
            )

        base_ev = run_eval()
        if base_ev["anchors"] == 0:
            raise SystemExit("no usable eval anchors (sequences shorter than minimum context + 8)")
        print(_format_eval("baseline eval", base_ev))
        if args.verify_only:
            return

        mask_emb = embed_mx[MASK_ID].astype(compute_dtype)
        if args.freeze_sel_proj:
            model.sel_proj.freeze()
        seq_stock_scales = (
            _compute_per_seq_stock_scales(
                model,
                seqs,
                train_indices,
                embed_mx,
                head_mx,
                sel_pred,
                sel_succ_narrow,
                cos_tbl,
                sin_tbl,
                args.anchors_per_seq,
                compute_dtype,
                assistant_only=args.assistant_only,
            )
            if args.scale_reg > 0.0
            else {}
        )
        init_params = (
            tree_map(lambda p: mx.stop_gradient(mx.array(p)), model.trainable_parameters())
            if args.anchor_reg > 0.0
            else None
        )

        if is_kd:

            def kd_loss_fn(
                m: DFlash2Model,
                caps_mx: mx.array,
                anc_emb: mx.array,
                anc_pos: mx.array,
                prev_ids: mx.array,
                tgt: mx.array,
                tgt_valid: mx.array,
                tk_ids: mx.array,
                tk_vals: mx.array,
                pos_w: mx.array,
                ref_l_std: mx.array,
                ref_e_std: mx.array,
            ):
                normed = m.forward_seq(caps_mx, anc_emb, mask_emb, anc_pos, cos_tbl, sin_tbl)
                total, kl_l, ce_l, sel_l, l_s, e_s = compute_dflash_kd_loss(
                    normed,
                    head_mx,
                    m.sel_proj.weight,
                    sel_pred,
                    sel_succ_narrow,
                    prev_ids,
                    tgt,
                    tgt_valid,
                    tk_ids,
                    tk_vals,
                    pos_w,
                    loss_mode=args.loss_mode,
                    kl_mode=args.kl_mode,
                    kl_weight=kl_w,
                    ce_weight=ce_or_base_w,
                    sel_weight=sel_w,
                    kd_temp=args.kd_temp,
                    detach_unary=args.detach_unary,
                )
                if args.scale_reg > 0.0:
                    has_valid = ((l_s > 0.0) | (e_s > 0.0)).astype(mx.float32)
                    total = total + has_valid * args.scale_reg * ((l_s - ref_l_std) ** 2 + (e_s - ref_e_std) ** 2)
                if init_params is not None and args.anchor_reg > 0.0:
                    total = total + args.anchor_reg * l2_anchor_penalty(m.trainable_parameters(), init_params)
                return total, (kl_l, ce_l, sel_l, l_s, e_s)

            kd_loss_and_grad = nn.value_and_grad(model, kd_loss_fn)
            kd_start_anchors: dict[int, int] = {}
            for i in train_indices:
                e = seqs.entries[i]
                raw_ids = (
                    seqs._tokens_mm[e.start : e.start + e.length]
                    if (e.length > 0 and seqs._tokens_mm is not None)
                    else ()
                )
                kd_start_anchors[i] = find_kd_start_anchor(raw_ids, assistant_only=args.assistant_only)
            usable_train = sum(1 for i in train_indices if seqs.entries[i].length - BLOCK + 1 > kd_start_anchors[i])
        else:

            def gdex_loss_fn(
                m: DFlash2Model,
                caps_mx: mx.array,
                anc_emb: mx.array,
                anc_pos: mx.array,
                prev_ids: mx.array,
                tgt: mx.array,
                w: mx.array,
                ref_l_std: mx.array,
                ref_e_std: mx.array,
            ):
                normed = m.forward_seq(caps_mx, anc_emb, mask_emb, anc_pos, cos_tbl, sin_tbl)
                total, base_l, sel_l, l_s, e_s = compute_dflash_loss(
                    normed,
                    head_mx,
                    m.sel_proj.weight,
                    sel_pred,
                    sel_succ_narrow,
                    prev_ids,
                    tgt,
                    w,
                    loss_mode=args.loss_mode,
                    base_weight=ce_or_base_w,
                    sel_weight=sel_w,
                    detach_unary=args.detach_unary,
                )
                if args.scale_reg > 0.0:
                    has_valid = (mx.sum(w) > 0.0).astype(mx.float32)
                    total = total + has_valid * args.scale_reg * ((l_s - ref_l_std) ** 2 + (e_s - ref_e_std) ** 2)
                if init_params is not None and args.anchor_reg > 0.0:
                    total = total + args.anchor_reg * l2_anchor_penalty(m.trainable_parameters(), init_params)
                return total, (base_l, sel_l, l_s, e_s)

            gdex_loss_and_grad = nn.value_and_grad(model, gdex_loss_fn)
            usable_train = sum(
                1 for i in train_indices if seqs.entries[i].total_len - BLOCK + 1 > max(1, seqs.entries[i].prompt_len)
            )

        if usable_train == 0:
            raise SystemExit("no usable training anchors (sequences shorter than minimum context + 8)")
        steps_per_epoch = math.ceil(usable_train / args.grad_accum)
        total_opt_steps = args.epochs * steps_per_epoch
        lr_sched = make_lr_schedule(args.lr, total_opt_steps, args.warmup_frac)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01, bias_correction=True)
        train_sel_label = "full_ce" if args.loss_mode == "full" else "top16_ce"

        opt_step = 0
        for epoch in range(args.epochs):
            ep_loss = 0.0
            ep_kl = 0.0
            ep_base = 0.0
            ep_sel = 0.0
            ep_micro = 0
            acc_grads = None
            acc_cnt = 0
            last_l_std = 0.0
            last_e_std = 0.0

            def flush_step(
                ep_l: float,
                ep_k: float,
                ep_b: float,
                ep_s: float,
                n_micro: int,
                l_val: float,
                e_val: float,
                *,
                force_log: bool = False,
            ) -> None:
                nonlocal opt_step, acc_grads, acc_cnt
                if acc_grads is None or acc_cnt == 0:
                    return
                scale = 1.0 / float(acc_cnt)
                avg_grads = tree_map(lambda g: g * scale, acc_grads) if acc_cnt > 1 else acc_grads
                avg_grads, _ = optim.clip_grad_norm(avg_grads, max_norm=1.0)
                opt.update(model, avg_grads)
                mx.eval(model.parameters(), opt.state)
                opt_step += 1
                acc_grads = None
                acc_cnt = 0
                if args.log_every > 0 and (force_log or opt_step % args.log_every == 0 or opt_step == 1):
                    cur_lr = float(lr_sched(opt_step - 1).item())
                    kl_str = f"kl={ep_k / n_micro:.4f} " if is_kd else ""
                    print(
                        f"  step {opt_step}/{total_opt_steps} lr={cur_lr:.2e} "
                        f"loss={ep_l / n_micro:.4f} {kl_str}w_base={ep_b / n_micro:.4f} "
                        f"w_{train_sel_label}={ep_s / n_micro:.4f} "
                        f"l_std={l_val:.2f} e_std={e_val:.2f}",
                        flush=True,
                    )

            for pos in rng.permutation(len(train_indices)):
                seq_idx = train_indices[int(pos)]
                ref_l, ref_e = seq_stock_scales.get(seq_idx, (0.0, 0.0))
                if is_kd:
                    assert isinstance(seqs, Q4kdDataset)
                    _, ids, caps_u16, tk_ids_u32, tk_vals_f16 = seqs[seq_idx]
                    max_a = len(ids) - BLOCK + 1
                    start_a = kd_start_anchors[seq_idx]
                    if max_a <= start_a:
                        continue
                    k = min(args.anchors_per_seq, max_a - start_a)
                    anchors = rng.choice(np.arange(start_a, max_a, dtype=np.int32), size=k, replace=False)
                    pos_idx = anchors[:, None] + np.arange(PROPOSALS, dtype=np.int32)[None, :]
                    prev_ids = ids[pos_idx].astype(np.int32)
                    targets = map_narrow_targets_np(ids[pos_idx + 1])
                    tgt_valid = targets >= 0
                    safe_t = np.where(tgt_valid, targets, 0)
                    pos_w_batch = np.broadcast_to(pos_w_np[None, :], (k, PROPOSALS)).copy()
                    tk_ids_batch = tk_ids_u32[pos_idx].astype(np.int32)
                    tk_vals_batch = tk_vals_f16[pos_idx].astype(np.float32)

                    caps_mx = bf16_u16_to_mx(caps_u16[: int(anchors.max())]).astype(compute_dtype)
                    anc_emb = embed_mx[mx.array(ids[anchors])].astype(compute_dtype)
                    anc_pos = mx.array(anchors, dtype=mx.int32)
                    (loss, (k_l, b_l, s_l, l_s, e_s)), grads = kd_loss_and_grad(
                        model,
                        caps_mx,
                        anc_emb,
                        anc_pos,
                        mx.array(prev_ids),
                        mx.array(safe_t),
                        mx.array(tgt_valid),
                        mx.array(tk_ids_batch),
                        mx.array(tk_vals_batch),
                        mx.array(pos_w_batch),
                        mx.array(ref_l, dtype=mx.float32),
                        mx.array(ref_e, dtype=mx.float32),
                    )
                    acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                    acc_cnt += 1
                    mx.eval(loss, k_l, b_l, s_l, l_s, e_s, acc_grads)
                    ep_kl += float(k_l.item())
                else:
                    prompt_len, ids, caps_u16 = seqs[seq_idx]
                    max_a = len(ids) - BLOCK + 1
                    start_a = max(1, prompt_len)
                    if max_a <= start_a:
                        continue
                    k = min(args.anchors_per_seq, max_a - start_a)
                    anchors = rng.choice(np.arange(start_a, max_a, dtype=np.int32), size=k, replace=False)
                    pos_idx = anchors[:, None] + np.arange(PROPOSALS, dtype=np.int32)[None, :]
                    prev_ids = ids[pos_idx].astype(np.int32)
                    targets = map_narrow_targets_np(ids[pos_idx + 1])
                    valid = (targets >= 0).astype(np.float32) * pos_w_np[None, :]
                    safe_t = np.where(targets >= 0, targets, 0)

                    caps_mx = bf16_u16_to_mx(caps_u16[: int(anchors.max())]).astype(compute_dtype)
                    anc_emb = embed_mx[mx.array(ids[anchors])].astype(compute_dtype)
                    anc_pos = mx.array(anchors, dtype=mx.int32)
                    (loss, (b_l, s_l, l_s, e_s)), grads = gdex_loss_and_grad(
                        model,
                        caps_mx,
                        anc_emb,
                        anc_pos,
                        mx.array(prev_ids),
                        mx.array(safe_t),
                        mx.array(valid),
                        mx.array(ref_l, dtype=mx.float32),
                        mx.array(ref_e, dtype=mx.float32),
                    )
                    acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
                    acc_cnt += 1
                    mx.eval(loss, b_l, s_l, l_s, e_s, acc_grads)

                ep_loss += float(loss.item())
                ep_base += float(b_l.item())
                ep_sel += float(s_l.item())
                last_l_std = float(l_s.item())
                last_e_std = float(e_s.item())
                ep_micro += 1

                if acc_cnt >= args.grad_accum:
                    flush_step(ep_loss, ep_kl, ep_base, ep_sel, ep_micro, last_l_std, last_e_std)
            flush_step(ep_loss, ep_kl, ep_base, ep_sel, ep_micro, last_l_std, last_e_std, force_log=True)

            ev = run_eval()
            kl_train = f"train_kl={ep_kl / max(1, ep_micro):.4f} " if is_kd else ""
            print(
                f"epoch {epoch + 1}/{args.epochs} (opt_step {opt_step}) "
                f"{kl_train}train_w_base={ep_base / max(1, ep_micro):.4f} "
                f"train_w_{train_sel_label}={ep_sel / max(1, ep_micro):.4f} | "
                f"{_format_eval('eval', ev)}",
                flush=True,
            )

        if args.soup_alpha < 1.0:
            soup_model_in_place(model, raw_orig, args.soup_alpha, skip_sel_proj=args.freeze_sel_proj)
            soup_ev = run_eval()
            print(_format_eval(f"souped eval (alpha={args.soup_alpha:g})", soup_ev), flush=True)

        export_model(model, raw_orig, args.out, args.draft.parent, skip_sel_proj=args.freeze_sel_proj)
        print(f"saved fine-tuned draft to {args.out / 'model.safetensors'}")


if __name__ == "__main__":
    main()
