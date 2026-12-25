#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.22", "numpy>=1.26"]
# ///
"""Fine-tune DFlash2 on target-captured GDEX datasets using Apple MLX.

Implements the DFlash2 architecture from src/draft_ref.cpp and src/draft.mm
(5 layers, NeoX RoPE theta=1e7, dynamic 2-tap group-16 attention/MLP conv with
residual stage 1, GQA 16Q/2KV via fast SDPA, SwiGLU 6144, optional trainable
candidate_selector hidden_projection with narrow-vocab or top-16 selector loss,
frozen target embedding + optional AF4G32-simulated narrow LM head). Default
BF16 compute uses float32 master weights (runtime kernels run 4-bit AF4G64 body
and FP32 logits). Writes an atomic drop-in 81-tensor BF16 model.safetensors
compatible with `gorilla-alloy --draft <out>/model.safetensors`.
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


def validate_args(args: argparse.Namespace) -> None:
    """Validate CLI hyperparameters (stdlib-only, testable without MLX/NumPy)."""
    float_fields = (
        ("lr", args.lr),
        ("warmup_frac", args.warmup_frac),
        ("base_weight", args.base_weight),
        ("sel_weight", args.sel_weight),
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
    if args.base_weight < 0.0 or args.sel_weight < 0.0 or (args.base_weight == 0.0 and args.sel_weight == 0.0):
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
    seqs: GdexDataset | MultiGdexDataset,
    indices: Sequence[int],
    embed_mx: mx.array,
    head_mx: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    cos_tbl: mx.array,
    sin_tbl: mx.array,
    anchors_per_seq: int,
    compute_dtype,
) -> dict[int, tuple[float, float]]:
    """Precompute each training sequence's stock per-position (l_std, e_std) for `--scale-reg`."""
    mask_emb = embed_mx[MASK_ID].astype(compute_dtype)
    scales: dict[int, tuple[float, float]] = {}
    for seq_idx in indices:
        prompt_len, ids, caps_u16 = seqs[seq_idx]
        max_a = len(ids) - BLOCK + 1
        start_a = max(1, prompt_len)
        if max_a <= start_a:
            continue
        anchors = np.linspace(start_a, max_a - 1, num=min(anchors_per_seq, max_a - start_a), dtype=np.int32)
        caps_mx = bf16_u16_to_mx(caps_u16).astype(compute_dtype)
        anc_emb = embed_mx[mx.array(ids[anchors])].astype(compute_dtype)
        anc_pos = mx.array(anchors, dtype=mx.int32)
        prev_ids_mx = mx.array(np.stack([ids[anchors + p] for p in range(PROPOSALS)], axis=1).astype(np.int32))
        targets = np.full((len(anchors), PROPOSALS), -1, dtype=np.int32)
        for bi, a in enumerate(anchors):
            for p in range(PROPOSALS):
                targets[bi, p] = to_narrow_target(int(ids[a + 1 + p]))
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
    return (
        f"{prefix} base_ce={ev['base_ce']:.4f} full_ce={ev['full_ce']:.4f} top16_ce={ev['sel_ce']:.4f} "
        f"top16_rec={100 * ev['top16_rec']:.2f}% l_std={ev['l_std']:.2f} e_std={ev['e_std']:.2f} "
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
        required=True,
        help="One or more GDEX v1 files from `draft_export data`",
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
    ap.add_argument("--base-weight", type=float, default=0.0, help="Extra weight on marginal narrow-vocab base CE")
    ap.add_argument("--sel-weight", type=float, default=1.0, help="Weight on primary selector CE (`full` or `top16`)")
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

    compute_dtype = mx.bfloat16 if args.dtype == "bf16" else mx.float32
    pos_w_np = np.array([args.pos_decay**p for p in range(PROPOSALS)], dtype=np.float32)
    pos_w_np /= float(pos_w_np.mean())

    with load_gdex_many(args.data) as seqs:
        if not seqs:
            raise SystemExit("empty dataset")
        max_len = max(e.total_len for e in seqs.entries) + BLOCK
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(seqs))
        n_eval = (
            min(len(seqs) - 1, max(1, round(len(seqs) * args.eval_frac)))
            if (args.eval_frac > 0.0 and len(seqs) > 1)
            else 0
        )
        eval_indices = [int(i) for i in order[:n_eval]]
        train_indices = [int(i) for i in order[n_eval:]] if n_eval < len(seqs) else list(range(len(seqs)))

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
        base_ev = eval_seqs(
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
        if base_ev["anchors"] == 0:
            raise SystemExit("no usable eval anchors (sequences shorter than prompt_len + 8)")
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
            )
            if args.scale_reg > 0.0
            else {}
        )
        init_params = (
            tree_map(lambda p: mx.stop_gradient(mx.array(p)), model.trainable_parameters())
            if args.anchor_reg > 0.0
            else None
        )

        def loss_fn(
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
                base_weight=args.base_weight,
                sel_weight=args.sel_weight,
                detach_unary=args.detach_unary,
            )
            if args.scale_reg > 0.0:
                has_valid = (mx.sum(w) > 0.0).astype(mx.float32)
                total = total + has_valid * args.scale_reg * ((l_s - ref_l_std) ** 2 + (e_s - ref_e_std) ** 2)
            if init_params is not None and args.anchor_reg > 0.0:
                total = total + args.anchor_reg * l2_anchor_penalty(m.trainable_parameters(), init_params)
            return total, (base_l, sel_l, l_s, e_s)

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        usable_train = sum(
            1 for i in train_indices if seqs.entries[i].total_len - BLOCK + 1 > max(1, seqs.entries[i].prompt_len)
        )
        if usable_train == 0:
            raise SystemExit("no usable training anchors (sequences shorter than prompt_len + 8)")
        steps_per_epoch = math.ceil(usable_train / args.grad_accum)
        total_opt_steps = args.epochs * steps_per_epoch
        lr_sched = make_lr_schedule(args.lr, total_opt_steps, args.warmup_frac)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01, bias_correction=True)
        train_sel_label = "full_ce" if args.loss_mode == "full" else "top16_ce"

        opt_step = 0
        for epoch in range(args.epochs):
            ep_loss = 0.0
            ep_base = 0.0
            ep_sel = 0.0
            ep_micro = 0
            acc_grads = None
            acc_cnt = 0
            last_l_std = 0.0
            last_e_std = 0.0

            def flush_step(
                ep_l: float,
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
                    print(
                        f"  step {opt_step}/{total_opt_steps} lr={cur_lr:.2e} "
                        f"loss={ep_l / n_micro:.4f} w_base={ep_b / n_micro:.4f} "
                        f"w_{train_sel_label}={ep_s / n_micro:.4f} "
                        f"l_std={l_val:.2f} e_std={e_val:.2f}",
                        flush=True,
                    )

            for pos in rng.permutation(len(train_indices)):
                seq_idx = train_indices[int(pos)]
                prompt_len, ids, caps_u16 = seqs[seq_idx]
                max_a = len(ids) - BLOCK + 1
                start_a = max(1, prompt_len)
                if max_a <= start_a:
                    continue
                k = min(args.anchors_per_seq, max_a - start_a)
                anchors = rng.choice(np.arange(start_a, max_a, dtype=np.int32), size=k, replace=False)
                prev_ids = np.stack([ids[anchors + p] for p in range(PROPOSALS)], axis=1).astype(np.int32)
                targets = np.full((k, PROPOSALS), -1, dtype=np.int32)
                for bi, a in enumerate(anchors):
                    for p in range(PROPOSALS):
                        targets[bi, p] = to_narrow_target(int(ids[a + 1 + p]))
                valid = (targets >= 0).astype(np.float32) * pos_w_np[None, :]
                safe_t = np.where(targets >= 0, targets, 0)

                caps_mx = bf16_u16_to_mx(caps_u16).astype(compute_dtype)
                anc_emb = embed_mx[mx.array(ids[anchors])].astype(compute_dtype)
                anc_pos = mx.array(anchors, dtype=mx.int32)
                ref_l, ref_e = seq_stock_scales.get(seq_idx, (0.0, 0.0))
                (loss, (b_l, s_l, l_s, e_s)), grads = loss_and_grad(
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
                    flush_step(ep_loss, ep_base, ep_sel, ep_micro, last_l_std, last_e_std)
            flush_step(ep_loss, ep_base, ep_sel, ep_micro, last_l_std, last_e_std, force_log=True)

            ev = eval_seqs(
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
            print(
                f"epoch {epoch + 1}/{args.epochs} (opt_step {opt_step}) "
                f"train_w_base={ep_base / max(1, ep_micro):.4f} "
                f"train_w_{train_sel_label}={ep_sel / max(1, ep_micro):.4f} | "
                f"{_format_eval('eval', ev)}",
                flush=True,
            )

        if args.soup_alpha < 1.0:
            soup_model_in_place(model, raw_orig, args.soup_alpha, skip_sel_proj=args.freeze_sel_proj)
            soup_ev = eval_seqs(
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
            print(_format_eval(f"souped eval (alpha={args.soup_alpha:g})", soup_ev), flush=True)

        export_model(model, raw_orig, args.out, args.draft.parent, skip_sel_proj=args.freeze_sel_proj)
        print(f"saved fine-tuned draft to {args.out / 'model.safetensors'}")


if __name__ == "__main__":
    main()
