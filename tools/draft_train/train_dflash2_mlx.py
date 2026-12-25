#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.22", "numpy>=1.26"]
# ///
"""Fine-tune DFlash2 on target-captured GDEX datasets using Apple MLX.

Matches src/draft_ref.cpp exactly (5 layers, NeoX RoPE theta=1e7, dynamic 2-tap
group-16 attention/MLP conv with residual stage 1, GQA 16Q/2KV, SwiGLU 6144,
frozen target embedding + narrow LM head). Writes a drop-in 81-tensor BF16
model.safetensors compatible with `gorilla-alloy --draft <out>/model.safetensors`.
"""

from __future__ import annotations

import argparse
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
except ImportError:
    mx = None  # type: ignore[assignment]
    optim = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

H = 2048
HEADS = 16
KV_HEADS = 2
HEAD_DIM = 128
KV_DIM = KV_HEADS * HEAD_DIM
INTER = 6144
LAYERS = 5
BLOCK = 8
PROPOSALS = BLOCK - 1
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


def rms_norm(x: mx.array, w: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (xf * inv).astype(x.dtype) * w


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
    c = cos
    s = sin
    out = mx.concatenate([a * c - b * s, b * c + a * s], axis=-1)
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
    w0 = base[stage, 0][None, None, :] + mx.repeat(
        dyn[:, :, (2 * stage + 0) * 128 : (2 * stage + 1) * 128], 16, axis=-1
    )
    out = inp * w0
    if r_len > 1:
        w1 = base[stage, 1][None, None, :] + mx.repeat(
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
            self.attn_base = mx.zeros((2, 2, H), dtype=mx.bfloat16)
            self.mlp_base = mx.zeros((2, 2, H), dtype=mx.bfloat16)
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
            k = self.k_proj(hc).reshape(s_len, KV_HEADS, HEAD_DIM)
            v = self.v_proj(hc).reshape(s_len, KV_HEADS, HEAD_DIM)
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
            dyn = self.attn_dyn(x)
            c = dyn_conv(0, x, dyn, self.attn_base, None)

            q = self.q_proj(c).reshape(b_sz, r_len, HEADS, HEAD_DIM)
            k_blk = self.k_proj(c).reshape(b_sz, r_len, KV_HEADS, HEAD_DIM)
            v_blk = self.v_proj(c).reshape(b_sz, r_len, KV_HEADS, HEAD_DIM)
            q = rms_norm(q, self.q_norm.weight)
            k_blk = rms_norm(k_blk, self.k_norm.weight)

            blk_pos = anchor_pos[:, None] + mx.arange(r_len, dtype=mx.int32)[None, :]  # [B, 8]
            cos_b = cos_tbl[blk_pos][:, :, None, :]
            sin_b = sin_tbl[blk_pos][:, :, None, :]
            q = apply_neox_rope(q, cos_b, sin_b)
            k_blk = apply_neox_rope(k_blk, cos_b, sin_b)

            # Concatenate shared context K/V [1, S, KV, D] (broadcast across B) with block K/V [B, 8, KV, D].
            k_ctx_b = mx.broadcast_to(k_ctx[None, :, :, :], (b_sz, s_len, KV_HEADS, HEAD_DIM))
            v_ctx_b = mx.broadcast_to(v_ctx[None, :, :, :], (b_sz, s_len, KV_HEADS, HEAD_DIM))
            k_all = mx.concatenate([k_ctx_b, k_blk], axis=1)  # [B, S+8, KV, D]
            v_all = mx.concatenate([v_ctx_b, v_blk], axis=1)

            # Repeat KV heads for GQA (16 / 2 = 8)
            k_rep = mx.repeat(k_all, HEADS // KV_HEADS, axis=2).transpose(0, 2, 1, 3)  # [B, HEADS, S+8, D]
            v_rep = mx.repeat(v_all, HEADS // KV_HEADS, axis=2).transpose(0, 2, 1, 3)
            q_t = q.transpose(0, 2, 1, 3)  # [B, HEADS, 8, D]

            scores = (q_t.astype(mx.float32) @ k_rep.astype(mx.float32).transpose(0, 1, 3, 2)) / math.sqrt(HEAD_DIM)
            # Mask: for block row r at abs pos (a+r), allow context j < a within the 2,048 sliding window and block j <= r.
            ctx_j = mx.arange(s_len, dtype=mx.int32)[None, None, :]  # [1, 1, S]
            blk_r = mx.arange(r_len, dtype=mx.int32)[None, :, None]
            anc = anchor_pos[:, None, None]
            ctx_ok = mx.broadcast_to((ctx_j < anc) & (ctx_j + WINDOW > anc + blk_r), (b_sz, r_len, s_len))
            blk_j = mx.arange(r_len, dtype=mx.int32)[None, None, :]
            blk_ok = mx.broadcast_to(blk_j <= blk_r, (b_sz, r_len, r_len))
            valid = mx.concatenate([ctx_ok, blk_ok], axis=-1)[:, None, :, :]  # [B, 1, 8, S+8]
            scores = mx.where(valid, scores, mx.full(scores.shape, -1e9, dtype=mx.float32))

            probs = mx.softmax(scores, axis=-1).astype(h.dtype)
            attn = (probs @ v_rep).transpose(0, 2, 1, 3).reshape(b_sz, r_len, H)
            o = self.o_proj(attn)
            h1 = dyn_conv(1, o, dyn, self.attn_base, h)

            x2 = rms_norm(h1, self.post_attention_layernorm.weight)
            dyn2 = self.mlp_dyn(x2)
            c2 = dyn_conv(0, x2, dyn2, self.mlp_base, None)
            act = nn.silu(self.gate_proj(c2)) * self.up_proj(c2)
            m = self.down_proj(act)
            return dyn_conv(1, m, dyn2, self.mlp_base, h1)

    class DFlash2Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(CAPTURE_W, H, bias=False)
            self.hidden_norm = nn.RMSNorm(H, eps=EPS)
            self.norm = nn.RMSNorm(H, eps=EPS)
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
            """Returns normed proposal states [B, 7, H]."""
            s_len = captures.shape[0]
            hc = rms_norm(self.fc(captures), self.hidden_norm.weight)
            cos_ctx = cos_tbl[:s_len]
            sin_ctx = sin_tbl[:s_len]

            b_sz = anchor_emb.shape[0]
            mask_rows = mx.broadcast_to(mask_emb[None, None, :], (b_sz, PROPOSALS, H))
            h = mx.concatenate([anchor_emb[:, None, :], mask_rows], axis=1)  # [B, 8, H]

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


def export_model(model: DFlash2Model, raw_orig: dict[str, np.ndarray], out_dir: Path, src_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    updated: dict[str, mx.array] = {
        "fc.weight": model.fc.weight,
        "hidden_norm.weight": model.hidden_norm.weight,
        "norm.weight": model.norm.weight,
    }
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
            # Round-to-nearest-even FP32 -> BF16 uint16.
            bits = f32.view(np.uint32)
            bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
            bf16_bits = ((bits + bias) >> np.uint32(16)).astype(np.uint16)
            out_tensors[k] = bf16_bits
        else:
            out_tensors[k] = arr_u16
    # Save via raw safetensors writer with BF16 dtype header.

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
    with (out_dir / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered_keys:
            f.write(np.ascontiguousarray(out_tensors[k]).tobytes())
    if (src_dir / "config.json").exists():
        shutil.copy2(src_dir / "config.json", out_dir / "config.json")


def load_selector(
    raw_orig: dict[str, np.ndarray],
) -> tuple[mx.array, mx.array, mx.array]:
    """Load frozen candidate selector tensors (proj, pred codebook, narrow succ codebook) as float32."""
    proj = bf16_u16_to_mx(raw_orig["candidate_selector.hidden_projection.weight"]).astype(mx.float32)
    pred = bf16_u16_to_mx(raw_orig["candidate_selector.predecessor_codebook"]).astype(mx.float32)
    succ_full = raw_orig["candidate_selector.successor_codebook"]
    succ_narrow = np.concatenate([succ_full[:NARROW_LOW], succ_full[NARROW_HIGH:]], axis=0)
    return proj, pred, bf16_u16_to_mx(succ_narrow).astype(mx.float32)


def compute_logits(
    normed: mx.array,
    head_mx: mx.array,
    prev_ids: mx.array,
    sel_proj: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
) -> mx.array:
    """Head logits plus frozen candidate-selector edge score matching src/draft_ref.cpp."""
    base = (normed @ head_mx.T).astype(mx.float32)
    sel = normed @ sel_proj.T
    edge = (sel * sel_pred[prev_ids]) @ sel_succ_narrow.T
    return base + edge.astype(mx.float32)


def eval_seqs(
    model: DFlash2Model,
    seqs: GdexDataset | Sequence[tuple[int, np.ndarray, np.ndarray]],
    embed_mx: mx.array,
    head_mx: mx.array,
    sel_proj: mx.array,
    sel_pred: mx.array,
    sel_succ_narrow: mx.array,
    cos_tbl: mx.array,
    sin_tbl: mx.array,
    anchors_per_seq: int,
    indices: Sequence[int] | None = None,
) -> tuple[float, list[float], int]:
    if not seqs or (indices is not None and not indices):
        return 0.0, [0.0] * PROPOSALS, 0
    mask_emb = embed_mx[MASK_ID]
    total_loss = 0.0
    total_cnt = 0
    used_anchors = 0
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
        caps_mx = bf16_u16_to_mx(caps_u16).astype(mx.float32)
        anc_emb = embed_mx[mx.array(ids[anchors])].astype(mx.float32)
        anc_pos = mx.array(anchors, dtype=mx.int32)
        normed = model.forward_seq(caps_mx, anc_emb, mask_emb.astype(mx.float32), anc_pos, cos_tbl, sin_tbl)
        prev_ids = np.stack([ids[anchors + p] for p in range(PROPOSALS)], axis=1).astype(np.int32)
        logits = compute_logits(normed, head_mx, mx.array(prev_ids), sel_proj, sel_pred, sel_succ_narrow)
        preds = np.array(mx.argmax(logits, axis=-1))

        targets = np.full((len(anchors), PROPOSALS), -1, dtype=np.int32)
        for bi, a in enumerate(anchors):
            for p in range(PROPOSALS):
                targets[bi, p] = to_narrow_target(int(ids[a + 1 + p]))
        valid = targets >= 0
        safe_t = np.where(valid, targets, 0)
        ce = nn.losses.cross_entropy(logits, mx.array(safe_t), reduction="none")
        ce_np = np.array(ce)
        total_loss += float((ce_np * valid).sum())
        total_cnt += int(valid.sum())
        for p in range(PROPOSALS):
            vm = valid[:, p]
            hits[p] += int((preds[:, p][vm] == targets[:, p][vm]).sum())
            cnts[p] += int(vm.sum())
    mean_loss = total_loss / max(1, total_cnt)
    accs = [hits[p] / max(1, cnts[p]) for p in range(PROPOSALS)]
    return mean_loss, accs, used_anchors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", type=Path, required=True, help="Stock DFlash2 model.safetensors")
    ap.add_argument("--io", type=Path, required=True, help="target_io.safetensors from `draft_export io`")
    ap.add_argument("--data", type=Path, required=True, help="GDEX v1 file from `draft_export data`")
    ap.add_argument("--out", type=Path, default=Path("out_draft"), help="Output directory for model.safetensors")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--anchors-per-seq", type=int, default=16)
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-only", action="store_true", help="Only run baseline eval (no weight updates)")
    args = ap.parse_args()

    if mx is None or np is None:
        raise SystemExit("mlx and numpy are required; run with `uv run tools/draft_train/train_dflash2_mlx.py`")

    with load_gdex(args.data) as seqs:
        if not seqs:
            raise SystemExit("empty dataset")
        max_len = max(e.total_len for e in seqs.entries) + BLOCK
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(seqs))
        n_eval = max(1, round(len(seqs) * args.eval_frac)) if len(seqs) > 1 else 0
        eval_indices = [int(i) for i in order[:n_eval]]
        train_indices = [int(i) for i in order[n_eval:]] if n_eval < len(seqs) else list(range(len(seqs)))

        print(f"Loaded {len(seqs)} seqs (train={len(train_indices)}, eval={len(eval_indices)}, max_len={max_len})")
        io_tensors = read_safetensors_bf16(args.io)
        embed_mx = bf16_u16_to_mx(io_tensors["embed_tokens"])
        head_mx = bf16_u16_to_mx(io_tensors["narrow_head"]).astype(mx.float32)

        model = DFlash2Model()
        raw_orig = load_weights_into(model, args.draft)
        sel_proj, sel_pred, sel_succ_narrow = load_selector(raw_orig)
        cos_tbl, sin_tbl = precompute_rope(max_len)
        mx.eval(model.parameters(), embed_mx, head_mx, sel_proj, sel_pred, sel_succ_narrow)

        ev_indices = eval_indices if eval_indices else train_indices
        base_loss, base_accs, ev_anchors = eval_seqs(
            model,
            seqs,
            embed_mx,
            head_mx,
            sel_proj,
            sel_pred,
            sel_succ_narrow,
            cos_tbl,
            sin_tbl,
            args.anchors_per_seq,
            indices=ev_indices,
        )
        if ev_anchors == 0:
            raise SystemExit("no usable eval anchors (sequences shorter than prompt_len + 8)")
        print(f"baseline eval loss={base_loss:.4f}  p0..6 top1={[round(100 * a, 1) for a in base_accs]}%")
        if args.verify_only:
            return

        mask_emb = embed_mx[MASK_ID].astype(mx.float32)

        def loss_fn(
            m: DFlash2Model,
            caps_mx: mx.array,
            anc_emb: mx.array,
            anc_pos: mx.array,
            prev_ids: mx.array,
            tgt: mx.array,
            w: mx.array,
        ):
            normed = m.forward_seq(caps_mx, anc_emb, mask_emb, anc_pos, cos_tbl, sin_tbl)
            logits = compute_logits(normed, head_mx, prev_ids, sel_proj, sel_pred, sel_succ_narrow)
            ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
            denom = mx.maximum(mx.sum(w), mx.array(1.0, dtype=mx.float32))
            return mx.sum(ce * w) / denom

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        usable_train = sum(
            1 for i in train_indices if seqs.entries[i].total_len - BLOCK + 1 > max(1, seqs.entries[i].prompt_len)
        )
        if usable_train == 0:
            raise SystemExit("no usable training anchors (sequences shorter than prompt_len + 8)")
        total_steps = args.epochs * usable_train
        lr_sched = optim.cosine_decay(args.lr, max(1, total_steps))
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01, bias_correction=True)

        step = 0
        for epoch in range(args.epochs):
            ep_loss = 0.0
            ep_steps = 0
            for pos in rng.permutation(len(train_indices)):
                prompt_len, ids, caps_u16 = seqs[train_indices[int(pos)]]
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
                valid = (targets >= 0).astype(np.float32)
                safe_t = np.where(targets >= 0, targets, 0)

                caps_mx = bf16_u16_to_mx(caps_u16).astype(mx.float32)
                anc_emb = embed_mx[mx.array(ids[anchors])].astype(mx.float32)
                anc_pos = mx.array(anchors, dtype=mx.int32)
                loss, grads = loss_and_grad(
                    model, caps_mx, anc_emb, anc_pos, mx.array(prev_ids), mx.array(safe_t), mx.array(valid)
                )
                grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                ep_loss += float(loss.item())
                ep_steps += 1
                step += 1
            ev_loss, ev_accs, _ = eval_seqs(
                model,
                seqs,
                embed_mx,
                head_mx,
                sel_proj,
                sel_pred,
                sel_succ_narrow,
                cos_tbl,
                sin_tbl,
                args.anchors_per_seq,
                indices=ev_indices,
            )
            print(
                f"epoch {epoch + 1}/{args.epochs} (step {step}) train_loss={ep_loss / max(1, ep_steps):.4f} "
                f"eval_loss={ev_loss:.4f}  p0..6 top1={[round(100 * a, 1) for a in ev_accs]}%"
            )

        export_model(model, raw_orig, args.out, args.draft.parent)
        print(f"saved fine-tuned draft to {args.out / 'model.safetensors'}")


if __name__ == "__main__":
    main()
