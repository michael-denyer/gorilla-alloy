#!/usr/bin/env python3
"""Minimal on-policy KD + AF4G64/AF4G32 QAT trainer for Qwen4-35B-A3B-DFlash2.

Trains directly from a `q4kd-v1` dataset exported by `tools/extract_kd`, starting
from the existing `incoai/Qwen4-35B-A3B-DFlash2` BF16 safetensors checkpoint,
and exports a drop-in 81-tensor BF16 `model.safetensors` compatible with
`gorilla-alloy bench --draft PATH` with zero C++ or Metal changes.

Key fidelity guarantees (matching src/draft.mm & src/draft_ref.cpp):
  - Context captures [5 x 2048] -> fc -> hidden_norm -> K/V (no input norm/conv)
  - Block M=8: [anchor, MASK_248077 x 7], dynamic 2-tap conv (group=16)
  - NeoX RoPE (theta=1e7), sliding window 2048, GQA 16:2, RMSNorm eps=1e-6
  - Narrow LM head kNarrow=96064: [0, 95744) U [248000, 248320)
  - Straight-through AF4G64 (body) / AF4G32 (head) fake-quant during final QAT phase
  - Excludes `onpolicy_bench_*` and `onpolicy_heldout_*` documents by default for strict train/eval hygiene

For Apple Silicon MLX training from `GDEX` v1 shards, see `tools/draft_train/train_dflash2_mlx.py`.
This script is the PyTorch/CUDA reference implementation for `q4kd-v1` top-32 KL distillation and 4-bit body QAT.

Requires: torch, safetensors, numpy (e.g. run on 1x H100/A100 80 GB).
Example:
  python3 tools/train_dflash2_kd.py \\
    --data kd_200k \\
    --draft /path/to/DFlash2/model.safetensors \\
    --gguf /path/to/Qwen4-35B-A3B-Ora-3.5bpw-00001-of-00002.gguf \\
    --out adapted_dflash2.safetensors \\
    --steps 4000 --batch-anchors 32 --lr 5e-5 --qat-frac 0.30
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

# Architecture constants matching src/draft.mm and src/draft_ref.cpp.
H = 2048
HEADS = 16
KV_HEADS = 2
HEAD_DIM = 128
KV_DIM = KV_HEADS * HEAD_DIM
INTER = 6144
DYN = 512
SEL = 256
LAYERS = 5
BLOCK = 8
PROPOSALS = 7
WINDOW = 2048
CAPTURE_W = 5 * H
MASK_TOKEN = 248077
ROPE_THETA = 1e7
RMS_EPS = 1e-6
VOCAB = 248320
NARROW_LOW = 95744
NARROW_HIGH = 248000
NARROW = NARROW_LOW + (VOCAB - NARROW_HIGH)  # 96064
EXCLUDED_SPAN = NARROW_HIGH - NARROW_LOW  # 152256


def full_to_narrow_mask(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (narrow_ids clamped, valid_bool_mask) for full vocab token IDs."""
    low = ids < NARROW_LOW
    high = ids >= NARROW_HIGH
    valid = low | high
    mapped = torch.where(high, ids - EXCLUDED_SPAN, ids).clamp(0, NARROW - 1)
    return mapped, valid


def ste_af4_quant(w: torch.Tensor, group: int) -> torch.Tensor:
    """Straight-through affine 4-bit group quantizer matching src/draft.mm."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, group)
    mn = wf.amin(dim=1, keepdim=True)
    mx = wf.amax(dim=1, keepdim=True)
    step = ((mx - mn) / 15.0).clamp(min=1e-7)
    code = torch.round((wf - mn) / step).clamp(0.0, 15.0)
    # Match FP16 metadata rounding in packAf4TileRowF32 / packAf4G32TileRowF32.
    step_h = step.to(torch.float16).float()
    mn_h = mn.to(torch.float16).float()
    wq = (code * step_h + mn_h).reshape(orig_shape).to(w.dtype)
    return w + (wq - w).detach()


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def neox_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """x: [..., HEAD_DIM], pos: broadcastable to [...] -> NeoX pairs (i, i+64)."""
    ang = pos.float().unsqueeze(-1) * inv_freq.float()
    c = torch.cos(ang).to(x.dtype)
    s = torch.sin(ang).to(x.dtype)
    a, b = x[..., :64], x[..., 64:]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def q_linear(x: torch.Tensor, weight: torch.Tensor, qat: bool, group: int = 64) -> torch.Tensor:
    w = ste_af4_quant(weight, group) if qat else weight
    return F.linear(x, w.to(x.dtype))


# --- Minimal GGUF reader for frozen target token_embd (BF16) and output (Q6_K) ---


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_val(f, vtype: int) -> None:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype == 8:
        _read_gguf_str(f)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        for _ in range(cnt):
            _skip_gguf_val(f, et)
    else:
        f.read(sizes[vtype])


def load_gguf_tensors_meta(path: str) -> tuple[int, dict[str, tuple[list[int], int, int]]]:
    with open(path, "rb") as f:
        magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        align = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_val(f, vt)
        meta = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            meta[name] = (dims, ttype, off)
        pos = f.tell()
        data_off = ((pos + align - 1) // align) * align
        return data_off, meta


def dequant_q6k_rows(raw_bytes: np.ndarray) -> np.ndarray:
    """Vectorized Q6_K dequant matching docs/spec/quant_draft_verify.md §1.1.

    raw_bytes: uint8 [n_blocks, 210] -> float32 [n_blocks, 256].
    """
    ql = raw_bytes[:, :128]
    qh = raw_bytes[:, 128:192]
    scales = raw_bytes[:, 192:208].view(np.int8).astype(np.float32)
    d = raw_bytes[:, 208:210].view(np.float16).astype(np.float32)  # [B, 1]
    out = np.empty((raw_bytes.shape[0], 256), dtype=np.float32)
    for j in range(8):
        n = j // 4
        r = j % 4
        ql_slice = ql[:, 64 * n + 32 * (r & 1) : 64 * n + 32 * (r & 1) + 32]
        l4 = (ql_slice >> (4 * (r >> 1))) & 0x0F
        h2 = (qh[:, 32 * n : 32 * n + 32] >> (2 * r)) & 0x03
        q = (l4 | (h2 << 4)).astype(np.float32) - 32.0
        sc0 = scales[:, 8 * n + 2 * r : 8 * n + 2 * r + 1]
        sc1 = scales[:, 8 * n + 2 * r + 1 : 8 * n + 2 * r + 2]
        out[:, 32 * j : 32 * j + 16] = d * sc0 * q[:, :16]
        out[:, 32 * j + 16 : 32 * j + 32] = d * sc1 * q[:, 16:]
    return out


def load_frozen_target_tables(
    gguf_path: str, device: torch.device, quantize_head_g32: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Load target token_embd (BF16) and narrow output.weight (plus optional FP32->AF4G32 head)."""
    data_off, meta = load_gguf_tensors_meta(gguf_path)
    mm = np.memmap(gguf_path, dtype=np.uint8, mode="r")

    dims_e, type_e, off_e = meta["token_embd.weight"]
    if type_e != 30 or dims_e != [H, VOCAB]:
        raise ValueError(f"unexpected token_embd.weight: dims={dims_e}, type={type_e}")
    emb_u16 = mm[data_off + off_e : data_off + off_e + VOCAB * H * 2].view(np.uint16).reshape(VOCAB, H)
    emb = torch.from_numpy(emb_u16.copy()).view(torch.bfloat16).to(device)

    dims_o, type_o, off_o = meta["output.weight"]
    if dims_o != [H, VOCAB] or type_o not in (14, 30):
        raise ValueError(f"unexpected output.weight: dims={dims_o}, type={type_o}")
    narrow_rows = np.empty((NARROW, H), dtype=np.float32)
    if type_o == 14:
        blocks_per_row = H // 256
        row_bytes = blocks_per_row * 210
        base = data_off + off_o
        lo = mm[base : base + NARROW_LOW * row_bytes].reshape(NARROW_LOW * blocks_per_row, 210)
        narrow_rows[:NARROW_LOW] = dequant_q6k_rows(lo).reshape(NARROW_LOW, H)
        hi_n = VOCAB - NARROW_HIGH
        hi = mm[base + NARROW_HIGH * row_bytes : base + VOCAB * row_bytes].reshape(hi_n * blocks_per_row, 210)
        narrow_rows[NARROW_LOW:] = dequant_q6k_rows(hi).reshape(hi_n, H)
    else:
        row_bytes = H * 2
        base = data_off + off_o
        lo = mm[base : base + NARROW_LOW * row_bytes].view(np.uint16).reshape(NARROW_LOW, H)
        hi = mm[base + NARROW_HIGH * row_bytes : base + VOCAB * row_bytes].view(np.uint16).reshape(-1, H)
        narrow_rows[:NARROW_LOW] = (lo.astype(np.uint32) << 16).view(np.float32)
        narrow_rows[NARROW_LOW:] = (hi.astype(np.uint32) << 16).view(np.float32)

    head_narrow_fp32 = torch.from_numpy(narrow_rows).to(device=device)
    head_narrow_q = None
    if quantize_head_g32:
        # Quantize from FP32 before BF16 cast to match src/draft.mm's load-time AF4G32 packer.
        with torch.no_grad():
            head_narrow_q = ste_af4_quant(head_narrow_fp32, 32).to(dtype=torch.bfloat16)
    head_narrow = head_narrow_fp32.to(dtype=torch.bfloat16)
    return emb, head_narrow, head_narrow_q


# --- DFlash2 trainable module (exact mirror of src/draft.mm) ---


class DFlash2Layer(nn.Module):
    def __init__(self, idx: int, sd: dict[str, torch.Tensor]):
        super().__init__()
        b = f"layers.{idx}."
        self.in_norm = nn.Parameter(sd[b + "input_layernorm.weight"].float())
        self.post_norm = nn.Parameter(sd[b + "post_attention_layernorm.weight"].float())
        self.attn_base = nn.Parameter(sd[b + "attention_conv.base_kernel"].float())
        self.attn_dyn = nn.Parameter(sd[b + "attention_conv.kernel_projection.weight"].float())
        self.q_proj = nn.Parameter(sd[b + "self_attn.q_proj.weight"].float())
        self.k_proj = nn.Parameter(sd[b + "self_attn.k_proj.weight"].float())
        self.v_proj = nn.Parameter(sd[b + "self_attn.v_proj.weight"].float())
        self.q_norm = nn.Parameter(sd[b + "self_attn.q_norm.weight"].float())
        self.k_norm = nn.Parameter(sd[b + "self_attn.k_norm.weight"].float())
        self.o_proj = nn.Parameter(sd[b + "self_attn.o_proj.weight"].float())
        self.mlp_base = nn.Parameter(sd[b + "mlp_conv.base_kernel"].float())
        self.mlp_dyn = nn.Parameter(sd[b + "mlp_conv.kernel_projection.weight"].float())
        self.gate_proj = nn.Parameter(sd[b + "mlp.gate_proj.weight"].float())
        self.up_proj = nn.Parameter(sd[b + "mlp.up_proj.weight"].float())
        self.down_proj = nn.Parameter(sd[b + "mlp.down_proj.weight"].float())

    @staticmethod
    def _conv(
        x: torch.Tensor,
        dyn: torch.Tensor,
        base: torch.Tensor,
        stage: int,
        res: torch.Tensor | None,
    ) -> torch.Tensor:
        # x: [B, R, H], dyn: [B, R, 512], base: [2, 2, H]
        d0 = dyn[:, :, (2 * stage) * 128 : (2 * stage + 1) * 128].repeat_interleave(16, dim=-1)
        out = x * (base[stage, 0].to(x.dtype) + d0)
        d1 = dyn[:, :, (2 * stage + 1) * 128 : (2 * stage + 2) * 128].repeat_interleave(16, dim=-1)
        shifted = torch.zeros_like(x)
        shifted[:, 1:, :] = x[:, :-1, :]
        out = out + shifted * (base[stage, 1].to(x.dtype) + d1)
        if res is not None:
            out = out + res
        return out

    def context_kv(
        self, hc: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, qat: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # hc: [B, Ctx, H]
        k = q_linear(hc, self.k_proj, qat).view(*hc.shape[:-1], KV_HEADS, HEAD_DIM)
        v = q_linear(hc, self.v_proj, qat).view(*hc.shape[:-1], KV_HEADS, HEAD_DIM)
        k = neox_rope(rms_norm(k, self.k_norm), pos.unsqueeze(-1), inv_freq)
        return k, v

    def forward_block(
        self,
        h: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        ctx_mask: torch.Tensor,
        blk_pos: torch.Tensor,
        inv_freq: torch.Tensor,
        qat: bool,
    ) -> torch.Tensor:
        # h: [B, 8, H], ctx_k/v: [B, Ctx, 2, 128], ctx_mask: [B, Ctx] (True = valid), blk_pos: [B, 8]
        bsz, r, _ = h.shape
        x = rms_norm(h, self.in_norm)
        dyn = q_linear(x, self.attn_dyn, qat)
        c = self._conv(x, dyn, self.attn_base, 0, None)
        q = q_linear(c, self.q_proj, qat).view(bsz, r, HEADS, HEAD_DIM)
        k = q_linear(c, self.k_proj, qat).view(bsz, r, KV_HEADS, HEAD_DIM)
        v = q_linear(c, self.v_proj, qat).view(bsz, r, KV_HEADS, HEAD_DIM)
        q = neox_rope(rms_norm(q, self.q_norm), blk_pos.unsqueeze(-1), inv_freq)
        k = neox_rope(rms_norm(k, self.k_norm), blk_pos.unsqueeze(-1), inv_freq)

        all_k = torch.cat([ctx_k, k], dim=1)  # [B, Ctx+8, 2, 128]
        all_v = torch.cat([ctx_v, v], dim=1)
        # Repeat KV heads 8x for GQA 16:2.
        all_k = all_k.repeat_interleave(HEADS // KV_HEADS, dim=2).transpose(1, 2)  # [B, 16, S, 128]
        all_v = all_v.repeat_interleave(HEADS // KV_HEADS, dim=2).transpose(1, 2)
        qh = q.transpose(1, 2)  # [B, 16, 8, 128]

        ctx_len = ctx_k.shape[1]
        causal = torch.tril(torch.ones((r, r), dtype=torch.bool, device=h.device))
        keep = torch.cat([ctx_mask.unsqueeze(1).expand(bsz, r, ctx_len), causal.unsqueeze(0).expand(bsz, r, r)], dim=-1)
        attn_mask = torch.zeros((bsz, 1, r, ctx_len + r), dtype=qh.dtype, device=h.device)
        attn_mask = attn_mask.masked_fill(~keep.unsqueeze(1), float("-inf"))
        a = F.scaled_dot_product_attention(qh, all_k, all_v, attn_mask=attn_mask)
        a = a.transpose(1, 2).contiguous().view(bsz, r, H)
        o = q_linear(a, self.o_proj, qat)
        h1 = self._conv(o, dyn, self.attn_base, 1, h)

        x2 = rms_norm(h1, self.post_norm)
        dyn2 = q_linear(x2, self.mlp_dyn, qat)
        c2 = self._conv(x2, dyn2, self.mlp_base, 0, None)
        act = F.silu(q_linear(c2, self.gate_proj, qat)) * q_linear(c2, self.up_proj, qat)
        m = q_linear(act, self.down_proj, qat)
        return self._conv(m, dyn2, self.mlp_base, 1, h1)


class DFlash2Draft(nn.Module):
    def __init__(self, safetensors_path: str):
        super().__init__()
        sd = load_file(safetensors_path)
        self.expected_keys = set(sd.keys())
        self.expected_shapes = {k: tuple(v.shape) for k, v in sd.items()}
        self.fc = nn.Parameter(sd["fc.weight"].float())
        self.hidden_norm = nn.Parameter(sd["hidden_norm.weight"].float())
        self.norm = nn.Parameter(sd["norm.weight"].float())
        self.sel_proj = nn.Parameter(sd["candidate_selector.hidden_projection.weight"].float())
        self.pred_cb = nn.Parameter(sd["candidate_selector.predecessor_codebook"].float())
        self.succ_cb = nn.Parameter(sd["candidate_selector.successor_codebook"].float())
        self.layers = nn.ModuleList([DFlash2Layer(i, sd) for i in range(LAYERS)])
        inv = 1.0 / (ROPE_THETA ** (torch.arange(64, dtype=torch.float32) / 64.0))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward_batch(
        self,
        ctx_caps: torch.Tensor,  # [B, Ctx, 10240]
        ctx_pos: torch.Tensor,  # [B, Ctx]
        ctx_mask: torch.Tensor,  # [B, Ctx] bool
        anchor_emb: torch.Tensor,  # [B, H]
        mask_emb: torch.Tensor,  # [H]
        blk_pos: torch.Tensor,  # [B, 8]
        head_narrow: torch.Tensor,  # [NARROW, H]
        qat: bool,
        head_narrow_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hc = rms_norm(q_linear(ctx_caps, self.fc, qat), self.hidden_norm)
        h = torch.cat([anchor_emb.unsqueeze(1), mask_emb.view(1, 1, H).expand(hc.shape[0], PROPOSALS, H)], dim=1)
        for layer in self.layers:
            ck, cv = layer.context_kv(hc, ctx_pos, self.inv_freq, qat)
            h = layer.forward_block(h, ck, cv, ctx_mask, blk_pos, self.inv_freq, qat)
        normed = rms_norm(h[:, 1:, :], self.norm)  # [B, 7, H]
        hw = head_narrow_q if (qat and head_narrow_q is not None) else head_narrow
        logits = F.linear(normed, hw.to(normed.dtype))  # [B, 7, NARROW]
        sel = q_linear(normed, self.sel_proj, qat)  # [B, 7, SEL]
        return logits, sel

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        out = {
            "fc.weight": self.fc.detach().to(torch.bfloat16).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm.detach().to(torch.bfloat16).cpu().contiguous(),
            "norm.weight": self.norm.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.hidden_projection.weight": self.sel_proj.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.predecessor_codebook": self.pred_cb.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.successor_codebook": self.succ_cb.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        for i, layer in enumerate(self.layers):
            b = f"layers.{i}."
            out[b + "input_layernorm.weight"] = layer.in_norm.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "post_attention_layernorm.weight"] = layer.post_norm.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "attention_conv.base_kernel"] = layer.attn_base.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "attention_conv.kernel_projection.weight"] = (
                layer.attn_dyn.detach().to(torch.bfloat16).cpu().contiguous()
            )
            out[b + "self_attn.q_proj.weight"] = layer.q_proj.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "self_attn.k_proj.weight"] = layer.k_proj.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "self_attn.v_proj.weight"] = layer.v_proj.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "self_attn.q_norm.weight"] = layer.q_norm.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "self_attn.k_norm.weight"] = layer.k_norm.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "self_attn.o_proj.weight"] = layer.o_proj.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "mlp_conv.base_kernel"] = layer.mlp_base.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "mlp_conv.kernel_projection.weight"] = layer.mlp_dyn.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "mlp.gate_proj.weight"] = layer.gate_proj.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "mlp.up_proj.weight"] = layer.up_proj.detach().to(torch.bfloat16).cpu().contiguous()
            out[b + "mlp.down_proj.weight"] = layer.down_proj.detach().to(torch.bfloat16).cpu().contiguous()
        assert set(out.keys()) == self.expected_keys, "export key mismatch"
        for k, v in out.items():
            assert tuple(v.shape) == self.expected_shapes[k], f"shape mismatch for {k}: {v.shape}"
        return out


@dataclass
class KdDataset:
    tokens: np.ndarray
    captures: np.memmap
    topk_ids: np.ndarray
    topk_vals: np.ndarray
    top_k: int
    anchors: list[tuple[int, int, int]]  # (doc_start, anchor_abs, doc_len)
    weights: np.ndarray


def load_kd_dataset(
    data_dir: str,
    exclude_prefixes: tuple[str, ...],
    prose_weight: float,
    onpolicy_weight: float,
) -> KdDataset:
    with open(os.path.join(data_dir, "kd_meta.json")) as f:
        meta = json.load(f)
    n = int(meta["total_tokens"])
    k = int(meta["top_k"])
    w = int(meta["capture_width"])
    assert w == CAPTURE_W, f"expected capture width {CAPTURE_W}, got {w}"

    tokens = np.fromfile(os.path.join(data_dir, "tokens.u32"), dtype=np.uint32)
    captures = np.memmap(os.path.join(data_dir, "captures.bf16"), dtype=np.uint16, mode="r", shape=(n, CAPTURE_W))
    topk_ids = np.fromfile(os.path.join(data_dir, "topk_ids.u32"), dtype=np.uint32).reshape(n, k)
    topk_vals = np.fromfile(os.path.join(data_dir, "topk_vals.f16"), dtype=np.float16).reshape(n, k)

    anchors: list[tuple[int, int, int]] = []
    weights_list: list[float] = []
    skipped_docs = 0
    with open(os.path.join(data_dir, "doc_meta.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            tag = row["tag"]
            if any(tag.startswith(p) for p in exclude_prefixes):
                skipped_docs += 1
                continue
            s, length = int(row["start"]), int(row["length"])
            if length < PROPOSALS + 10:
                continue
            wt = 1.0
            if "prose" in tag:
                wt *= prose_weight
            if tag.startswith("onpolicy_"):
                wt *= onpolicy_weight
            for rel in range(8, length - PROPOSALS):
                anchors.append((s, s + rel, length))
                weights_list.append(wt)
    if not anchors:
        raise RuntimeError("no training anchors left after filtering")
    probs = np.asarray(weights_list, dtype=np.float64)
    probs /= probs.sum()
    print(f"Loaded {len(anchors):,d} anchors (excluded {skipped_docs} docs matching {exclude_prefixes})")
    return KdDataset(tokens, captures, topk_ids, topk_vals, k, anchors, probs)


def sample_batch(
    ds: KdDataset, rng: np.random.Generator, batch_size: int, max_ctx: int, device: torch.device
) -> dict[str, torch.Tensor]:
    idxs = rng.choice(len(ds.anchors), size=batch_size, replace=True, p=ds.weights)
    ctx_lens = [min(max_ctx, ds.anchors[i][1] - ds.anchors[i][0]) for i in idxs]
    cmax = max(ctx_lens)

    ctx_caps = np.zeros((batch_size, cmax, CAPTURE_W), dtype=np.uint16)
    ctx_pos = np.zeros((batch_size, cmax), dtype=np.int64)
    ctx_mask = np.zeros((batch_size, cmax), dtype=bool)
    anchor_ids = np.zeros(batch_size, dtype=np.int64)
    blk_pos = np.zeros((batch_size, BLOCK), dtype=np.int64)
    prev_ids = np.zeros((batch_size, PROPOSALS), dtype=np.int64)
    target_ids = np.zeros((batch_size, PROPOSALS), dtype=np.int64)
    tk_ids = np.zeros((batch_size, PROPOSALS, ds.top_k), dtype=np.int64)
    tk_vals = np.zeros((batch_size, PROPOSALS, ds.top_k), dtype=np.float32)

    for b, (i, clen) in enumerate(zip(idxs, ctx_lens)):
        doc_start, anchor_abs, _ = ds.anchors[i]
        rel = anchor_abs - doc_start
        c0 = anchor_abs - clen
        ctx_caps[b, :clen] = ds.captures[c0:anchor_abs]
        ctx_pos[b, :clen] = np.arange(rel - clen, rel, dtype=np.int64)
        ctx_mask[b, :clen] = True
        anchor_ids[b] = int(ds.tokens[anchor_abs])
        blk_pos[b] = np.arange(rel, rel + BLOCK, dtype=np.int64)
        prev_ids[b] = ds.tokens[anchor_abs : anchor_abs + PROPOSALS]
        target_ids[b] = ds.tokens[anchor_abs + 1 : anchor_abs + 1 + PROPOSALS]
        tk_ids[b] = ds.topk_ids[anchor_abs : anchor_abs + PROPOSALS]
        tk_vals[b] = ds.topk_vals[anchor_abs : anchor_abs + PROPOSALS].astype(np.float32)

    return {
        "ctx_caps": torch.from_numpy(ctx_caps).view(torch.bfloat16).to(device),
        "ctx_pos": torch.from_numpy(ctx_pos).to(device),
        "ctx_mask": torch.from_numpy(ctx_mask).to(device),
        "anchor_ids": torch.from_numpy(anchor_ids).to(device),
        "blk_pos": torch.from_numpy(blk_pos).to(device),
        "prev_ids": torch.from_numpy(prev_ids).to(device),
        "target_ids": torch.from_numpy(target_ids).to(device),
        "tk_ids": torch.from_numpy(tk_ids).to(device),
        "tk_vals": torch.from_numpy(tk_vals).to(device),
    }


def compute_loss(
    model: DFlash2Draft,
    logits: torch.Tensor,  # [B, 7, NARROW]
    sel: torch.Tensor,  # [B, 7, SEL]
    batch: dict[str, torch.Tensor],
    kd_temp: float,
    ce_weight: float,
    sel_weight: float,
    pos_weights: torch.Tensor,  # [7]
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz = logits.shape[0]
    lf = logits.float()
    log_p = F.log_softmax(lf / kd_temp, dim=-1)

    tk_narrow, tk_valid = full_to_narrow_mask(batch["tk_ids"])
    t_logits = batch["tk_vals"].masked_fill(~tk_valid, float("-inf"))
    has_teacher = tk_valid.any(dim=-1)  # [B, 7]
    t_probs = torch.where(has_teacher.unsqueeze(-1), F.softmax(t_logits / kd_temp, dim=-1), 0.0)
    gathered_log_p = torch.gather(log_p, -1, tk_narrow)
    t_log_p = torch.where(t_probs > 0, t_probs.clamp(min=1e-12).log(), 0.0)
    kl_pos = (t_probs * (t_log_p - gathered_log_p)).sum(dim=-1) * (kd_temp * kd_temp)
    kl_loss = (kl_pos * has_teacher.float() * pos_weights).sum() / has_teacher.float().sum().clamp(min=1.0)

    tgt_narrow, tgt_valid = full_to_narrow_mask(batch["target_ids"])
    ce_pos = F.cross_entropy(lf.reshape(-1, NARROW), tgt_narrow.reshape(-1), reduction="none").view(bsz, PROPOSALS)
    ce_loss = (ce_pos * tgt_valid.float() * pos_weights).sum() / tgt_valid.float().sum().clamp(min=1.0)

    # Pairwise selector edge loss over top-16 candidates (with true target ensured at slot 0 if missing).
    with torch.no_grad():
        top16_n = torch.topk(lf, k=16, dim=-1).indices  # [B, 7, 16]
        in_top16 = (top16_n == tgt_narrow.unsqueeze(-1)).any(dim=-1)
        cands_n = top16_n.clone()
        cands_n = torch.where(
            in_top16.unsqueeze(-1), cands_n, torch.cat([tgt_narrow.unsqueeze(-1), cands_n[..., :-1]], dim=-1)
        )
        labels = (cands_n == tgt_narrow.unsqueeze(-1)).float().argmax(dim=-1)  # [B, 7]
        cands_full = torch.where(cands_n < NARROW_LOW, cands_n, cands_n + EXCLUDED_SPAN)

    unary = torch.gather(lf, -1, cands_n)  # [B, 7, 16]
    pred_v = model.pred_cb[batch["prev_ids"]].float()  # [B, 7, SEL]
    succ_v = model.succ_cb[cands_full].float()  # [B, 7, 16, SEL]
    edge = torch.einsum("bpd,bpcd->bpc", pred_v * sel.float(), succ_v)
    sel_ce = F.cross_entropy((unary + edge).reshape(-1, 16), labels.reshape(-1), reduction="none").view(bsz, PROPOSALS)
    sel_loss = (sel_ce * tgt_valid.float() * pos_weights).sum() / tgt_valid.float().sum().clamp(min=1.0)

    total = kl_loss + ce_weight * ce_loss + sel_weight * sel_loss
    return total, {
        "loss": float(total.detach()),
        "kl": float(kl_loss.detach()),
        "ce": float(ce_loss.detach()),
        "sel": float(sel_loss.detach()),
        "l_std": float(unary.detach().std()),
        "e_std": float(edge.detach().std()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="On-policy KD + AF4G64/AF4G32 QAT for DFlash2.")
    ap.add_argument("--data", required=True, help="q4kd-v1 dataset directory")
    ap.add_argument("--draft", required=True, help="base DFlash2 model.safetensors")
    ap.add_argument("--gguf", required=True, help="target Qwen4-35B-A3B Ora-3.5bpw shard 1 GGUF")
    ap.add_argument("--out", required=True, help="output adapted BF16 safetensors path")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-anchors", type=int, default=16)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--sel-weight", type=float, default=0.50)
    ap.add_argument("--qat-frac", type=float, default=0.30, help="fraction of final steps using AF4 STE")
    ap.add_argument("--freeze-codebooks", action="store_true", help="keep pred/succ codebooks frozen")
    ap.add_argument("--freeze-selector", action="store_true", help="keep codebooks and selector projection frozen")
    ap.add_argument("--cap-noise", type=float, default=0.0, help="relative Gaussian noise on captures")
    ap.add_argument("--prose-weight", type=float, default=2.0)
    ap.add_argument("--onpolicy-weight", type=float, default=3.0)
    ap.add_argument("--exclude-prefix", action="append", default=["onpolicy_bench_", "onpolicy_heldout_"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    ds = load_kd_dataset(args.data, tuple(args.exclude_prefix), args.prose_weight, args.onpolicy_weight)
    print(f"Loading frozen target tables from {args.gguf} -> {device}...")
    emb, head_narrow, head_narrow_q = load_frozen_target_tables(
        args.gguf, device, quantize_head_g32=args.qat_frac > 0.0
    )
    mask_emb = emb[MASK_TOKEN]

    print(f"Loading base DFlash2 from {args.draft}...")
    model = DFlash2Draft(args.draft).to(device)
    if args.freeze_codebooks or args.freeze_selector:
        model.pred_cb.requires_grad_(False)
        model.succ_cb.requires_grad_(False)
        print("Frozen: candidate_selector.{predecessor,successor}_codebook")
    if args.freeze_selector:
        model.sel_proj.requires_grad_(False)
        print("Frozen: candidate_selector.hidden_projection.weight")
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    warmup = max(1, args.steps // 20)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    pos_weights = torch.ones(PROPOSALS, device=device)
    qat_start = int(args.steps * (1.0 - args.qat_frac))
    t0 = time.time()
    running = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "sel": 0.0, "l_std": 0.0, "e_std": 0.0}

    for step in range(args.steps):
        lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        qat = step >= qat_start
        batch = sample_batch(ds, rng, args.batch_anchors, min(WINDOW, args.max_ctx), device)
        ctx_caps = batch["ctx_caps"]
        if args.cap_noise > 0.0:
            ctx_caps = ctx_caps + torch.randn_like(ctx_caps) * (args.cap_noise * ctx_caps.std())
        anchor_emb = emb[batch["anchor_ids"]]

        opt.zero_grad(set_to_none=True)
        use_amp = device.type in ("cuda", "mps")
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, sel = model.forward_batch(
                ctx_caps,
                batch["ctx_pos"],
                batch["ctx_mask"],
                anchor_emb,
                mask_emb,
                batch["blk_pos"],
                head_narrow,
                qat,
                head_narrow_q,
            )
        loss, stats = compute_loss(
            model, logits, sel, batch, args.kd_temp, args.ce_weight, args.sel_weight, pos_weights
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        for k in running:
            running[k] += stats[k]
        if (step + 1) % args.log_every == 0 or step == 0:
            denom = args.log_every if step > 0 else 1
            dt = time.time() - t0
            print(
                f"step {step + 1:5d}/{args.steps} | qat={int(qat)} lr={lr:.2e} | "
                f"loss={running['loss'] / denom:.4f} kl={running['kl'] / denom:.4f} "
                f"ce={running['ce'] / denom:.4f} sel={running['sel'] / denom:.4f} "
                f"l_std={running['l_std'] / denom:.2f} e_std={running['e_std'] / denom:.2f} | {dt:.1f}s",
                flush=True,
            )
            running = {k: 0.0 for k in running}

    print(f"Exporting 81-tensor BF16 safetensors to {args.out}...")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(model.export_state_dict(), args.out)
    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
