#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.22", "numpy>=1.26"]
# ///
"""Model-free automated tests for DFlash2 training helpers (no GPU required)."""

from __future__ import annotations

import argparse
import difflib
import json
import mmap
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_dflash2_mlx as tdm

try:
    import mlx.core as mx
except ImportError:
    mx = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def write_gdex_v1(
    path: Path,
    seqs: list[tuple[int, list[int], list[list[int]]]],
    *,
    magic: bytes = b"GDEX",
    version: int = 1,
    cap_w: int = tdm.CAPTURE_W,
) -> None:
    """Write a synthetic GDEX v1 binary file matching tools/draft_export.mm."""
    with path.open("wb") as f:
        f.write(magic)
        f.write(struct.pack("<III", version, len(seqs), cap_w))
        for prompt_len, ids, caps_rows in seqs:
            total_len = len(ids)
            if len(caps_rows) != total_len:
                raise ValueError("caps_rows length must match ids length")
            f.write(struct.pack("<II", prompt_len, total_len))
            f.write(struct.pack(f"<{total_len}I", *ids))
            for row in caps_rows:
                if len(row) != cap_w:
                    raise ValueError(f"expected cap row width {cap_w}, got {len(row)}")
                f.write(struct.pack(f"<{cap_w}H", *row))


def write_q4kd_v1(
    kd_dir: Path,
    docs: list[tuple[str, list[int], list[list[int]], list[list[int]], list[list[float]]]],
    *,
    top_k: int = 4,
    fmt: str = tdm.Q4KD_FORMAT,
    cap_w: int = tdm.CAPTURE_W,
    vocab_size: int = tdm.VOCAB_SIZE,
) -> None:
    """Write a synthetic q4kd-v1 dataset directory matching tools/extract_kd.mm."""
    kd_dir.mkdir(parents=True, exist_ok=True)
    offsets: list[int] = [0]
    total_tokens = 0
    with (
        (kd_dir / "tokens.u32").open("wb") as f_tok,
        (kd_dir / "captures.bf16").open("wb") as f_cap,
        (kd_dir / "topk_ids.u32").open("wb") as f_ids,
        (kd_dir / "topk_vals.f16").open("wb") as f_vals,
        (kd_dir / "doc_meta.jsonl").open("w", encoding="utf-8") as f_meta,
    ):
        for doc_idx, (tag, ids, caps_rows, tk_ids_rows, tk_vals_rows) in enumerate(docs):
            length = len(ids)
            if len(caps_rows) != length or len(tk_ids_rows) != length or len(tk_vals_rows) != length:
                raise ValueError("all per-token lists must have matching length")
            f_tok.write(struct.pack(f"<{length}I", *ids))
            for row in caps_rows:
                f_cap.write(struct.pack(f"<{cap_w}H", *row))
            for row in tk_ids_rows:
                if len(row) != top_k:
                    raise ValueError(f"expected top_k={top_k}, got {len(row)}")
                f_ids.write(struct.pack(f"<{top_k}I", *row))
            for row in tk_vals_rows:
                if len(row) != top_k:
                    raise ValueError(f"expected top_k={top_k}, got {len(row)}")
                f_vals.write(struct.pack(f"<{top_k}e", *row))
            f_meta.write(json.dumps({"doc_idx": doc_idx, "tag": tag, "start": total_tokens, "length": length}) + "\n")
            total_tokens += length
            offsets.append(total_tokens)

    (kd_dir / "doc_offsets.u64").write_bytes(struct.pack(f"<{len(offsets)}Q", *offsets))
    meta = {
        "format": fmt,
        "target_model": "synthetic",
        "capture_layers": [20, 24, 28, 32, 36],
        "capture_width": cap_w,
        "vocab_size": vocab_size,
        "top_k": top_k,
        "num_docs": len(docs),
        "total_tokens": total_tokens,
    }
    (kd_dir / "kd_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def token_set(text: str) -> set[str]:
    stop = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
        "write",
    }
    return {tok for tok in normalize_text(text).split() if tok not in stop}


def ref_cpp_sliding_window(pos: int, s_len: int, r_len: int = tdm.BLOCK, window: int = tdm.WINDOW):
    """Exact translation of src/draft_ref.cpp:191-202 attention index ranges."""
    ctx_ok: list[list[bool]] = []
    blk_ok: list[list[bool]] = []
    for r in range(r_len):
        first = pos + r + 1 - window if pos + r + 1 > window else 0
        ctx_ok.append([first <= j < pos for j in range(s_len)])
        blk_ok.append([j <= r for j in range(r_len)])
    return ctx_ok, blk_ok


class TestGdexLoader(unittest.TestCase):
    def _make_sample_seqs(self) -> list[tuple[int, list[int], list[list[int]]]]:
        patterns = [0x0000, 0x3F80, 0xBF80, 0x7FC0, 0xFFFF, 0x1234, 0xABCD]
        specs = [(2, 5), (0, 3), (4, 4)]
        seqs: list[tuple[int, list[int], list[list[int]]]] = []
        for s_idx, (prompt_len, total_len) in enumerate(specs):
            ids = [1000 * (s_idx + 1) + t for t in range(total_len)]
            caps = [
                [patterns[(s_idx + t + c) % len(patterns)] ^ ((t * 17 + c) & 0x00FF) for c in range(tdm.CAPTURE_W)]
                for t in range(total_len)
            ]
            seqs.append((prompt_len, ids, caps))
        return seqs

    def test_index_roundtrip_and_stdlib_mmap_slices(self) -> None:
        seqs = self._make_sample_seqs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.bin"
            write_gdex_v1(p, seqs)

            entries = tdm.index_gdex(p)
            self.assertEqual(len(entries), len(seqs))
            with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                for idx, (entry, (exp_prompt, exp_ids, exp_caps)) in enumerate(zip(entries, seqs, strict=True)):
                    self.assertEqual(entry.prompt_len, exp_prompt)
                    self.assertEqual(entry.total_len, len(exp_ids))
                    self.assertEqual(entry.ids_offset % 4, 0)
                    self.assertEqual(entry.caps_offset % 2, 0)

                    got_ids = list(struct.unpack_from(f"<{entry.total_len}I", mm, entry.ids_offset))
                    self.assertEqual(got_ids, exp_ids, f"ids mismatch at seq {idx}")

                    for r_idx, exp_row in enumerate(exp_caps):
                        row_off = entry.caps_offset + r_idx * tdm.CAPTURE_W * 2
                        got_row = list(struct.unpack_from(f"<{tdm.CAPTURE_W}H", mm, row_off))
                        self.assertEqual(got_row, exp_row, f"caps mismatch at seq {idx} row {r_idx}")

    def test_empty_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.bin"
            write_gdex_v1(p, [])
            self.assertEqual(tdm.index_gdex(p), [])
            if np is not None:
                with tdm.load_gdex(p) as ds:
                    self.assertEqual(len(ds), 0)
                    with self.assertRaises(IndexError):
                        _ = ds[0]

    def test_header_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            short_f = base / "short.bin"
            short_f.write_bytes(b"GDEX\x01")
            with self.assertRaisesRegex(ValueError, "truncated header"):
                tdm.index_gdex(short_f)

            bad_magic = base / "bad_magic.bin"
            write_gdex_v1(bad_magic, [], magic=b"NOPE")
            with self.assertRaisesRegex(ValueError, "bad magic"):
                tdm.index_gdex(bad_magic)

            for bad_ver in (0, 2):
                f = base / f"ver_{bad_ver}.bin"
                write_gdex_v1(f, [], version=bad_ver)
                with self.assertRaisesRegex(ValueError, "unsupported version"):
                    tdm.index_gdex(f)

            bad_w = base / "bad_w.bin"
            write_gdex_v1(bad_w, [], cap_w=tdm.CAPTURE_W + 1)
            with self.assertRaisesRegex(ValueError, "unsupported version"):
                tdm.index_gdex(bad_w)

    def test_truncation_and_bad_prompt_len(self) -> None:
        seqs = self._make_sample_seqs()
        with tempfile.TemporaryDirectory() as td:
            full_path = Path(td) / "full.bin"
            write_gdex_v1(full_path, seqs)
            raw = full_path.read_bytes()
            entries = tdm.index_gdex(full_path)

            # Truncated sequence header for sequence 1.
            seq1_hdr_cut = entries[1].ids_offset - 4
            f_hdr = Path(td) / "trunc_hdr.bin"
            f_hdr.write_bytes(raw[:seq1_hdr_cut])
            with self.assertRaisesRegex(ValueError, "truncated sequence header"):
                tdm.index_gdex(f_hdr)

            # Truncated token_ids payload inside sequence 0.
            f_ids = Path(td) / "trunc_ids.bin"
            f_ids.write_bytes(raw[: entries[0].ids_offset + 4])
            with self.assertRaisesRegex(ValueError, "truncated sequence payload"):
                tdm.index_gdex(f_ids)

            # Truncated captures payload inside last sequence (missing 2 bytes).
            f_caps = Path(td) / "trunc_caps.bin"
            f_caps.write_bytes(raw[:-2])
            with self.assertRaisesRegex(ValueError, "truncated sequence payload"):
                tdm.index_gdex(f_caps)

            # Invalid prompt_len > total_len.
            f_plen = Path(td) / "bad_prompt_len.bin"
            write_gdex_v1(f_plen, [(5, [1, 2, 3], [[0] * tdm.CAPTURE_W for _ in range(3)])])
            with self.assertRaisesRegex(ValueError, "prompt_len=5 > total_len=3"):
                tdm.index_gdex(f_plen)

    @unittest.skipUnless(np is not None, "numpy not installed; run with `uv run --with numpy`")
    def test_memmap_dataset_roundtrip_and_readonly(self) -> None:
        seqs = self._make_sample_seqs()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.bin"
            write_gdex_v1(p, seqs)
            with tdm.load_gdex(p) as ds:
                self.assertEqual(len(ds), len(seqs))
                # Verify negative indexing matches positive indexing.
                neg_prompt, neg_ids, neg_caps = ds[-1]
                pos_prompt, pos_ids, pos_caps = ds[len(seqs) - 1]
                self.assertEqual(neg_prompt, pos_prompt)
                self.assertTrue(np.array_equal(neg_ids, pos_ids))
                self.assertTrue(np.array_equal(neg_caps, pos_caps))

                kept_caps = None
                for idx, (exp_prompt, exp_ids, exp_caps) in enumerate(seqs):
                    prompt_len, ids, caps = ds[idx]
                    self.assertEqual(prompt_len, exp_prompt)
                    self.assertEqual(ids.dtype, np.int32)
                    self.assertEqual(caps.dtype, np.uint16)
                    self.assertEqual(caps.shape, (len(exp_ids), tdm.CAPTURE_W))
                    self.assertFalse(caps.flags.writeable)
                    self.assertIsNotNone(caps.base)
                    self.assertTrue(np.array_equal(ids, np.array(exp_ids, dtype=np.int32)))
                    self.assertTrue(np.array_equal(caps, np.array(exp_caps, dtype=np.uint16)))
                    if idx == 0:
                        kept_caps = caps

            # Closed dataset raises cleanly on access, while previously returned views remain safe to read.
            with self.assertRaisesRegex(RuntimeError, "closed"):
                _ = ds[0]
            assert kept_caps is not None
            self.assertTrue(np.array_equal(kept_caps, np.array(seqs[0][2], dtype=np.uint16)))

    @unittest.skipUnless(np is not None, "numpy not installed; run with `uv run`")
    def test_rejects_trailing_bytes_and_bad_token_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_trail = Path(td) / "trailing.bin"
            write_gdex_v1(p_trail, [(1, [10, 11], [[1] * tdm.CAPTURE_W, [2] * tdm.CAPTURE_W])])
            p_trail.write_bytes(p_trail.read_bytes() + b"\x00\x00\x00\x00")
            with self.assertRaisesRegex(ValueError, "trailing bytes"):
                tdm.index_gdex(p_trail)

            p_bad = Path(td) / "bad_tok.bin"
            write_gdex_v1(p_bad, [(1, [10, tdm.VOCAB_SIZE], [[1] * tdm.CAPTURE_W, [2] * tdm.CAPTURE_W])])
            with tdm.GdexDataset(p_bad) as ds, self.assertRaisesRegex(ValueError, "out-of-range token id"):
                _ = ds[0]


class TestSlidingWindowMask(unittest.TestCase):
    def test_parity_with_draft_ref_cpp(self) -> None:
        positions = [0, 1, 50, 2040, 2047, 2048, 2049, 2250, 3000]
        for pos in positions:
            # Include both exact s_len == pos and extra future context slots s_len == pos + 10.
            for s_len in (pos, pos + 10):
                got_ctx, got_blk = tdm.sliding_window_mask(pos, s_len, r_len=tdm.BLOCK, window=tdm.WINDOW)
                exp_ctx, exp_blk = ref_cpp_sliding_window(pos, s_len, r_len=tdm.BLOCK, window=tdm.WINDOW)
                self.assertEqual(got_ctx, exp_ctx, f"ctx mask mismatch at pos={pos}, s_len={s_len}")
                self.assertEqual(got_blk, exp_blk, f"blk mask mismatch at pos={pos}, s_len={s_len}")
                for r in range(tdm.BLOCK):
                    attended = sum(got_ctx[r]) + sum(got_blk[r])
                    self.assertEqual(
                        attended,
                        min(pos + r + 1, tdm.WINDOW),
                        f"attended count mismatch at pos={pos}, r={r}, s_len={s_len}",
                    )

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_mlx_forward_blocks_sliding_window_perturbation(self) -> None:
        orig_window = tdm.WINDOW
        try:
            tdm.WINDOW = window = 12
            mx.set_default_device(mx.cpu)
            mx.random.seed(0)
            layer = tdm.DFlash2Layer()
            # Identity tap-0 conv isolates attention per block row.
            layer.attn_dyn.weight = mx.zeros_like(layer.attn_dyn.weight)
            layer.mlp_dyn.weight = mx.zeros_like(layer.mlp_dyn.weight)
            base = np.zeros((2, 2, tdm.H), dtype=np.float32)
            base[:, 0] = 1.0
            layer.attn_base = mx.array(base)
            layer.mlp_base = mx.array(base)
            s_len = 24
            cos, sin = tdm.precompute_rope(s_len + 32)
            h = mx.random.normal((1, tdm.BLOCK, tdm.H))
            k = mx.random.normal((s_len, tdm.KV_HEADS, tdm.HEAD_DIM))
            v = mx.random.normal((s_len, tdm.KV_HEADS, tdm.HEAD_DIM))
            for pos in (0, 1, 5, 11, 12, 13, 20):
                anc = mx.array([pos], dtype=mx.int32)
                ref = np.array(layer.forward_blocks(h, k, v, anc, cos, sin))
                for j in range(s_len):
                    v2 = np.array(v)
                    v2[j] += 50.0
                    out = np.array(layer.forward_blocks(h, k, mx.array(v2), anc, cos, sin))
                    changed = [bool(np.abs(out[0, r] - ref[0, r]).max() > 1e-6) for r in range(tdm.BLOCK)]
                    want = [max(0, pos + r + 1 - window) <= j < pos for r in range(tdm.BLOCK)]
                    self.assertEqual(changed, want, f"ctx mask mismatch at pos={pos}, slot={j}")
            pos = 13
            anc = mx.array([pos], dtype=mx.int32)
            ref = np.array(layer.forward_blocks(h, k, v, anc, cos, sin))
            rng = np.random.default_rng(7)
            for j in range(tdm.BLOCK):
                h2 = np.array(h)
                h2[0, j] = rng.normal(size=tdm.H)
                out = np.array(layer.forward_blocks(mx.array(h2), k, v, anc, cos, sin))
                changed = [bool(np.abs(out[0, r] - ref[0, r]).max() > 1e-6) for r in range(tdm.BLOCK)]
                want = [j <= r for r in range(tdm.BLOCK)]
                self.assertEqual(changed, want, f"blk mask mismatch at slot={j}")
        finally:
            tdm.WINDOW = orig_window


class TestBalancedPrompts(unittest.TestCase):
    def test_balanced_prompts_valid_unique_and_disjoint_from_bench(self) -> None:
        balanced_path = SCRIPT_DIR / "balanced_prompts.jsonl"
        bench_path = REPO_ROOT / "tools" / "bench_prompts.json"

        lines = [ln for ln in balanced_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 200, f"expected 200 prompts, found {len(lines)}")

        prompts: list[str] = []
        seen_norm: dict[str, int] = {}
        for i, line in enumerate(lines, start=1):
            obj = json.loads(line)
            self.assertIsInstance(obj, dict, f"line {i} is not a JSON object")
            prompt = obj.get("prompt")
            self.assertIsInstance(prompt, str, f"line {i} missing string 'prompt'")
            self.assertTrue(prompt.strip(), f"line {i} has empty prompt")
            norm = normalize_text(prompt)
            self.assertNotIn(norm, seen_norm, f"duplicate prompt on lines {seen_norm.get(norm)} and {i}")
            seen_norm[norm] = i
            prompts.append(prompt)

        bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        bench_prompts = [entry["text"] for group in bench_data.values() for entry in group]
        self.assertGreater(len(bench_prompts), 0)

        for bp in bench_prompts:
            bp_norm = normalize_text(bp)
            bp_toks = token_set(bp)
            for i, p in enumerate(prompts, start=1):
                p_norm = normalize_text(p)
                p_toks = token_set(p)
                self.assertNotEqual(p_norm, bp_norm, f"exact match with bench prompt on line {i}")
                ratio = difflib.SequenceMatcher(None, p_norm, bp_norm, autojunk=False).ratio()
                self.assertLess(
                    ratio,
                    0.55,
                    f"too similar (ratio={ratio:.2f}) to bench prompt on line {i}: {p[:80]!r}",
                )
                union = len(p_toks | bp_toks)
                jaccard = len(p_toks & bp_toks) / union if union else 0.0
                self.assertLess(
                    jaccard,
                    0.35,
                    f"too much token overlap (jaccard={jaccard:.2f}) with bench prompt on line {i}: {p[:80]!r}",
                )


class TestTrainerV2Helpers(unittest.TestCase):
    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_top16_selector_loss_injects_missing_target_and_grads_sel_proj(self) -> None:
        mx.set_default_device(mx.cpu)
        mx.random.seed(123)
        b_sz, p_len, h_dim, v_dim, sel_dim = 2, tdm.PROPOSALS, 32, 64, 16
        normed = mx.random.normal((b_sz, p_len, h_dim))
        head = mx.random.normal((v_dim, h_dim))
        sel_proj_w = mx.random.normal((sel_dim, h_dim))
        sel_pred = mx.random.normal((v_dim, sel_dim))
        sel_succ = mx.random.normal((v_dim, sel_dim))
        prev_ids = mx.zeros((b_sz, p_len), dtype=mx.int32)
        # Force target to the worst base-logit token so target injection into slot 0 is exercised.
        base_now = np.array(normed @ head.T)
        worst_tgt = mx.array(np.argmin(base_now, axis=-1).astype(np.int32))
        valid_w = mx.ones((b_sz, p_len), dtype=mx.float32)

        def fn(sp_w, nrm):
            tot, b_l, s_l, l_s, e_s = tdm.compute_top16_selector_loss(
                nrm, head, sp_w, sel_pred, sel_succ, prev_ids, worst_tgt, valid_w, sel_weight=1.0
            )
            return tot, (b_l, s_l, l_s, e_s)

        (tot, (b_l, s_l, l_s, e_s)), (g_sp, g_nrm) = mx.value_and_grad(fn, argnums=(0, 1))(sel_proj_w, normed)
        mx.eval(tot, b_l, s_l, l_s, e_s, g_sp, g_nrm)
        self.assertTrue(np.isfinite(float(tot.item())))
        self.assertGreater(float(b_l.item()), 0.0)
        self.assertGreater(float(s_l.item()), 0.0)
        self.assertGreater(float(l_s.item()), 0.0)
        self.assertGreater(float(e_s.item()), 0.0)
        self.assertGreater(float(mx.abs(g_sp).sum().item()), 0.0, "sel_proj must receive non-zero gradient")
        self.assertGreater(float(mx.abs(g_nrm).sum().item()), 0.0)

    def test_validate_args_rejects_invalid_and_non_finite_flags(self) -> None:
        def make_args(**overrides):
            base = {
                "data": [Path("sample.bin")],
                "kd_dir": None,
                "lr": 2e-5,
                "warmup_frac": 0.05,
                "grad_accum": 4,
                "epochs": 2,
                "loss_mode": "full",
                "base_weight": 0.0,
                "kl_weight": None,
                "ce_weight": None,
                "sel_weight": 1.0,
                "kd_temp": 1.0,
                "detach_unary": False,
                "scale_reg": 0.0,
                "anchor_reg": 0.0,
                "pos_decay": 0.65,
                "soup_alpha": 1.0,
                "anchors_per_seq": 16,
                "eval_frac": 0.15,
            }
            base.update(overrides)
            return argparse.Namespace(**base)

        tdm.validate_args(make_args())
        tdm.validate_args(make_args(eval_frac=0.0, warmup_frac=0.0, loss_mode="top16", detach_unary=True))
        # KD mode defaults and explicit weights.
        tdm.validate_args(make_args(data=None, kd_dir=Path("kd"), base_weight=None, sel_weight=None))
        tdm.validate_args(
            make_args(
                data=None,
                kd_dir=Path("kd"),
                base_weight=None,
                kl_weight=1.0,
                ce_weight=0.1,
                sel_weight=0.1,
                kd_temp=1.5,
            )
        )
        for bad in (
            {"data": None, "kd_dir": None},
            {"data": [Path("a.bin")], "kd_dir": Path("kd")},
            {"kl_weight": 1.0},
            {"ce_weight": 0.1},
            {"data": None, "kd_dir": Path("kd"), "base_weight": 0.1},
            {
                "data": None,
                "kd_dir": Path("kd"),
                "base_weight": None,
                "kl_weight": 0.0,
                "ce_weight": 0.0,
                "sel_weight": 0.0,
            },
            {"data": None, "kd_dir": Path("kd"), "base_weight": None, "kl_weight": -0.1},
            {"data": None, "kd_dir": Path("kd"), "base_weight": None, "kd_temp": 0.0},
            {"data": None, "kd_dir": Path("kd"), "base_weight": None, "kd_temp": float("nan")},
            {"lr": 0.0},
            {"lr": float("nan")},
            {"warmup_frac": 1.0},
            {"warmup_frac": 7.0},
            {"eval_frac": 1.0},
            {"eval_frac": -0.1},
            {"pos_decay": float("nan")},
            {"pos_decay": 0.0},
            {"detach_unary": True, "loss_mode": "full"},
            {"base_weight": 0.0, "sel_weight": 0.0},
            {"soup_alpha": 0.0},
            {"soup_alpha": 1.5},
            {"grad_accum": 0},
            {"epochs": 0},
            {"anchors_per_seq": 0},
            {"scale_reg": -0.1},
            {"anchor_reg": -0.1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tdm.validate_args(make_args(**bad))

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_af4g32_quantize_dequant_matches_reference_formula(self) -> None:
        mx.set_default_device(mx.cpu)
        rng = np.random.default_rng(7)
        w_np = rng.normal(0.0, 0.25, size=(12, 64)).astype(np.float32)
        # Include exact half-integer points (0.5, 2.5, 4.5, 14.5) to verify half-away-from-zero rounding.
        tie_row = np.zeros(64, dtype=np.float32)
        tie_row[0] = 0.0
        tie_row[1] = 15.0
        tie_row[2:6] = [0.5, 2.5, 4.5, 14.5]
        tie_row[32] = 0.0
        tie_row[33] = 15.0
        tie_row[34:38] = [1.5, 3.5, 6.5, 13.5]
        w_np[0] = tie_row
        q_mx = tdm.quantize_af4g32_dequant(mx.array(w_np), chunk_rows=5)
        mx.eval(q_mx)
        q_np = np.array(q_mx)
        self.assertEqual(q_np.shape, w_np.shape)
        # Verify exact match against packAf4G32TileRowF32 in src/draft.mm (invStep + half-away-from-zero).
        for r in range(w_np.shape[0]):
            for g in range(2):
                sl = w_np[r, g * 32 : (g + 1) * 32]
                mn = np.float32(sl.min())
                step = np.float32(max(float(np.float32(sl.max() - mn) / np.float32(15.0)), 1e-7))
                inv_step = np.float32(np.float32(1.0) / step)
                code = np.clip(np.floor((sl - mn) * inv_step + np.float32(0.5)), 0.0, 15.0)
                ref = code * np.float32(np.float16(step)) + np.float32(np.float16(mn))
                np.testing.assert_allclose(q_np[r, g * 32 : (g + 1) * 32], ref, rtol=1e-5, atol=1e-5)
        # Specifically confirm 0.5 -> 1, 2.5 -> 3, 4.5 -> 5, 14.5 -> 15 (not round-to-even 0, 2, 4, 14).
        np.testing.assert_allclose(q_np[0, 2:6], [1.0, 3.0, 5.0, 15.0], atol=1e-5)

    @unittest.skipUnless(mx is not None, "mlx not installed; run with `uv run`")
    def test_warmup_cosine_lr_schedule(self) -> None:
        mx.set_default_device(mx.cpu)
        sched = tdm.make_lr_schedule(1e-4, total_steps=100, warmup_frac=0.1)
        lr0 = float(sched(0).item())
        lr4 = float(sched(4).item())
        lr9 = float(sched(9).item())
        lr55 = float(sched(55).item())
        lr99 = float(sched(99).item())
        self.assertAlmostEqual(lr0, 1e-5, places=7, msg="step 0 must take a nonzero warmup step")
        self.assertGreater(lr4, lr0)
        self.assertAlmostEqual(lr9, 1e-4, places=6)
        self.assertGreater(lr55, lr99)
        self.assertLess(lr55, lr9)
        self.assertLess(lr99, 1e-5)

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_all_masked_targets_and_per_position_scale_invariance(self) -> None:
        mx.set_default_device(mx.cpu)
        mx.random.seed(5)
        b_sz, p_len, h_dim, v_dim, sel_dim = 2, tdm.PROPOSALS, 32, 48, 16
        normed = mx.random.normal((b_sz, p_len, h_dim))
        head = mx.random.normal((v_dim, h_dim))
        sel_proj_w = mx.random.normal((sel_dim, h_dim))
        sel_pred = mx.random.normal((v_dim, sel_dim))
        sel_succ = mx.random.normal((v_dim, sel_dim))
        prev_ids = mx.zeros((b_sz, p_len), dtype=mx.int32)
        tgt = mx.zeros((b_sz, p_len), dtype=mx.int32)
        zero_w = mx.zeros((b_sz, p_len), dtype=mx.float32)

        def all_masked_fn(sp_w, nrm):
            tot, b_l, s_l, l_s, e_s = tdm.compute_dflash_loss(
                nrm, head, sp_w, sel_pred, sel_succ, prev_ids, tgt, zero_w, loss_mode="full", base_weight=0.5
            )
            return tot + (l_s - 2.0) ** 2 * (mx.sum(zero_w) > 0.0).astype(mx.float32), (b_l, s_l, l_s, e_s)

        (tot, (b_l, s_l, l_s, e_s)), (g_sp, g_nrm) = mx.value_and_grad(all_masked_fn, argnums=(0, 1))(
            sel_proj_w, normed
        )
        mx.eval(tot, b_l, s_l, l_s, e_s, g_sp, g_nrm)
        for val in (tot, b_l, s_l, l_s, e_s):
            self.assertEqual(float(val.item()), 0.0)
        self.assertEqual(float(mx.abs(g_sp).sum().item()), 0.0)
        self.assertEqual(float(mx.abs(g_nrm).sum().item()), 0.0)

        # Verify l_std/e_std are invariant to constant per-position logit offsets and uninjected target changes.
        ones_w = mx.ones((b_sz, p_len), dtype=mx.float32)
        _, _, _, l1, e1 = tdm.compute_dflash_loss(
            normed, head, sel_proj_w, sel_pred, sel_succ, prev_ids, tgt, ones_w, loss_mode="top16"
        )
        alt_tgt = mx.full((b_sz, p_len), v_dim - 1, dtype=mx.int32)
        _, _, _, l2, e2 = tdm.compute_dflash_loss(
            normed, head, sel_proj_w, sel_pred, sel_succ, prev_ids, alt_tgt, ones_w, loss_mode="top16"
        )
        mx.eval(l1, e1, l2, e2)
        self.assertAlmostEqual(float(l1.item()), float(l2.item()), places=6)
        self.assertAlmostEqual(float(e1.item()), float(e2.item()), places=6)

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_l2_anchor_penalty_and_freeze_sel_proj(self) -> None:
        mx.set_default_device(mx.cpu)
        model = tdm.DFlash2Model()
        model.sel_proj.freeze()
        init_p = tdm.tree_map(lambda p: mx.stop_gradient(mx.array(p)), model.trainable_parameters())
        self.assertEqual(model.trainable_parameters().get("sel_proj", {}), {})
        zero_pen = tdm.l2_anchor_penalty(model.trainable_parameters(), init_p)
        mx.eval(zero_pen)
        self.assertEqual(float(zero_pen.item()), 0.0)
        model.norm.weight = model.norm.weight + 1.0
        moved_pen = tdm.l2_anchor_penalty(model.trainable_parameters(), init_p)
        mx.eval(moved_pen)
        self.assertAlmostEqual(float(moved_pen.item()), 0.5 * tdm.H, places=3)

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_eval_seqs_runs_end_to_end_on_synthetic_data(self) -> None:
        mx.set_default_device(mx.cpu)
        mx.random.seed(11)
        model = tdm.DFlash2Model()
        v_small = 32
        embed = mx.random.normal((tdm.VOCAB_SIZE, tdm.H)).astype(mx.bfloat16)
        head = mx.random.normal((v_small, tdm.H)).astype(mx.bfloat16)
        sel_pred = mx.random.normal((tdm.VOCAB_SIZE, tdm.SEL_DIM)).astype(mx.float32)
        sel_succ = mx.random.normal((v_small, tdm.SEL_DIM)).astype(mx.bfloat16)
        cos_t, sin_t = tdm.precompute_rope(32)
        ids = np.arange(1, 13, dtype=np.int32)
        caps = np.full((12, tdm.CAPTURE_W), 0x3C00, dtype=np.uint16)
        ev = tdm.eval_seqs(
            model,
            [(2, ids, caps)],
            embed,
            head,
            sel_pred,
            sel_succ,
            cos_t,
            sin_t,
            anchors_per_seq=2,
            compute_dtype=mx.bfloat16,
        )
        self.assertEqual(ev["anchors"], 2)
        self.assertGreater(float(ev["base_ce"]), 0.0)
        self.assertGreater(float(ev["full_ce"]), 0.0)
        self.assertGreater(float(ev["sel_ce"]), 0.0)
        self.assertGreaterEqual(float(ev["l_std"]), 0.0)
        self.assertEqual(len(ev["accs"]), tdm.PROPOSALS)

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_full_loss_mode_updates_sel_proj_and_matches_joint_ce(self) -> None:
        mx.set_default_device(mx.cpu)
        mx.random.seed(99)
        b_sz, p_len, h_dim, v_dim, sel_dim = 2, tdm.PROPOSALS, 32, 48, 16
        normed = mx.random.normal((b_sz, p_len, h_dim)).astype(mx.bfloat16)
        head = mx.random.normal((v_dim, h_dim)).astype(mx.bfloat16)
        sel_proj_w = mx.random.normal((sel_dim, h_dim))
        sel_pred = mx.random.normal((v_dim, sel_dim))
        sel_succ = mx.random.normal((v_dim, sel_dim)).astype(mx.bfloat16)
        prev_ids = mx.zeros((b_sz, p_len), dtype=mx.int32)
        tgt = mx.array(np.arange(b_sz * p_len, dtype=np.int32).reshape(b_sz, p_len) % v_dim)
        valid_w = mx.ones((b_sz, p_len), dtype=mx.float32)

        def fn(sp_w, nrm):
            tot, b_l, s_l, l_s, e_s = tdm.compute_dflash_loss(
                nrm,
                head,
                sp_w,
                sel_pred,
                sel_succ,
                prev_ids,
                tgt,
                valid_w,
                loss_mode="full",
                base_weight=0.0,
                sel_weight=1.0,
            )
            return tot, (b_l, s_l, l_s, e_s)

        (tot, (b_l, s_l, l_s, e_s)), (g_sp, g_nrm) = mx.value_and_grad(fn, argnums=(0, 1))(sel_proj_w, normed)
        mx.eval(tot, b_l, s_l, l_s, e_s, g_sp, g_nrm)
        self.assertAlmostEqual(float(tot.item()), float(s_l.item()), places=5)
        self.assertGreater(float(mx.abs(g_sp).sum().item()), 0.0)
        self.assertGreater(float(mx.abs(g_nrm).sum().item()), 0.0)

    @unittest.skipUnless(np is not None, "numpy not installed; run with `uv run`")
    def test_multi_gdex_dataset_concatenation_and_empty_shard(self) -> None:
        seqs_a = [(1, [10, 11, 12], [[1] * tdm.CAPTURE_W for _ in range(3)])]
        seqs_b: list[tuple[int, list[int], list[list[int]]]] = []
        seqs_c = [
            (2, [20, 21, 22, 23], [[2] * tdm.CAPTURE_W for _ in range(4)]),
            (1, [30, 31], [[3] * tdm.CAPTURE_W for _ in range(2)]),
        ]
        with tempfile.TemporaryDirectory() as td:
            pa, pb, pc = Path(td) / "a.bin", Path(td) / "b.bin", Path(td) / "c.bin"
            write_gdex_v1(pa, seqs_a)
            write_gdex_v1(pb, seqs_b)
            write_gdex_v1(pc, seqs_c)
            with tdm.load_gdex_many([pa, pb, pc]) as ds:
                self.assertEqual(len(ds), 3)
                self.assertEqual(len(ds.entries), 3)
                self.assertEqual(ds[0][1].tolist(), [10, 11, 12])
                self.assertEqual(ds[1][1].tolist(), [20, 21, 22, 23])
                self.assertEqual(ds[-1][1].tolist(), [30, 31])
                self.assertEqual([item[0] for item in ds], [1, 2, 1])
                with self.assertRaises(IndexError):
                    _ = ds[3]
            with self.assertRaisesRegex(RuntimeError, "closed"):
                _ = ds[0]
            with self.assertRaisesRegex(ValueError, "duplicate GDEX shard path"):
                _ = tdm.load_gdex_many([pa, pa])

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_export_updates_sel_proj_atomically(self) -> None:
        mx.set_default_device(mx.cpu)
        model = tdm.DFlash2Model()
        # Populate raw_orig with zeros for all keys expected by export_model plus a sentinel frozen codebook.
        raw_orig: dict[str, np.ndarray] = {
            "fc.weight": np.zeros((tdm.H, tdm.CAPTURE_W), dtype=np.uint16),
            "hidden_norm.weight": np.zeros((tdm.H,), dtype=np.uint16),
            "norm.weight": np.zeros((tdm.H,), dtype=np.uint16),
            "candidate_selector.hidden_projection.weight": np.zeros((tdm.SEL_DIM, tdm.H), dtype=np.uint16),
            "candidate_selector.predecessor_codebook": np.full((4, tdm.SEL_DIM), 0x3F80, dtype=np.uint16),
        }
        # Set sel_proj to 2.0 (BF16 = 0x4000) and verify export writes it atomically via Path.replace.
        model.sel_proj.weight = mx.full((tdm.SEL_DIM, tdm.H), 2.0, dtype=mx.float32)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            src_dir = Path(td) / "src"
            src_dir.mkdir()
            orig_replace = Path.replace
            replaced: list[tuple[str, str]] = []

            def spy_replace(self_p: Path, target: Path):
                replaced.append((self_p.name, Path(target).name))
                return orig_replace(self_p, target)

            with mock.patch.object(Path, "replace", spy_replace):
                tdm.export_model(model, raw_orig, out_dir, src_dir)
            self.assertEqual(replaced, [("model.safetensors.tmp", "model.safetensors")])
            self.assertFalse((out_dir / "model.safetensors.tmp").exists())
            reloaded = tdm.read_safetensors_bf16(out_dir / "model.safetensors")
            self.assertTrue(np.all(reloaded["candidate_selector.hidden_projection.weight"] == 0x4000))
            self.assertTrue(np.all(reloaded["candidate_selector.predecessor_codebook"] == 0x3F80))

            # Verify 50/50 weight soup averages updated tensors (0.0 and 2.0 -> 1.0 = 0x3F80) while leaving frozen intact.
            soup_dir = Path(td) / "soup"
            tdm.export_model(model, raw_orig, soup_dir, src_dir, soup_alpha=0.5)
            reloaded_soup = tdm.read_safetensors_bf16(soup_dir / "model.safetensors")
            self.assertTrue(np.all(reloaded_soup["candidate_selector.hidden_projection.weight"] == 0x3F80))
            self.assertTrue(np.all(reloaded_soup["candidate_selector.predecessor_codebook"] == 0x3F80))

            # Verify skip_sel_proj leaves frozen sel_proj untouched even if modified in memory.
            skip_dir = Path(td) / "skip"
            tdm.export_model(model, raw_orig, skip_dir, src_dir, skip_sel_proj=True)
            reloaded_skip = tdm.read_safetensors_bf16(skip_dir / "model.safetensors")
            self.assertTrue(np.all(reloaded_skip["candidate_selector.hidden_projection.weight"] == 0x0000))


class TestQ4kdDatasetAndLoss(unittest.TestCase):
    def _make_sample_docs(
        self, top_k: int = 4
    ) -> list[tuple[str, list[int], list[list[int]], list[list[int]], list[list[float]]]]:
        specs = [
            ("onpolicy_harvest_prose", 20, 100),
            ("onpolicy_bench_prose", 18, 200),
            ("docs_prose", 16, 300),
            ("onpolicy_heldout_code", 16, 400),
        ]
        docs = []
        for d_idx, (tag, length, base_tok) in enumerate(specs):
            ids = [base_tok + t for t in range(length)]
            caps = [
                [((d_idx + 1) * 0x1000 + (t * 31 + c)) & 0xFFFF for c in range(tdm.CAPTURE_W)] for t in range(length)
            ]
            tk_ids = [[base_tok + t + k + 1 for k in range(top_k)] for t in range(length)]
            tk_vals = [[5.0 - 0.5 * k - 0.01 * t for k in range(top_k)] for t in range(length)]
            docs.append((tag, ids, caps, tk_ids, tk_vals))
        return docs

    def test_index_q4kd_excludes_bench_and_validates_boundaries(self) -> None:
        docs = self._make_sample_docs(top_k=4)
        with tempfile.TemporaryDirectory() as td:
            kd_dir = Path(td) / "kd"
            write_q4kd_v1(kd_dir, docs, top_k=4)

            idx = tdm.index_q4kd(kd_dir)
            self.assertEqual(idx.num_docs, 4)
            self.assertEqual(idx.excluded_docs, 2)
            self.assertEqual([e.tag for e in idx.entries], ["onpolicy_harvest_prose", "docs_prose"])
            self.assertEqual([(e.start, e.length) for e in idx.entries], [(0, 20), (38, 16)])

            # Empty exclusion prefix retains all docs.
            idx_all = tdm.index_q4kd(kd_dir, exclude_prefixes=())
            self.assertEqual(len(idx_all.entries), 4)
            self.assertEqual(idx_all.excluded_docs, 0)

            # Empty dataset is handled cleanly.
            empty_dir = Path(td) / "empty"
            write_q4kd_v1(empty_dir, [], top_k=4)
            idx_empty = tdm.index_q4kd(empty_dir)
            self.assertEqual(idx_empty.total_tokens, 0)
            self.assertEqual(idx_empty.entries, [])

            # Bad format rejected.
            bad_fmt = Path(td) / "bad_fmt"
            write_q4kd_v1(bad_fmt, docs[:1], top_k=4, fmt="q4kd-v99")
            with self.assertRaisesRegex(ValueError, "unsupported format"):
                tdm.index_q4kd(bad_fmt)

            # Truncated binary rejected.
            trunc_dir = Path(td) / "trunc"
            write_q4kd_v1(trunc_dir, docs[:1], top_k=4)
            raw = (trunc_dir / "topk_vals.f16").read_bytes()
            (trunc_dir / "topk_vals.f16").write_bytes(raw[:-2])
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                tdm.index_q4kd(trunc_dir)

            # Non-monotonic doc_offsets rejected.
            bad_off = Path(td) / "bad_off"
            write_q4kd_v1(bad_off, docs[:2], top_k=4)
            (bad_off / "doc_offsets.u64").write_bytes(struct.pack("<3Q", 0, 25, 38))
            with self.assertRaisesRegex(ValueError, "disagrees with doc_offsets"):
                tdm.index_q4kd(bad_off)

            (bad_off / "doc_offsets.u64").write_bytes(struct.pack("<3Q", 0, 40, 38))
            with self.assertRaisesRegex(ValueError, "non-monotonic doc_offsets"):
                tdm.index_q4kd(bad_off)

    def test_find_kd_start_anchor_detects_qwen4_assistant_header(self) -> None:
        # Non-chat doc falls back to min_ctx.
        plain = list(range(10, 40))
        self.assertEqual(tdm.find_kd_start_anchor(plain, min_ctx=8, assistant_only=True), 8)
        # Chat doc with <|im_start|>assistant\n<think></think> starts immediately after </think>.
        chat_think = [1] * 20 + list(tdm.QWEN4_ASSISTANT_PREFIX) + list(tdm.QWEN4_EMPTY_THINK) + [2] * 30
        self.assertEqual(tdm.find_kd_start_anchor(chat_think, min_ctx=8, assistant_only=True), 25)
        self.assertEqual(tdm.find_kd_start_anchor(chat_think, min_ctx=8, assistant_only=False), 8)
        # Chat doc without empty think tag starts right after <|im_start|>assistant\n.
        chat_plain = [1] * 12 + list(tdm.QWEN4_ASSISTANT_PREFIX) + [99, 100, 101]
        self.assertEqual(tdm.find_kd_start_anchor(chat_plain, min_ctx=8, assistant_only=True), 15)

    @unittest.skipUnless(np is not None, "numpy not installed; run with `uv run`")
    def test_q4kd_memmap_doc_boundaries_and_readonly(self) -> None:
        docs = self._make_sample_docs(top_k=4)
        with tempfile.TemporaryDirectory() as td:
            kd_dir = Path(td) / "kd"
            write_q4kd_v1(kd_dir, docs, top_k=4)

            with tdm.load_q4kd(kd_dir) as ds:
                self.assertEqual(len(ds), 2)
                self.assertEqual(ds.excluded_docs, 2)
                self.assertEqual(ds.top_k, 4)

                # Negative indexing matches last retained doc ("docs_prose", original doc 2).
                tag_neg, ids_neg, caps_neg, tk_ids_neg, tk_vals_neg = ds[-1]
                tag_pos, ids_pos, caps_pos, tk_ids_pos, tk_vals_pos = ds[1]
                self.assertEqual(tag_neg, "docs_prose")
                self.assertEqual(tag_neg, tag_pos)
                self.assertTrue(np.array_equal(ids_neg, ids_pos))
                self.assertTrue(np.array_equal(caps_neg, caps_pos))
                self.assertTrue(np.array_equal(tk_ids_neg, tk_ids_pos))
                self.assertTrue(np.array_equal(tk_vals_neg, tk_vals_pos))

                # Doc 0 and doc 1 slices strictly respect doc boundaries (skipping excluded doc 1).
                expected_kept = [docs[0], docs[2]]
                kept_caps = None
                for i, (exp_tag, exp_ids, exp_caps, exp_tk_ids, exp_tk_vals) in enumerate(expected_kept):
                    tag, ids, caps, tk_ids, tk_vals = ds[i]
                    self.assertEqual(tag, exp_tag)
                    self.assertEqual(ids.dtype, np.int32)
                    self.assertEqual(caps.dtype, np.uint16)
                    self.assertEqual(tk_ids.dtype, np.uint32)
                    self.assertEqual(tk_vals.dtype, np.float16)
                    self.assertFalse(caps.flags.writeable)
                    self.assertFalse(tk_ids.flags.writeable)
                    self.assertFalse(tk_vals.flags.writeable)
                    self.assertIsNotNone(caps.base)
                    self.assertTrue(np.array_equal(ids, np.array(exp_ids, dtype=np.int32)))
                    self.assertTrue(np.array_equal(caps, np.array(exp_caps, dtype=np.uint16)))
                    self.assertTrue(np.array_equal(tk_ids, np.array(exp_tk_ids, dtype=np.uint32)))
                    np.testing.assert_allclose(tk_vals, np.array(exp_tk_vals, dtype=np.float16))
                    if i == 0:
                        kept_caps = caps

                with self.assertRaises(IndexError):
                    _ = ds[2]

            # Closed dataset raises cleanly while previously returned views remain safe to read.
            with self.assertRaisesRegex(RuntimeError, "closed"):
                _ = ds[0]
            assert kept_caps is not None
            self.assertTrue(np.array_equal(kept_caps, np.array(docs[0][2], dtype=np.uint16)))

            # Out-of-range topk_id rejected on access.
            bad_tok_dir = Path(td) / "bad_topk"
            bad_docs = [(docs[0][0], docs[0][1], docs[0][2], [[tdm.VOCAB_SIZE, 1, 2, 3]] * len(docs[0][1]), docs[0][4])]
            write_q4kd_v1(bad_tok_dir, bad_docs, top_k=4)
            with tdm.load_q4kd(bad_tok_dir) as ds_bad, self.assertRaisesRegex(ValueError, "out-of-range topk_id"):
                _ = ds_bad[0]

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_topk_kl_zero_at_match_and_exact_gradient(self) -> None:
        mx.set_default_device(mx.cpu)
        tk_ids = mx.array([[[0, 1, 2, 3, 4, 5, 6, 7]]], dtype=mx.int32)
        tk_vals = mx.array([[[3.2, 1.5, -0.4, 0.8, -1.2, 2.1, 0.0, -2.5]]], dtype=mx.float32)
        pos_w = mx.ones((1, 1), dtype=mx.float32)

        # Exact match over full narrow vocab gives 0.0 KL and 0.0 gradient at both T=1 and T=2.
        for temp in (1.0, 2.0):

            def kl_fn(logits, t=temp):
                loss, _ = tdm.compute_topk_kl_loss(logits, tk_ids, tk_vals, pos_w, kd_temp=t)
                return loss

            val, grad = mx.value_and_grad(kl_fn)(tk_vals)
            mx.eval(val, grad)
            self.assertAlmostEqual(float(val.item()), 0.0, places=6)
            self.assertLess(float(mx.abs(grad).max().item()), 1e-6)

            # Analytical gradient check: d[T^2 KL(q_T || p_T)] / dz = T * (p_T - q_T).
            student = mx.array([[[0.5, -0.5, 1.0, 0.2, 0.0, -1.0, 0.3, 0.1]]], dtype=mx.float32)
            val_m, grad_m = mx.value_and_grad(kl_fn)(student)
            mx.eval(val_m, grad_m)
            self.assertGreater(float(val_m.item()), 0.0)
            s_np = np.array(student[0, 0]) / temp
            t_np = np.array(tk_vals[0, 0]) / temp
            p_t = np.exp(s_np - s_np.max())
            p_t /= p_t.sum()
            q_t = np.exp(t_np - t_np.max())
            q_t /= q_t.sum()
            expected_grad = temp * (p_t - q_t)
            np.testing.assert_allclose(np.array(grad_m[0, 0]), expected_grad, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_topk_kl_narrow_masking_and_all_masked_zero_grad(self) -> None:
        mx.set_default_device(mx.cpu)
        # Small synthetic narrow vocab: [0..15] U [100..107] -> 24 narrow rows; [16..99] excluded.
        n_low, n_high, v_full = 16, 100, 108
        v_narrow = n_low + (v_full - n_high)
        # Verify mapping directly for low, excluded, high, and out-of-range IDs.
        mapped, valid = tdm.full_to_narrow_mx(
            mx.array([0, 15, 16, 99, 100, 107, 108, -1], dtype=mx.int32),
            narrow_low=n_low,
            narrow_high=n_high,
            vocab_size=v_full,
        )
        mx.eval(mapped, valid)
        self.assertEqual(np.array(mapped).tolist(), [0, 15, 0, 0, 16, 23, 0, 0])
        self.assertEqual(np.array(valid).tolist(), [True, True, False, False, True, True, False, False])

        # Mix low-narrow (3), excluded (50, 99), and high-narrow (101 -> narrow 17).
        student = mx.zeros((1, 2, v_narrow), dtype=mx.float32)
        tk_ids = mx.array([[[3, 50, 101, 99], [50, 60, 70, 80]]], dtype=mx.int32)
        tk_vals_a = mx.array([[[4.0, 99.0, 2.0, -50.0], [1.0, 2.0, 3.0, 4.0]]], dtype=mx.float32)
        tk_vals_b = mx.array([[[4.0, -99.0, 2.0, 50.0], [10.0, 20.0, 30.0, 40.0]]], dtype=mx.float32)
        pos_w = mx.ones((1, 2), dtype=mx.float32)

        def fn(logits, vals):
            loss, _ = tdm.compute_topk_kl_loss(
                logits, tk_ids, vals, pos_w, narrow_low=n_low, narrow_high=n_high, vocab_size=v_full
            )
            return loss

        loss_a, grad_a = mx.value_and_grad(lambda x: fn(x, tk_vals_a))(student)
        loss_b, grad_b = mx.value_and_grad(lambda x: fn(x, tk_vals_b))(student)
        mx.eval(loss_a, grad_a, loss_b, grad_b)
        # Masked out-of-narrow logits must have zero effect on loss or gradient.
        self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)
        np.testing.assert_allclose(np.array(grad_a), np.array(grad_b), atol=1e-6)
        # Position 1 had all-excluded teacher tokens -> zero gradient on position 1.
        self.assertEqual(float(mx.abs(grad_a[0, 1]).sum().item()), 0.0)
        # Position 0 renormalizes teacher mass onto narrow indices 3 and 17.
        self.assertLess(float(grad_a[0, 0, 3].item()), 0.0)
        self.assertLess(float(grad_a[0, 0, 17].item()), 0.0)

        # All-masked inputs produce exact zero loss and zero finite gradients in compute_dflash_kd_loss.
        mx.random.seed(17)
        b_sz, p_len, h_dim, sel_dim = 2, tdm.PROPOSALS, 32, 16
        normed = mx.random.normal((b_sz, p_len, h_dim))
        head = mx.random.normal((v_narrow, h_dim))
        sel_proj_w = mx.random.normal((sel_dim, h_dim))
        sel_pred = mx.random.normal((v_full, sel_dim))
        sel_succ = mx.random.normal((v_narrow, sel_dim))
        prev_ids = mx.zeros((b_sz, p_len), dtype=mx.int32)
        tgt = mx.zeros((b_sz, p_len), dtype=mx.int32)
        all_false_valid = mx.zeros((b_sz, p_len), dtype=mx.bool_)
        all_excluded_tk = mx.full((b_sz, p_len, 4), 50, dtype=mx.int32)
        tk_v = mx.ones((b_sz, p_len, 4), dtype=mx.float32)
        ones_pos = mx.ones((b_sz, p_len), dtype=mx.float32)

        def all_masked_kd(sp_w, nrm):
            tot, kl_l, ce_l, sel_l, l_s, e_s = tdm.compute_dflash_kd_loss(
                nrm,
                head,
                sp_w,
                sel_pred,
                sel_succ,
                prev_ids,
                tgt,
                all_false_valid,
                all_excluded_tk,
                tk_v,
                ones_pos,
                loss_mode="full",
                kl_weight=1.0,
                ce_weight=0.1,
                sel_weight=0.1,
                narrow_low=n_low,
                narrow_high=n_high,
                vocab_size=v_full,
            )
            return tot, (kl_l, ce_l, sel_l, l_s, e_s)

        (tot, metrics), (g_sp, g_nrm) = mx.value_and_grad(all_masked_kd, argnums=(0, 1))(sel_proj_w, normed)
        mx.eval(tot, *metrics, g_sp, g_nrm)
        self.assertEqual(float(tot.item()), 0.0)
        for m in metrics:
            self.assertEqual(float(m.item()), 0.0)
        self.assertEqual(float(mx.abs(g_sp).sum().item()), 0.0)
        self.assertEqual(float(mx.abs(g_nrm).sum().item()), 0.0)

        # When all teacher top-K are excluded but tgt_valid is True, KL falls back to CE cleanly.
        all_true_valid = mx.ones((b_sz, p_len), dtype=mx.bool_)
        tot_fb, kl_fb, ce_fb, _, _, _ = tdm.compute_dflash_kd_loss(
            normed,
            head,
            sel_proj_w,
            sel_pred,
            sel_succ,
            prev_ids,
            tgt,
            all_true_valid,
            all_excluded_tk,
            tk_v,
            ones_pos,
            kl_weight=1.0,
            ce_weight=0.0,
            sel_weight=0.0,
            narrow_low=n_low,
            narrow_high=n_high,
            vocab_size=v_full,
        )
        mx.eval(tot_fb, kl_fb, ce_fb)
        self.assertGreater(float(kl_fb.item()), 0.0)
        self.assertAlmostEqual(float(kl_fb.item()), float(ce_fb.item()), places=5)
        self.assertAlmostEqual(float(tot_fb.item()), float(ce_fb.item()), places=5)

        # In kl_mode="joint", pure soft KL (sel_weight=0) flows non-zero gradients into both normed and sel_proj_w.
        valid_tk = mx.broadcast_to(mx.array([[[0, 1, 2, 100]]], dtype=mx.int32), (b_sz, p_len, 4))

        def joint_kl_fn(sp_w, nrm):
            tot, kl_l, _, _, _, _ = tdm.compute_dflash_kd_loss(
                nrm,
                head,
                sp_w,
                sel_pred,
                sel_succ,
                prev_ids,
                tgt,
                all_true_valid,
                valid_tk,
                tk_v,
                ones_pos,
                kl_mode="joint",
                kl_weight=1.0,
                ce_weight=0.0,
                sel_weight=0.0,
                narrow_low=n_low,
                narrow_high=n_high,
                vocab_size=v_full,
            )
            return tot, kl_l

        (tot_j, kl_j), (g_sp_j, g_nrm_j) = mx.value_and_grad(joint_kl_fn, argnums=(0, 1))(sel_proj_w, normed)
        mx.eval(tot_j, kl_j, g_sp_j, g_nrm_j)
        self.assertGreater(float(kl_j.item()), 0.0)
        self.assertGreater(float(mx.abs(g_sp_j).sum().item()), 0.0)
        self.assertGreater(float(mx.abs(g_nrm_j).sum().item()), 0.0)

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_eval_kd_seqs_end_to_end_on_synthetic_q4kd(self) -> None:
        mx.set_default_device(mx.cpu)
        mx.random.seed(23)
        model = tdm.DFlash2Model()
        v_small = 32
        embed = mx.random.normal((tdm.VOCAB_SIZE, tdm.H)).astype(mx.bfloat16)
        head = mx.random.normal((v_small, tdm.H)).astype(mx.bfloat16)
        sel_pred = mx.random.normal((tdm.VOCAB_SIZE, tdm.SEL_DIM)).astype(mx.float32)
        sel_succ = mx.random.normal((v_small, tdm.SEL_DIM)).astype(mx.bfloat16)
        cos_t, sin_t = tdm.precompute_rope(64)

        docs = [
            (
                "onpolicy_harvest_prose",
                [i % v_small for i in range(20)],
                [[0x3C00] * tdm.CAPTURE_W for _ in range(20)],
                [[(i + k) % v_small for k in range(4)] for i in range(20)],
                [[3.0 - 0.5 * k for k in range(4)] for _ in range(20)],
            )
        ]
        with tempfile.TemporaryDirectory() as td:
            kd_dir = Path(td) / "kd"
            write_q4kd_v1(kd_dir, docs, top_k=4)
            with tdm.load_q4kd(kd_dir) as ds:
                ev = tdm.eval_kd_seqs(
                    model,
                    ds,
                    embed,
                    head,
                    sel_pred,
                    sel_succ,
                    cos_t,
                    sin_t,
                    anchors_per_seq=3,
                    compute_dtype=mx.bfloat16,
                )
        self.assertEqual(ev["anchors"], 3)
        self.assertGreater(float(ev["kl"]), 0.0)
        self.assertGreater(float(ev["base_ce"]), 0.0)
        self.assertGreater(float(ev["full_ce"]), 0.0)
        self.assertGreater(float(ev["sel_ce"]), 0.0)
        self.assertGreaterEqual(float(ev["l_std"]), 0.0)
        self.assertEqual(len(ev["accs"]), tdm.PROPOSALS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
