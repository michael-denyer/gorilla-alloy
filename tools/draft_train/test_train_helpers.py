#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx>=0.22", "numpy>=1.26"]
# ///
"""Model-free automated tests for DFlash2 training helpers (no GPU required)."""

from __future__ import annotations

import difflib
import json
import mmap
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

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

    @unittest.skipUnless(mx is not None and np is not None, "mlx/numpy not installed; run with `uv run`")
    def test_af4g32_quantize_dequant_matches_reference_formula(self) -> None:
        mx.set_default_device(mx.cpu)
        rng = np.random.default_rng(7)
        w_np = rng.normal(0.0, 0.25, size=(12, 64)).astype(np.float32)
        q_mx = tdm.quantize_af4g32_dequant(mx.array(w_np), chunk_rows=5)
        mx.eval(q_mx)
        q_np = np.array(q_mx)
        self.assertEqual(q_np.shape, w_np.shape)
        # Verify exact match against per-32-group FP16 (min, step) reference.
        for r in range(w_np.shape[0]):
            for g in range(2):
                sl = w_np[r, g * 32 : (g + 1) * 32]
                mn = float(sl.min())
                step = max((float(sl.max()) - mn) / 15.0, 1e-7)
                code = np.clip(np.round((sl - mn) / step), 0.0, 15.0)
                ref = code * float(np.float16(step)) + float(np.float16(mn))
                np.testing.assert_allclose(q_np[r, g * 32 : (g + 1) * 32], ref, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(mx is not None, "mlx not installed; run with `uv run`")
    def test_warmup_cosine_lr_schedule(self) -> None:
        mx.set_default_device(mx.cpu)
        sched = tdm.make_lr_schedule(1e-4, total_steps=100, warmup_frac=0.1)
        lr0 = float(sched(0).item())
        lr5 = float(sched(5).item())
        lr10 = float(sched(10).item())
        lr55 = float(sched(55).item())
        lr99 = float(sched(99).item())
        self.assertAlmostEqual(lr0, 0.0, places=7)
        self.assertAlmostEqual(lr5, 5e-5, places=6)
        self.assertAlmostEqual(lr10, 1e-4, places=6)
        self.assertGreater(lr55, lr99)
        self.assertLess(lr55, lr10)
        self.assertLess(lr99, 1e-5)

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
        # Set sel_proj to 2.0 (BF16 = 0x4000) and verify export writes it while leaving frozen codebook intact.
        model.sel_proj.weight = mx.full((tdm.SEL_DIM, tdm.H), 2.0, dtype=mx.float32)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            src_dir = Path(td) / "src"
            src_dir.mkdir()
            tdm.export_model(model, raw_orig, out_dir, src_dir)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
