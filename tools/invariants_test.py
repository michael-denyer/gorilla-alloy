#!/usr/bin/env python3
"""Put past mistakes back into a copy of the tree and check that check_repo_invariants.py reports them."""

from __future__ import annotations

import pathlib
import shutil
import tempfile
import unittest

import check_repo_invariants as inv

COPIED = ("src", "tools", "kernels", "fuzz", ".github")
RUN_LOOKUP = "          build/lookup_test\n"
BUILD_LOOKUP = "            -o build/lookup_test tools/lookup_test.cpp src/lookup.cpp\n"


class InvariantsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        for name in COPIED:
            shutil.copytree(inv.ROOT / name, self.root / name)

    def edit(self, rel: str, old: str, new: str) -> None:
        text = inv.read_text(rel, self.root)
        self.assertIn(old, text)
        (self.root / rel).write_text(text.replace(old, new, 1), encoding="utf-8")

    def append(self, rel: str, line: str) -> None:
        with (self.root / rel).open("a", encoding="utf-8") as f:
            f.write(line)

    def test_unchanged_tree_passes(self) -> None:
        self.assertEqual(inv.check_sanitizer_test_coverage(self.root), [])
        self.assertEqual(inv.check_stop_token_single_source(self.root), [])

    def test_sanitizer_test_built_but_not_run(self) -> None:
        self.edit(".github/workflows/ci.yml", RUN_LOOKUP, "")
        self.assertRegex("\n".join(inv.check_sanitizer_test_coverage(self.root)), "tools/lookup_test.cpp")

    def test_sanitizer_test_only_named_in_a_comment(self) -> None:
        self.edit(".github/workflows/ci.yml", BUILD_LOOKUP, "            # tools/lookup_test.cpp src/lookup.cpp\n")
        self.assertRegex("\n".join(inv.check_sanitizer_test_coverage(self.root)), "tools/lookup_test.cpp")

    def test_stop_ids_outside_the_host_sources(self) -> None:
        for rel in ("kernels/sampling.metal", "kernels/common.h", "fuzz/fuzz_chat.cpp"):
            with self.subTest(rel):
                self.append(rel, "constant uint kEnd = 248046;\n")
                self.assertRegex("\n".join(inv.check_stop_token_single_source(self.root)), rel)

    def test_stop_id_as_metadata_fallback(self) -> None:
        self.append("src/engine.mm", '// hasMeta("qwen4exp.ple.eos_token_id") ? x : 248046\n')
        self.assertRegex("\n".join(inv.check_stop_token_single_source(self.root)), "src/engine.mm")


if __name__ == "__main__":
    unittest.main()
