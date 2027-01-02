#!/usr/bin/env python3
"""Check repository invariants that compilers and third-party linters do not enforce."""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_text(rel: str, root: pathlib.Path = ROOT) -> str:
    return (root / rel).read_text(encoding="utf-8")


def check_version_parity(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    makefile = read_text("Makefile", root)
    m = re.search(r"^VERSION\s*:=\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$", makefile, re.MULTILINE)
    if not m:
        return ["Makefile: missing `VERSION := X.Y.Z`"]
    version = m.group(1)

    formula = read_text("Formula/gorilla-alloy.rb", root)
    expected_url = (
        f'url "https://github.com/michael-denyer/gorilla-alloy/releases/download/'
        f'v{version}/gorilla-alloy-{version}-arm64-macos.tar.gz"'
    )
    if expected_url not in formula:
        errors.append(
            f"Formula/gorilla-alloy.rb: url does not match Makefile VERSION ({version}); expected `{expected_url}`"
        )

    readme = read_text("README.md", root)
    badge = f"releases/tag/v{version}"
    badge_img = f"badge/release-v{version}-"
    dmg_name = f"gorilla-alloy-{version}-arm64.dmg"
    for needle, label in (
        (badge, "release badge link"),
        (badge_img, "release badge image"),
        (dmg_name, "DMG download filename"),
    ):
        if needle not in readme:
            errors.append(f"README.md: {label} does not match Makefile VERSION ({version}); expected `{needle}`")

    # Prevent hardcoded GORILLA_ALLOY_VERSION strings from drifting outside Makefile.
    main_mm = read_text("src/main.mm", root)
    if re.search(r"#\s*define\s+GORILLA_ALLOY_VERSION\b", main_mm):
        errors.append("src/main.mm: do not hardcode GORILLA_ALLOY_VERSION; pass it from Makefile VERSION")

    for script in ("packaging/build-tarball.sh", "packaging/build-dmg.sh"):
        body = read_text(script, root)
        if re.search(r'VERSION="\$\{1:-[0-9]', body):
            errors.append(f"{script}: do not hardcode default VERSION; read it from Makefile")

    workflows_dir = root / ".github" / "workflows"
    if workflows_dir.is_dir():
        for wf in sorted(workflows_dir.glob("*.yml")):
            text = wf.read_text(encoding="utf-8")
            if re.search(r'DGORILLA_ALLOY_VERSION=[\'"\\]*[0-9]+\.[0-9]+\.[0-9]+', text):
                rel = wf.relative_to(root)
                errors.append(f"{rel}: do not hardcode GORILLA_ALLOY_VERSION; read VERSION from Makefile")

    return errors


MODEL_REQUIRED_CPP_TESTS = {
    "tools/dequant_test.cpp": "requires the 15 GB GGUF model",
    "tools/tok_test.cpp": "requires the 15 GB GGUF model",
}


def check_docs_ignore_parity(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    ci = read_text(".github/workflows/ci.yml", root)
    fuzz = read_text(".github/workflows/fuzz.yml", root)

    ci_excludes = sorted(re.findall(r":\(exclude\)([^'\"\s]+)", ci))
    m = re.search(r"paths-ignore:\s*\n((?:\s*-\s*['\"]?[^'\"\n]+['\"]?\s*\n)+)", fuzz)
    if not m:
        return [".github/workflows/fuzz.yml: could not parse pull_request paths-ignore list"]
    fuzz_raw = [
        line.split("-", 1)[1].strip().strip("'\"") for line in m.group(1).splitlines() if line.strip().startswith("-")
    ]
    # GitHub Actions uses `**.md` / `docs/**`; git pathspecs use `*.md` / `docs`.
    fuzz_norm = sorted(p.replace("/**", "").replace("**", "*") for p in fuzz_raw)
    if ci_excludes != fuzz_norm:
        errors.append(
            f"docs-only exclusion mismatch: ci.yml has {ci_excludes}, "
            f"fuzz.yml normalizes to {fuzz_norm} (keep both lists in sync)"
        )
    return errors


def check_sanitizer_test_coverage(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    ci = read_text(".github/workflows/ci.yml", root)
    job = re.search(r"^  sanitizers:\n(.*?)(?=^  \S|\Z)", ci, re.MULTILINE | re.DOTALL)
    if not job:
        return [".github/workflows/ci.yml: could not find the sanitizers job"]
    script = re.sub(r"^\s*#.*\n", "", job.group(1), flags=re.MULTILINE).replace("\\\n", " ")
    commands = [line.split() for line in script.splitlines()]
    for test_path in sorted((root / "tools").glob("*_test.cpp")):
        rel = test_path.relative_to(root).as_posix()
        if rel in MODEL_REQUIRED_CPP_TESTS:
            continue
        built = any(rel in c and "-fsanitize=address,undefined" in c for c in commands)
        if not built or [f"build/{test_path.stem}"] not in commands:
            errors.append(
                f"{rel}: pure-C++ test is not built and run in .github/workflows/ci.yml sanitizers job "
                f"(add it there, or to MODEL_REQUIRED_CPP_TESTS if it requires the GGUF model)"
            )
    return errors


def check_stop_token_single_source(root: pathlib.Path = ROOT) -> list[str]:
    errors: list[str] = []
    # Allow the canonical definition in src/kernel_args.h and synthetic JSON fixtures in parser_test.cpp.
    skip = {"src/kernel_args.h", "tools/parser_test.cpp"}
    pattern = re.compile(r"\b(kStop[AB]|248044|248046)\b")
    for folder in ("src", "tools", "kernels", "fuzz"):
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.iterdir()):
            if path.suffix not in {".h", ".hpp", ".cpp", ".mm", ".metal"}:
                continue
            rel = path.relative_to(root).as_posix()
            if rel in skip:
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    errors.append(
                        f"{rel}:{lineno}: use isStopToken / kStopTokenEndOfText / kStopTokenImEnd "
                        f"from src/kernel_args.h instead of duplicating stop-token literals"
                    )
    return errors


def main(root: pathlib.Path = ROOT) -> int:
    errors = [
        *check_version_parity(root),
        *check_docs_ignore_parity(root),
        *check_sanitizer_test_coverage(root),
        *check_stop_token_single_source(root),
    ]
    if errors:
        for err in errors:
            print(f"check_repo_invariants: {err}", file=sys.stderr)
        return 1
    print("check_repo_invariants: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
