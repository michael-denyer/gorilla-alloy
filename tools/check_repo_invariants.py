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
    m = re.search(r"^VERSION\s*:=\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$", makefile, re.M)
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
            f"Formula/gorilla-alloy.rb: url does not match Makefile VERSION ({version}); "
            f"expected `{expected_url}`"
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
    if re.search(r'#\s*define\s+GORILLA_ALLOY_VERSION\b', main_mm):
        errors.append(
            "src/main.mm: do not hardcode GORILLA_ALLOY_VERSION; pass it from Makefile VERSION"
        )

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
                errors.append(
                    f"{rel}: do not hardcode GORILLA_ALLOY_VERSION; read VERSION from Makefile"
                )

    return errors


def main(root: pathlib.Path = ROOT) -> int:
    errors = check_version_parity(root)
    if errors:
        for err in errors:
            print(f"check_repo_invariants: {err}", file=sys.stderr)
        return 1
    print("check_repo_invariants: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
