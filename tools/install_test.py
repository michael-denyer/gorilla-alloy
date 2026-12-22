#!/usr/bin/env python3
"""Runs the DMG's CLI installer against stand-ins for the DMG, /usr/local and the home folder."""

import subprocess
import sys
import tempfile
from pathlib import Path

INSTALLER = Path(__file__).resolve().parent.parent / "packaging/install-cli.command"

# name, folders that exist under the prefix, folders that cannot be written, where it must install
CASES = [
    ("bin and share exist", ["bin", "share"], [], "local"),
    ("the prefix is empty", [], [], "local"),
    ("the prefix cannot be written", [], ["."], "home/.local"),
    ("bin cannot be written", ["bin", "share"], ["bin"], "home/.local"),
    ("the library's folder cannot be written", ["bin", "share/gorilla-alloy"], ["share/gorilla-alloy"], "home/.local"),
]


def run_case(root: Path, folders: list[str], read_only: list[str]) -> tuple[subprocess.CompletedProcess, set[str]]:
    prefix, home, dmg = root / "local", root / "home", root / "dmg"
    app = dmg / "Gorilla Alloy.app/Contents"
    for folder in (prefix, home, app / "MacOS", app / "Resources", *(prefix / f for f in folders)):
        folder.mkdir(parents=True, exist_ok=True)
    (app / "MacOS/gorilla-alloy").write_text("#!/bin/sh\necho gorilla-alloy test\n")
    (app / "Resources/gorilla-alloy.metallib").write_text("library")
    installer = dmg / "Install CLI.command"
    installer.write_bytes(INSTALLER.read_bytes())
    for folder in read_only:
        (prefix / folder).chmod(0o555)
    env = {"HOME": str(home), "PREFIX": str(prefix), "PATH": "/usr/bin:/bin"}
    result = subprocess.run(["bash", str(installer)], env=env, capture_output=True, text=True, check=False)
    for folder in read_only:
        (prefix / folder).chmod(0o755)
    installed = {str(f.relative_to(root)) for top in (prefix, home) for f in top.rglob("*") if f.is_file()}
    return result, installed


def main() -> int:
    failed = 0
    for name, folders, read_only, where in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            result, installed = run_case(Path(tmp), folders, read_only)
        expected = {f"{where}/bin/gorilla-alloy", f"{where}/share/gorilla-alloy/gorilla-alloy.metallib"}
        ok = result.returncode == 0 and installed == expected
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}")
        if not ok:
            print(f"  exit {result.returncode}, installed {sorted(installed)}\n  {result.stderr.strip()}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
