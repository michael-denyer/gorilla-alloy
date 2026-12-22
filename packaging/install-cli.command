#!/usr/bin/env bash
# Shipped in the DMG as "Install CLI.command". Installs into PREFIX (default /usr/local),
# or into ~/.local if that cannot be written.
set -euo pipefail
DMG_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_BIN="${DMG_DIR}/Gorilla Alloy.app/Contents/MacOS/gorilla-alloy"
SRC_LIB="${DMG_DIR}/Gorilla Alloy.app/Contents/Resources/gorilla-alloy.metallib"

for PREFIX in "${PREFIX:-/usr/local}" "${HOME}/.local"; do
  mkdir -p "${PREFIX}/bin" "${PREFIX}/share/gorilla-alloy" 2>/dev/null || continue
  [ -w "${PREFIX}/bin" ] && [ -w "${PREFIX}/share/gorilla-alloy" ] && break
done

# The program cannot run without the shader library, so that goes first.
install -m 644 "${SRC_LIB}" "${PREFIX}/share/gorilla-alloy/gorilla-alloy.metallib"
install -m 755 "${SRC_BIN}" "${PREFIX}/bin/gorilla-alloy"

echo "Installed gorilla-alloy to ${PREFIX}/bin/gorilla-alloy"
"${PREFIX}/bin/gorilla-alloy" --version
if [[ ":${PATH}:" != *":${PREFIX}/bin:"* ]]; then
  echo ""
  echo "Add ${PREFIX}/bin to your PATH to run gorilla-alloy from any terminal:"
  echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
fi
