#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-0.1.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST="${ROOT}/dist"
APP_NAME="Gorilla Alloy.app"
OUT="${DIST}/gorilla-alloy-${VERSION}-arm64.dmg"

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

STAGE="${WORK}/dmg"
APP="${STAGE}/${APP_NAME}"
ICONSET="${WORK}/AppIcon.iconset"

mkdir -p "${DIST}" "${APP}/Contents/MacOS" "${APP}/Contents/Resources" "${ICONSET}"

# Build AppIcon.icns from assets/github-icon.png
SRC_ICON="${ROOT}/assets/github-icon.png"
for s in 16 32 128 256 512; do
  sips -z "${s}" "${s}" "${SRC_ICON}" --out "${ICONSET}/icon_${s}x${s}.png" >/dev/null
  s2=$((s * 2))
  sips -z "${s2}" "${s2}" "${SRC_ICON}" --out "${ICONSET}/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "${ICONSET}" -o "${APP}/Contents/Resources/AppIcon.icns"

# Bundle binary and Metal 4 shader library
install -m 755 "${ROOT}/build/gorilla-alloy" "${APP}/Contents/MacOS/gorilla-alloy"
install -m 644 "${ROOT}/build/gorilla-alloy.metallib" "${APP}/Contents/Resources/gorilla-alloy.metallib"

# Info.plist, with the minimum macOS that the binary was built for
MIN_MACOS="$(vtool -show-build "${APP}/Contents/MacOS/gorilla-alloy" | awk '$1 == "minos" {print $2}')"
cat > "${APP}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Gorilla Alloy</string>
  <key>CFBundleDisplayName</key>
  <string>Gorilla Alloy</string>
  <key>CFBundleIdentifier</key>
  <string>io.github.michael-denyer.gorilla-alloy</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>gorilla-alloy-launcher</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>LSMinimumSystemVersion</key>
  <string>${MIN_MACOS:?vtool printed no minos line}</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

# App launcher: opens Terminal with gorilla-alloy on PATH and prints quickstart usage
cat > "${APP}/Contents/MacOS/gorilla-alloy-launcher" <<'EOF'
#!/usr/bin/env bash
APP_BIN="$(cd "$(dirname "$0")" && pwd)"
TMP_CMD="$(mktemp -t gorilla-alloy.XXXXXX.command)"
cat > "${TMP_CMD}" <<INNER
#!/usr/bin/env bash
export PATH="${APP_BIN}:\${PATH}"
echo "=== gorilla-alloy ==="
gorilla-alloy --version
echo ""
echo "Quickstart:"
echo "  gorilla-alloy greedy \"Explain why the sky is blue.\" 128"
echo "  gorilla-alloy spec \"Write a C++20 LRU cache.\" 256 7 15 1"
echo "  gorilla-alloy serve --host 127.0.0.1 --port 8123"
echo ""
echo "Tip: Run 'Install CLI.command' from the DMG (or brew install michael-denyer/tap/gorilla-alloy)"
echo "     to put gorilla-alloy on your default PATH."
echo ""
exec "\${SHELL:-/bin/zsh}" -l
INNER
chmod +x "${TMP_CMD}"
open -a Terminal "${TMP_CMD}"
EOF
chmod +x "${APP}/Contents/MacOS/gorilla-alloy-launcher"

# Ad-hoc sign the app bundle for Apple Silicon
codesign --force --deep --sign - "${APP}"

# Applications drag-and-drop link
ln -s /Applications "${STAGE}/Applications"

# One-click CLI installer script
cat > "${STAGE}/Install CLI.command" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DMG_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_BIN="${DMG_DIR}/Gorilla Alloy.app/Contents/MacOS/gorilla-alloy"
SRC_LIB="${DMG_DIR}/Gorilla Alloy.app/Contents/Resources/gorilla-alloy.metallib"

if [ -w /usr/local/bin ] && [ -w /usr/local/share ]; then
  PREFIX="/usr/local"
elif mkdir -p /usr/local/bin /usr/local/share/gorilla-alloy 2>/dev/null; then
  PREFIX="/usr/local"
else
  PREFIX="${HOME}/.local"
  mkdir -p "${PREFIX}/bin" "${PREFIX}/share/gorilla-alloy"
fi

install -m 755 "${SRC_BIN}" "${PREFIX}/bin/gorilla-alloy"
install -m 644 "${SRC_LIB}" "${PREFIX}/share/gorilla-alloy/gorilla-alloy.metallib"

echo "Installed gorilla-alloy to ${PREFIX}/bin/gorilla-alloy"
"${PREFIX}/bin/gorilla-alloy" --version
if [[ ":${PATH}:" != *":${PREFIX}/bin:"* ]]; then
  echo ""
  echo "Add ${PREFIX}/bin to your PATH to run gorilla-alloy from any terminal:"
  echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
fi
EOF
chmod +x "${STAGE}/Install CLI.command"

# Plain-English install notes
cat > "${STAGE}/README.txt" <<EOF
gorilla-alloy ${VERSION} (Apple Silicon, Metal 4)
=================================================

Install options:
1. Drag "Gorilla Alloy.app" to Applications.
   Double-clicking it opens Terminal with gorilla-alloy on PATH.
2. Double-click "Install CLI.command" to install the CLI + Metal 4 library into
   /usr/local (or ~/.local if /usr/local is not writable).
3. Or install via Homebrew:
   brew install michael-denyer/tap/gorilla-alloy

Note: If macOS Gatekeeper warns about an ad-hoc signed download, right-click
and choose Open (or run: xattr -dr com.apple.quarantine "/Applications/Gorilla Alloy.app").

More docs & benchmarks:
  https://github.com/michael-denyer/gorilla-alloy
EOF

install -m 644 "${ROOT}/LICENSE" "${ROOT}/THIRD_PARTY_NOTICES" "${STAGE}/"

rm -f "${OUT}"
hdiutil create -volname "Gorilla Alloy" -srcfolder "${STAGE}" -ov -format UDZO "${OUT}" >/dev/null

echo "Built ${OUT}"
shasum -a 256 "${OUT}"
