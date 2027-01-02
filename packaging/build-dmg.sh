#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-$(awk -F':= *' '/^VERSION := / {print $2; exit}' "${ROOT}/Makefile")}"
: "${VERSION:?could not read VERSION from Makefile}"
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
TMP_CMD="$(mktemp -d -t gorilla-alloy)/gorilla-alloy.command"
cat > "${TMP_CMD}" <<INNER
#!/usr/bin/env bash
export PATH="${APP_BIN}:\${PATH}"
echo "=== gorilla-alloy ==="
gorilla-alloy --version
echo ""
echo "Quickstart:"
echo "  gorilla-alloy greedy \"Explain why the sky is blue.\" 128"
echo "  gorilla-alloy spec \"Write a C++20 LRU cache.\" 256"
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

# One-click CLI installer
install -m 755 "${ROOT}/packaging/install-cli.command" "${STAGE}/Install CLI.command"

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

Note: This download is not notarized, so macOS blocks it the first time you open it.
Open System Settings, Privacy & Security, scroll down and click Open Anyway
(or run: xattr -dr com.apple.quarantine "/Applications/Gorilla Alloy.app").

More docs & benchmarks:
  https://github.com/michael-denyer/gorilla-alloy
EOF

install -m 644 "${ROOT}/LICENSE" "${ROOT}/THIRD_PARTY_NOTICES" "${STAGE}/"

rm -f "${OUT}"
diskutil image create from --volumeName "Gorilla Alloy" --format UDZO "${STAGE}" "${OUT}"

echo "Built ${OUT}"
shasum -a 256 "${OUT}"
