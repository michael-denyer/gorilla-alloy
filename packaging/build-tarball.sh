#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-$(awk -F':= *' '/^VERSION := / {print $2; exit}' "${ROOT}/Makefile")}"
: "${VERSION:?could not read VERSION from Makefile}"
NAME="gorilla-alloy-${VERSION}-arm64-macos"
DIST="${ROOT}/dist"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

mkdir -p "${DIST}" "${STAGE}/${NAME}/bin" "${STAGE}/${NAME}/share/gorilla-alloy"

install -m 755 "${ROOT}/build/gorilla-alloy" "${STAGE}/${NAME}/bin/gorilla-alloy"
install -m 644 "${ROOT}/build/gorilla-alloy.metallib" "${STAGE}/${NAME}/share/gorilla-alloy/gorilla-alloy.metallib"
install -m 644 "${ROOT}/LICENSE" "${ROOT}/THIRD_PARTY_NOTICES" "${ROOT}/README.md" "${STAGE}/${NAME}/"

OUT="${DIST}/${NAME}.tar.gz"
rm -f "${OUT}"
COPYFILE_DISABLE=1 tar -C "${STAGE}" -czf "${OUT}" "${NAME}"

echo "Built ${OUT}"
shasum -a 256 "${OUT}"
