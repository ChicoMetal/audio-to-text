#!/usr/bin/env bash
# Rebuild the web UI stylesheet (src/audio_to_text/web/static/app.css) with Tailwind CSS.
# Only needed after changing classes in web/static/index.html or app.js — the built CSS is committed,
# so *using* the app needs no Node and no build step.
#
# Uses the official standalone Tailwind CLI (no npm install), downloaded once into .tools/ and
# verified against the SHA-256 that GitHub publishes for the release asset.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="4.3.5"
SHA256="f3f4f5d1727e2b693b8f1c9a1492b5dd87008c86ea286bee1589cb458e6235fc"   # tailwindcss-macos-arm64
BIN=".tools/tailwindcss"

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "This script pins the Apple Silicon binary. On another platform use: npx @tailwindcss/cli@${VERSION} ..." >&2
  exit 1
fi

verify() { echo "${SHA256}  ${BIN}" | shasum -a 256 -c - >/dev/null 2>&1; }

if [[ ! -x "$BIN" ]] || ! verify; then
  mkdir -p .tools
  curl -fsSL -o "$BIN" "https://github.com/tailwindlabs/tailwindcss/releases/download/v${VERSION}/tailwindcss-macos-arm64"
  verify || { echo "Checksum mismatch for the downloaded Tailwind binary; refusing to run it." >&2; rm -f "$BIN"; exit 1; }
  chmod +x "$BIN"
fi

"$BIN" -i src/audio_to_text/web/css/input.css -o src/audio_to_text/web/static/app.css --minify "$@"
