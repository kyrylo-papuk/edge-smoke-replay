#!/usr/bin/env bash
# Downloads the prebuilt ONNX Runtime CPU package for Linux x64 into third_party/onnxruntime.
set -euo pipefail

VERSION="${ORT_VERSION:-1.32.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/onnxruntime"

if [ -f "$DEST/include/onnxruntime_cxx_api.h" ]; then
  echo "ONNX Runtime already present in $DEST"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
URL="https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/onnxruntime-linux-x64-${VERSION}.tgz"
echo "Downloading $URL"
curl -fsSL "$URL" -o "$TMP/ort.tgz"
tar -xzf "$TMP/ort.tgz" -C "$TMP"
mkdir -p "$ROOT/third_party"
rm -rf "$DEST"
mv "$TMP/onnxruntime-linux-x64-${VERSION}" "$DEST"
echo "ONNX Runtime ${VERSION} -> $DEST"
