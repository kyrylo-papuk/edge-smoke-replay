#!/usr/bin/env bash
# Downloads the baseline detector and refuses it unless the SHA-256 matches the pinned value.
# Survany fire/smoke YOLOX-tiny: weights Apache-2.0, trained on the CC0 part of D-Fire.
# Model card: https://github.com/PacifAIst/survany/blob/main/models/fire-smoke/MODEL_CARD.md
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/models"

fetch() {
  local name="$1" url="$2" sha="$3" dest="$ROOT/models/$1"
  if [ ! -f "$dest" ]; then
    echo "Downloading $name"
    curl -fsSL "$url" -o "$dest.part"
    mv "$dest.part" "$dest"
  fi
  echo "$sha  $dest" | sha256sum -c - || { echo "checksum mismatch for $name" >&2; rm -f "$dest"; exit 1; }
}

fetch survany_yolox_tiny_416.onnx \
  "https://github.com/PacifAIst/survany/releases/download/fire-smoke-yolox-tiny-v1/fire_smoke_yolox_tiny.onnx" \
  808ce9b61dcc389758893cefd178d12ca60c9dfc0367695a0e1781c260757912
