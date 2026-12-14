#!/usr/bin/env bash
# End-to-end check: synthetic video -> smoke_replay -> structurally valid JSONL log.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p out

ffmpeg -loglevel error -y -f lavfi -i testsrc=duration=3:size=640x360:rate=10 -pix_fmt yuv420p out/ci.mp4
./build/smoke_replay --model models/survany_yolox_tiny_416.onnx --kind yolox \
  --video out/ci.mp4 --out out/ci.jsonl --warmup 2

python3 - <<'EOF'
import json
rows = [json.loads(line) for line in open("out/ci.jsonl", encoding="utf-8")]
kinds = [r["type"] for r in rows]
assert kinds[0] == "meta" and kinds[-1] == "summary", kinds
frames = [r for r in rows if r["type"] == "frame"]
assert len(frames) == 6, f"3 s at 2 fps should give 6 sampled frames, got {len(frames)}"
assert all(0.0 <= f["max_score"] <= 1.0 for f in frames)
summary = rows[-1]
assert summary["frames_processed"] == 6 and summary["latency_ms"]["infer_p50"] > 0
print("e2e ok:", summary)
EOF
