#!/usr/bin/env python3
"""Runs smoke_replay on every clip of a manifest and writes one JSONL log per clip.

Standard library only, so it runs on a bare Linux box next to the C++ binary.
The alarm settings in the logs are only the live defaults: every detection with score >= 0.05 is
logged, so eval/evaluate.py recomputes thresholds and K-of-N offline from the same logs.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--clips-root", required=True, help="folder that local_path in the manifest is relative to")
    p.add_argument("--model", required=True)
    p.add_argument("--kind", default="yolox", choices=["yolox", "yolo"])
    p.add_argument("--out", required=True, help="folder for <clip_id>.jsonl logs")
    p.add_argument("--bin", default="build/smoke_replay")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--fps", type=float, default=2.0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    failures = 0
    start = time.monotonic()
    for r in rows:
        video = Path(args.clips_root) / r["local_path"]
        log = out / f"{r['clip_id']}.jsonl"
        cmd = [args.bin, "--model", args.model, "--kind", args.kind, "--video", str(video),
               "--out", str(log), "--threads", str(args.threads), "--fps", str(args.fps)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        status = "ok" if res.returncode == 0 else f"FAILED ({res.returncode})"
        print(f"{r['clip_id']:<34} {r['label']:<9} {r['type']:<22} {status}", flush=True)
        if res.returncode != 0:
            failures += 1
            print(res.stderr.strip()[:500], file=sys.stderr)
    print(f"{len(rows) - failures}/{len(rows)} clips replayed in {time.monotonic() - start:.0f} s -> {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
