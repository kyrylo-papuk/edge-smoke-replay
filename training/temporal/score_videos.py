#!/usr/bin/env python3
"""Scores whole videos from other places with the clip networks trained by train_temporal.py.

  score_videos.py prepare MANIFEST CLIPS_ROOT CACHE [--ffmpeg ffmpeg]
      every video -> CACHE/<clip_id>.mp4: whole frame resized to 180x180, 5 frames per second
      (the same filter and codec settings as the training clips, without the crop)
  score_videos.py score MANIFEST CACHE RUN_DIR OUT_DIR
      every trained model (RUN_DIR/split*_r*/<arm>/best.pt) on every prepared video

Rules, fixed in data/test2/PROTOCOL.md before the first run: windows of 36 frames, a new window
every 18 frames, the recurrent state starts fresh in every window, window score = mean of the
per-frame outputs, a video raises an alarm when one window reaches the threshold the model fixed on
its own validation part. A video with fewer than 36 prepared frames is not scored.
Counts only; nothing here is tuned on these videos."""
import argparse, csv, json, statistics, subprocess, sys
from pathlib import Path

FRAMES, STRIDE, RATE, SIZE = 36, 18, 5, 180
TRUTHS = ("event", "no_event", "unclear")


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    failed = 0
    for row in read_manifest(args.manifest):
        target = args.cache / f"{row['clip_id']}.mp4"
        done = subprocess.run([args.ffmpeg, "-v", "error", "-y", "-i", str(args.clips_root / row["local_path"]),
                               "-vf", f"fps={RATE},scale={SIZE}:{SIZE}:flags=area", "-an", "-c:v", "libx264",
                               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(target)],
                              capture_output=True, text=True)
        if done.returncode:
            failed += 1
            print(f"{row['clip_id']}: ffmpeg failed: {done.stderr.strip()[:300]}", file=sys.stderr)
    print(f"prepared {len(read_manifest(args.manifest)) - failed} videos, failed {failed}")
    return 1 if failed else 0


def load_frames(path):
    import cv2
    import numpy as np
    capture, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if frames and frames[0].shape[:2] != (SIZE, SIZE):
        raise RuntimeError(f"{path}: prepared video is not {SIZE}x{SIZE}")
    return np.stack(frames) if frames else np.zeros((0, SIZE, SIZE, 3), np.uint8)


def score(args):
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_temporal import build_model

    rows = read_manifest(args.manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    videos, too_short = {}, []
    for row in rows:
        frames = load_frames(args.cache / f"{row['clip_id']}.mp4")
        if len(frames) < FRAMES:
            too_short.append(row["clip_id"])
            continue
        starts = list(range(0, len(frames) - FRAMES + 1, STRIDE))
        videos[row["clip_id"]] = (frames, starts)
    truth = {r["clip_id"]: r["truth"] for r in rows}
    args.out.mkdir(parents=True, exist_ok=True)
    per_video, per_model = [], []
    for result_path in sorted(args.run_dir.glob("split*_r*/*/result.json")):
        result = json.loads(result_path.read_text())
        cfg = json.loads((result_path.parent / "config.json").read_text())
        threshold, carry = result["threshold_from_validation"], result["arm"] == "gru"
        model = build_model(cfg["backbone"], cfg["hidden"]).to(device)
        model.load_state_dict(torch.load(result_path.parent / "best.pt", map_location=device))
        model.eval()
        alarms = {t: [0, 0] for t in TRUTHS}
        for clip_id, (frames, starts) in videos.items():
            scores = []
            with torch.no_grad():
                for i in range(0, len(starts), 16):
                    batch = torch.from_numpy(np.stack([frames[s:s + FRAMES] for s in starts[i:i + 16]])).to(device)
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        logits = model(batch, carry)
                    scores.extend(logits.float().mean(1).cpu().tolist())
            hit = [i for i, s in enumerate(scores) if s >= threshold]
            alarms[truth[clip_id]][0] += bool(hit)
            alarms[truth[clip_id]][1] += 1
            per_video.append(dict(split=result["split"], repeat=cfg["repeat"], arm=result["arm"], clip_id=clip_id,
                                  truth=truth[clip_id], windows=len(starts), max_score=round(max(scores), 4),
                                  threshold=round(threshold, 4), alarm=int(bool(hit)), alarm_windows=len(hit),
                                  first_alarm_second=starts[hit[0]] / RATE if hit else ""))
        per_model.append(dict(split=result["split"], repeat=cfg["repeat"], arm=result["arm"], threshold=threshold,
                              **{t: f"{a}/{n}" for t, (a, n) in alarms.items()}, _counts={t: a for t, (a, n) in alarms.items()}))
        print(f"split {result['split']} repeat {cfg['repeat']} {result['arm']:5s}: "
              + "  ".join(f"{t} {a}/{n}" for t, (a, n) in alarms.items()), flush=True)
    with (args.out / "per_video.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_video[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_video)
    summary = dict(videos_scored=len(videos), too_short=too_short, frames_per_window=FRAMES, stride=STRIDE, rate=RATE,
                   scored_by_truth={t: sum(truth[c] == t for c in videos) for t in TRUTHS}, arms={}, models=[])
    for arm in sorted({m["arm"] for m in per_model}):
        of_arm = [m["_counts"] for m in per_model if m["arm"] == arm]
        summary["arms"][arm] = dict(models=len(of_arm), **{
            t: dict(median=statistics.median(c[t] for c in of_arm), min=min(c[t] for c in of_arm),
                    max=max(c[t] for c in of_arm)) for t in TRUTHS})
    summary["models"] = [{k: v for k, v in m.items() if k != "_counts"} for m in per_model]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(dict(scored=summary["videos_scored"], too_short=too_short, arms=summary["arms"])))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("manifest", type=Path)
    a.add_argument("clips_root", type=Path)
    a.add_argument("cache", type=Path)
    a.add_argument("--ffmpeg", default="ffmpeg")
    b = sub.add_parser("score")
    b.add_argument("manifest", type=Path)
    b.add_argument("cache", type=Path)
    b.add_argument("run_dir", type=Path)
    b.add_argument("out", type=Path)
    args = p.parse_args()
    return prepare(args) if args.command == "prepare" else score(args)


if __name__ == "__main__":
    sys.exit(main())
