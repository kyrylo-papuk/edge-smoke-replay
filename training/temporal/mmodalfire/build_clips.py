#!/usr/bin/env python3
"""Turn the raw MmodalFire recordings into labelled 36-frame clips and by-day splits.

Inputs (CSV files next to this script; none of them contains video):
  recordings.csv   on-screen clock range of each of the 28 raw recordings (read from the first and last frame)
  experiments.csv  the 38 experiments from the authors' settings sheet, mapped to recordings by clock time
  sources.csv      a 540x540 px box around the source for each experiment
  events.csv       per experiment: last frame that is still clean, first frame with visible flame/smoke/haze,
                   first and last frame with flame, last frame with anything visible. Frame k of 32 is at
                   -45 s + k * (window + 90 s) / 31 from the listed start. Proposed by a vision model from
                   contact sheets, so each boundary is only as fine as that step (18 s to 94 s).

  exclusions.csv   parts of experiments that are left out, each with its reason (view change, nothing visible)

Clip: 36 frames at 5 frames/s (7.2 s) of the source box, scaled to 180x180.
Labels (the model has two classes, alarm = 1 and no alarm = 0):
  fire experiment, clip inside [first visible, last visible]      -> 1   (group fire)
  fire experiment, clip inside [first saved frame, last clean]    -> 0   (group before_fire)
  fire experiment, between last clean and first visible           -> not used
  dry ice / mist experiment, clip inside the visible-vapour span  -> 0   (group dry_ice / mist)
  dry ice / mist experiment, vapour not visible                   -> not used (an empty scene, not a look-alike)
  blank experiment, whole listed window                           -> 0   (group blank)
  camera-occlusion experiments                                    -> not used
Results are reported in three groups (column report_group): fire, vapour (dry ice and mist together) and
no_event (before_fire and blank). There are too few vapour experiments to report the two kinds apart.

Balance: there are about twice as many fire clips as other clips, and the alarm threshold is chosen by F1 on
validation, which under that ratio favours extra alarms. So the train and validation parts keep every second
fire clip of each experiment (in time order); the test part keeps all clips.

Splits: the camera was re-aimed between days and the background repeats within a day, so the test part is
one whole recording day. Validation is one held-out experiment of each kind from the other days.

  build_clips.py plan  OUT                 write clips.csv and the split files, cut nothing
  build_clips.py cut   OUT --videos DIR    also cut the clips with ffmpeg into OUT/videos
"""
import argparse, csv, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMES, RATE, LENGTH, SAVED, MARGIN = 36, 5, 7.2, 32, 45
DAYS = ["0802", "0803", "0804", "0808", "0810"]
REPORT_GROUP = {"fire": "fire", "dry_ice": "vapour", "mist": "vapour", "before_fire": "no_event", "blank": "no_event"}
VALIDATION = {"mm_04", "mm_09", "mm_13", "mm_17", "mm_22", "mm_26", "mm_30", "mm_34", "mm_36"}


def table(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def frame_seconds(k, window):
    return -MARGIN + k * (window + 2 * MARGIN) / (SAVED - 1)


def starts(first, last, stride):
    """Clip start times so that every clip lies inside [first, last]."""
    out, t = [], first
    while t + LENGTH <= last + 1e-6:
        out.append(round(t, 1))
        t += stride
    return out


def plan():
    recordings = [dict(r, t0=datetime.fromisoformat(f"{r['date']} {r['start']}"), t1=datetime.fromisoformat(f"{r['date']} {r['end']}"))
                  for r in table("recordings.csv")]
    sources = {r["id"]: r for r in table("sources.csv")}
    events = {r["id"]: r for r in table("events.csv")}
    excluded = {}
    for r in table("exclusions.csv"):
        excluded.setdefault(r["id"], []).append((int(r["first_frame"]), int(r["last_frame"])))
    clips, skipped, dropped = [], [], 0
    for e in table("experiments.csv"):
        if e["kind"] == "occlusion":
            continue
        window, start, ev, src = int(e["seconds"]), datetime.fromisoformat(e["start"]), events[e["id"]], sources[e["id"]]
        sec = lambda field: None if ev[field] in ("-", "") else frame_seconds(int(ev[field]), window)
        wanted = []  # (group, label, phase, start second)
        if e["kind"] == "fire":
            first, last, flame0, flame1, clean = sec("first_visible"), sec("last_visible"), sec("first_flame"), sec("last_flame"), sec("last_clean")
            for t in starts(first, last, max(8.0, (last - first) / 60)):
                phase = "smoke_only" if flame0 is None or t + LENGTH <= flame0 else "after_flame" if t >= flame1 else "flame"
                wanted.append(("fire", 1, phase, t))
            if clean is not None:
                begin = frame_seconds(int(ev["first_frame"] or 0), window)
                for t in starts(begin, clean, max(4.0, (clean - begin) / 30)):
                    wanted.append(("before_fire", 0, "", t))
        else:
            seen0, seen1 = sec("first_visible"), sec("last_visible")
            for t in starts(0.0, float(window), max(8.0, window / 60)):
                visible = seen0 is not None and seen0 <= t and t + LENGTH <= seen1
                wanted.append((e["kind"], 0, "vapour_visible" if visible else "", t))
        for group, label, phase, t in wanted:
            in_excluded_span = any(frame_seconds(a, window) <= t < frame_seconds(b + 1, window) or (a == 0 and t < frame_seconds(b + 1, window))
                                   for a, b in excluded.get(e["id"], []))
            if in_excluded_span or (group in ("dry_ice", "mist") and phase != "vapour_visible"):
                dropped += 1
                continue
            at = start + timedelta(seconds=t)
            rec = next((r for r in recordings if r["t0"] <= at and at + timedelta(seconds=LENGTH + 1.5) <= r["t1"]), None)
            name = f"{e['id']}_{group}_{int(round(t * 10)):+06d}"
            if rec is None:
                skipped.append(name)
                continue
            clips.append(dict(id=len(clips), file_name=name, label=label, camera_id=e["start"][5:7] + e["start"][8:10], view_id=e["id"],
                              group=group, report_group=REPORT_GROUP[group], phase=phase, material=e["name"].rstrip("0123456789 "), seconds_from_listed_start=t,
                              recording=rec["file_tail"], offset=round((at - rec["t0"]).total_seconds(), 2),
                              crop_x0=int(src["crop_x0"]), crop_y0=int(src["crop_y0"]), crop_size=int(src["crop_size"])))
    return clips, skipped, dropped


def write_splits(clips, out):
    summary, rank, seen = [], {}, {}
    for c in clips:  # position of each fire clip within its experiment, in time order
        if c["group"] == "fire":
            rank[c["id"]] = seen[c["view_id"]] = seen.get(c["view_id"], -1) + 1
    for index, test_day in enumerate(DAYS):
        parts = {"train": [], "validation": [], "test": []}
        for c in clips:
            part = "test" if c["camera_id"] == test_day else "validation" if c["view_id"] in VALIDATION else "train"
            if part != "test" and rank.get(c["id"], 0) % 2:
                continue
            parts[part].append(c)
        for part, rows in parts.items():
            (out / "split").mkdir(parents=True, exist_ok=True)
            (out / "split" / f"metadata_{part}_split_{index}_by_camera.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
            groups = {}
            for c in rows:
                groups[c["group"]] = groups.get(c["group"], 0) + 1
            summary.append(dict(split=index, test_day=test_day, part=part, experiments=len({c["view_id"] for c in rows}),
                                clips=len(rows), positives=sum(c["label"] for c in rows), **groups))
    return summary


def cut(clip, videos, out, ffmpeg):
    target = out / "videos" / (clip["file_name"] + ".mp4")
    if target.exists() and target.stat().st_size > 0:
        return ""
    source = next(Path(videos).glob(f"*{clip['recording']}.mp4"))
    size, x, y = clip["crop_size"], clip["crop_x0"], clip["crop_y0"]
    done = subprocess.run([ffmpeg, "-v", "error", "-y", "-hwaccel", "d3d11va", "-ss", str(clip["offset"]), "-i", str(source), "-t", str(LENGTH + 0.4),
                           "-vf", f"crop={size}:{size}:{x}:{y},fps={RATE},scale=180:180:flags=area", "-frames:v", str(FRAMES), "-an",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(target)],
                          capture_output=True, text=True)
    return "" if done.returncode == 0 else f"{clip['file_name']}: {done.stderr.strip()[:200]}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["plan", "cut"])
    p.add_argument("out", type=Path)
    p.add_argument("--videos", type=Path, help="folder with the raw MmodalFire mp4 recordings")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clips, skipped, dropped = plan()
    with open(args.out / "clips.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(clips[0])); w.writeheader(); w.writerows(clips)
    summary = write_splits(clips, args.out)
    keys = ["split", "test_day", "part", "experiments", "clips", "positives", "fire", "before_fire", "dry_ice", "mist", "blank"]
    with open(args.out / "splits_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=0); w.writeheader(); w.writerows(summary)
    print(f"clips {len(clips)}  positives {sum(c['label'] for c in clips)}  skipped at recording edges {len(skipped)}  left out by exclusions.csv or no visible vapour {dropped}")
    for row in summary:
        print("  ".join(f"{k}={row.get(k, 0)}" for k in keys))
    if args.mode == "cut":
        (args.out / "videos").mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            errors = [e for e in pool.map(lambda c: cut(c, args.videos, args.out, args.ffmpeg), clips) if e]
        print(f"cut done, errors {len(errors)}")
        for e in errors[:10]:
            print(" ", e)
        return 1 if errors else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
