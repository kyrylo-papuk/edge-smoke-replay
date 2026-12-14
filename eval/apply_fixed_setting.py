#!/usr/bin/env python3
"""Applies one alarm setting, chosen elsewhere, to replay logs of another video set.

  apply_fixed_setting.py --manifest data/test2/manifest.csv --setting results/ablation_s42/results.json \
      --logs s42_A=runs/test2_s42_A --logs s42_B=runs/test2_s42_B ... --out results/test2_ab

Nothing is selected here: the threshold and the K-of-N rule are read from an Experiment 1 result
file and used as they are. The manifest needs a `truth` column (event / no_event / unclear).
Two alarm definitions per video, both with the same numbers:
  smoke        the Experiment 1 definition: detections of class `smoke`
  smoke_fire   detections of class `smoke` or `fire`
Counts of videos only."""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate  # noqa: E402

TRUTHS = ("event", "no_event", "unclear")


def any_class_frames(path, frames):
    """The frames of load_log with smoke_score replaced by the best score of any class."""
    best = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if record.get("type") == "frame":
                    best[record["idx"]] = max((d["score"] for d in record["dets"]), default=0.0)
    return [dict(frame, smoke_score=best[frame["idx"]]) for frame in frames]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--setting", required=True, type=Path, help="results.json of the experiment that chose the setting")
    p.add_argument("--logs", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    setting = json.loads(args.setting.read_text(encoding="utf-8"))["selection"]["setting"]
    rows = evaluate.read_manifest(args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    per_video, models = [], []
    for item in args.logs:
        name, folder = item.split("=", 1)
        counts = {rule: {t: [0, 0] for t in TRUTHS} for rule in ("smoke", "smoke_fire")}
        for row in rows:
            path = Path(folder) / f"{row['clip_id']}.jsonl"
            log = evaluate.load_log(path, row)
            smoke = evaluate.events(log["frames"], **setting)
            both = evaluate.events(any_class_frames(path, log["frames"]), **setting)
            for rule, ev in (("smoke", smoke), ("smoke_fire", both)):
                counts[rule][row["truth"]][0] += ev["alarm_events"] > 0
                counts[rule][row["truth"]][1] += 1
            per_video.append(dict(model=name, clip_id=row["clip_id"], truth=row["truth"], lookalike=row["lookalike"],
                                  frames=len(log["frames"]), alarm_smoke=int(smoke["alarm_events"] > 0),
                                  first_alarm_smoke=smoke["alarm_start_times"][0] if smoke["alarm_start_times"] else "",
                                  alarm_smoke_fire=int(both["alarm_events"] > 0),
                                  first_alarm_smoke_fire=both["alarm_start_times"][0] if both["alarm_start_times"] else ""))
        models.append(dict(model=name, **{rule: {t: f"{a}/{n}" for t, (a, n) in c.items()} for rule, c in counts.items()}))
        print(name, {rule: {t: f"{a}/{n}" for t, (a, n) in c.items()} for rule, c in counts.items()})
    with (args.out / "per_video.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_video[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_video)
    (args.out / "summary.json").write_text(json.dumps(dict(setting=setting, setting_from=args.setting.as_posix(), models=models),
                                                     indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
