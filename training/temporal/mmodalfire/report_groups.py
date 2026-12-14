#!/usr/bin/env python3
"""Per-group results of the MmodalFire run: train_temporal.py reports one confusion matrix per split,
this script breaks the test clips down by what they show.

  report_groups.py CLIPS_CSV RUN_DIR [OUT_JSON [OUT_MD]]

For every split and arm, at the threshold fixed on validation:
  three groups of clips: fire (also by phase: flame / smoke_only / after_flame), vapour (dry ice and mist
  together) and no_event (the scene before ignition and the empty room)
  experiments: fire experiments with at least one alarm; vapour experiments with at least one false alarm;
  experiments with a false alarm before ignition or in the empty room
  delay: seconds from the first labelled fire clip of an experiment to its first alarmed fire clip
  frame order: the same counts when the 36 frames of every test clip are shuffled (three permutations)
Counts only. With 2 to 11 experiments in a test day, percentages would suggest a precision that is not there."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path


def day_name(mmdd):
    """Recording days are named MMDD in the dataset: "0802" -> "2 Aug"."""
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    return f"{int(mmdd[2:])} {months[int(mmdd[:2]) - 1]}"


def table(out):
    """One row per test day and group; in each cell the alarmed clips of every repeat, in seed order."""
    names = {"fire": "fire, all phases", "fire/flame": "fire: flame visible", "fire/smoke_only": "fire: smoke, no flame yet",
             "fire/after_flame": "fire: after the flame", "vapour": "vapour (dry ice or mist)", "no_event": "no event"}
    runs = defaultdict(dict)  # (split, arm) -> repeat -> entry
    for o in out:
        runs[(o["split"], o["arm"])][o["repeat"]] = o
    lines = ["| Test day | Clips shown | Clips | Frame network: clips with alarm | ConvGRU network: clips with alarm | ConvGRU, frames shuffled (three orders) |",
             "|---|---|---:|---|---|---|"]
    for split in sorted({o["split"] for o in out}):
        frame, gru = runs[(split, "frame")], runs[(split, "gru")]
        first = frame[min(frame)]
        for group in names:
            if group not in first["alarms_of_clips"]:
                continue
            cell = lambda arm: " / ".join(arm[r]["alarms_of_clips"][group].split("/")[0] for r in sorted(arm))
            def span(entry):  # the three shuffled frame orders of one model: lowest and highest count
                counts = [d[group] for d in entry["alarms_with_shuffled_frame_order"]]
                return str(counts[0]) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
            shuffled = "" if "/" in group else " / ".join(span(gru[r]) for r in sorted(gru))
            lines.append(f"| {day_name(first['test_day'])} | {names[group]} | "
                         f"{first['alarms_of_clips'][group].split('/')[1]} | {cell(frame)} | {cell(gru)} | {shuffled} |")
    lines += ["", "| Test day | Fire experiments with an alarm (frame; ConvGRU) | Vapour experiments with a false alarm (frame; ConvGRU) "
              "| Thresholds (frame; ConvGRU) |", "|---|---|---|---|"]
    for split in sorted({o["split"] for o in out}):
        frame, gru = runs[(split, "frame")], runs[(split, "gru")]
        both = lambda key: "; ".join(" / ".join(str(arm[r][key]) for r in sorted(arm)) for arm in (frame, gru))
        day = frame[min(frame)]["test_day"]
        lines.append(f"| {day_name(day)} | {both('fire_experiments_found')} | {both('vapour_experiments_with_false_alarm')} "
                     f"| {both('threshold')} |")
    return "\n".join(lines) + "\n"


def main():
    clips = {int(r["id"]): r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
    run_dir, out = Path(sys.argv[2]), []
    for result_path in sorted(run_dir.glob("split*_r*/*/result.json")):
        result = json.loads(result_path.read_text())
        threshold = result["threshold_from_validation"]
        rows = [dict(clips[int(r["id"])], score=float(r["score"]),
                     shuffled=[float(r[f"score_shuffled_{i}"]) for i in (1, 2, 3)])
                for r in csv.DictReader(open(result_path.parent / "test_scores.csv", encoding="utf-8"))]
        shuffled = [defaultdict(int) for _ in range(3)]  # per frame-order permutation: group -> alarms
        for r in rows:
            for i, value in enumerate(r["shuffled"]):
                shuffled[i][r["report_group"]] += value >= threshold
        counts = defaultdict(lambda: [0, 0])  # name -> [alarms, clips]
        per_experiment = defaultdict(list)
        for r in rows:
            alarm = r["score"] >= threshold
            names = [r["report_group"]] + ([f"fire/{r['phase']}"] if r["group"] == "fire" else [])
            for name in names:
                counts[name][0] += alarm
                counts[name][1] += 1
            per_experiment[r["view_id"]].append((float(r["seconds_from_listed_start"]), r["group"], alarm))
        fire_found, fire_total, false_exp, other_total, delays = 0, 0, [], 0, {}
        vapour_false, vapour_total = 0, 0
        for experiment, items in sorted(per_experiment.items()):
            fire = sorted((t, a) for t, g, a in items if g == "fire")
            if fire:
                fire_total += 1
                hits = [t for t, a in fire if a]
                fire_found += bool(hits)
                delays[experiment] = round(hits[0] - fire[0][0], 1) if hits else None
                if any(a for t, g, a in items if g == "before_fire"):
                    false_exp.append(experiment + " (before fire)")
            else:
                other_total += 1
                is_vapour = items[0][1] in ("dry_ice", "mist")
                vapour_total += is_vapour
                if any(a for _, _, a in items):
                    vapour_false += is_vapour
                    false_exp.append(f"{experiment} ({items[0][1]})")
        out.append(dict(split=result["split"], repeat=result["config"]["repeat"], seed=result["seed"], arm=result["arm"],
                        test_day=rows[0]["camera_id"], threshold=round(threshold, 4), kept_epoch=result.get("best_epoch"),
                        test_average_precision=round(result["test"]["average_precision"], 4),
                        alarms_of_clips={k: f"{v[0]}/{v[1]}" for k, v in sorted(counts.items())},
                        alarms_with_shuffled_frame_order=[{g: d.get(g, 0) for g in ("fire", "vapour", "no_event")
                                                           if g in counts} for d in shuffled],
                        fire_experiments_found=f"{fire_found}/{fire_total}", experiments_without_fire=other_total,
                        vapour_experiments_with_false_alarm=f"{vapour_false}/{vapour_total}",
                        experiments_with_false_alarm=false_exp, delay_seconds=delays))
    text = json.dumps(out, indent=1)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(text, encoding="utf-8")
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(table(out), encoding="utf-8")
    for o in out:
        print(f"split {o['split']} r{o['repeat']} day {o['test_day']} {o['arm']:5s} thr {o['threshold']}: " + "  ".join(f"{k} {v}" for k, v in o["alarms_of_clips"].items()))
        print(f"      fire experiments found {o['fire_experiments_found']}; vapour experiments with a false alarm {o['vapour_experiments_with_false_alarm']}; false alarm in {o['experiments_with_false_alarm'] or 'none'}; delay {o['delay_seconds']}")


if __name__ == "__main__":
    main()
