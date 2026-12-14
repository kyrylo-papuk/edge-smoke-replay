#!/usr/bin/env python3
"""One table for several A/B evaluations that differ only in the training seed.

  python eval/summarize_seeds.py --run 42=results/ablation_s42 --run 43=results/ablation_s43 --out results/ablation_seeds.md

Each folder is an eval/evaluate.py output with models named survany, A and B. Counts only:
with 15 negative and 9 positive test clips, percentages would suggest a precision that is not there.
"""
import argparse
import json
from pathlib import Path

NEGATIVE_SLICES = (("steam", "steam"), ("fog", "fog"), ("cloud", "cloud"), ("general_negative", "other"))


def row(block, slices):
    cells = [f'{block["positive_clips_with_alarm"]}/{block["positive_clips"]}',
             f'{block["negative_clips_with_alarm"]}/{block["negative_clips"]}']
    cells += [f'{slices[key]["negative_clips_with_alarm"]}/{slices[key]["negative_clips"]}' for key, _ in NEGATIVE_SLICES]
    return cells + [str(block["false_alarm_events"])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="SEED=DIR")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    runs = {}
    for value in args.run:
        seed, folder = value.split("=", 1)
        runs[seed] = json.loads((Path(folder) / "results.json").read_text(encoding="utf-8"))
    settings = {json.dumps(r["config"]["setting"], sort_keys=True) for r in runs.values()}
    if len(settings) != 1:
        raise SystemExit(f"runs use different common settings: {settings}")
    setting = json.loads(settings.pop())
    header = ("| Seed | Model | Smoke clips detected | Negative clips with alarm | Steam | Fog | Cloud | Other | False alarm events |\n"
              "|---|---|---:|---:|---:|---:|---:|---:|---:|")
    lines = ["# A/B ablation across training seeds (test split)", "",
             f'Common setting, chosen on calibration scenes with the baseline: threshold {setting["threshold"]:.2f}, '
             f'{setting["k"]}-of-{setting["n"]}.', "", header]
    first = next(iter(runs.values()))["models"]["survany"]
    lines.append("| – | survany (baseline) | " + " | ".join(row(first["test"], first["slices"])) + " |")
    for seed, result in runs.items():
        for name in ("A", "B"):
            model = result["models"][name]
            lines.append(f"| {seed} | {name} | " + " | ".join(row(model["test"], model["slices"])) + " |")
    lines += ["", "Each model with its own threshold and rule, chosen on the same calibration scenes by the same criterion:", "",
              header.replace("| Model |", "| Model (threshold, rule) |")]
    for seed, result in runs.items():
        for name in ("A", "B"):
            own = result["models"][name]["secondary_individual_calibration"]
            s = own["selection"]["setting"]
            lines.append(f'| {seed} | {name} ({s["threshold"]:.2f}, {s["k"]}/{s["n"]}) | ' + " | ".join(row(own["test"], own["slices"])) + " |")
    lines += ["", "Verification-time curve at the common threshold (M positive samples in a row at 2 Hz): "
              "false alarm events / smoke clips detected.", "",
              "| Seed | Model | " + " | ".join(f'M={pt["m"]} ({pt["nominal_window_seconds"]:g} s)' for pt in first["verification_time_curve"]) + " |",
              "|---|---|" + "---:|" * len(first["verification_time_curve"])]
    curve = lambda model: " | ".join(f'{pt["aggregate"]["false_alarm_events"]} / {pt["aggregate"]["positive_clips_with_alarm"]}'
                                     for pt in model["verification_time_curve"])
    lines.append(f"| – | survany (baseline) | {curve(first)} |")
    for seed, result in runs.items():
        for name in ("A", "B"):
            lines.append(f'| {seed} | {name} | {curve(result["models"][name])} |')
    lines += ["", "B minus A per seed at the common setting (negative = B better for alarms, positive = B better for smoke):", "",
              "| Seed | Negative clips with alarm | False alarm events | Smoke clips detected |", "|---|---:|---:|---:|"]
    for seed, result in runs.items():
        a, b = result["models"]["A"]["test"], result["models"]["B"]["test"]
        lines.append(f'| {seed} | {b["negative_clips_with_alarm"] - a["negative_clips_with_alarm"]:+d} | '
                     f'{b["false_alarm_events"] - a["false_alarm_events"]:+d} | '
                     f'{b["positive_clips_with_alarm"] - a["positive_clips_with_alarm"]:+d} |')
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
