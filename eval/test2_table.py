"""Per-video table of test 2: how many models of each kind raise an alarm on each video.

  test2_table.py MANIFEST AB_PER_VIDEO.csv CD_PER_VIDEO.csv > test2.md

AB_PER_VIDEO.csv comes from apply_fixed_setting.py, CD_PER_VIDEO.csv from training/temporal/score_videos.py.
Counts only.
"""
import collections
import csv
import sys


def read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    manifest = read(sys.argv[1])
    ab, cd = read(sys.argv[2]), read(sys.argv[3])
    hits, models = collections.Counter(), collections.defaultdict(set)
    for r in ab:
        kind = r["model"].split("_")[1]  # A or B
        models[kind].add(r["model"])
        hits[(r["clip_id"], kind)] += int(r["alarm_smoke"])
        hits[(r["clip_id"], kind + "+")] += int(r["alarm_smoke_fire"])
    scored = set()
    for r in cd:
        kind = "C" if r["arm"] == "frame" else "D"
        models[kind].add((r["split"], r["repeat"]))
        scored.add(r["clip_id"])
        hits[(r["clip_id"], kind)] += int(r["alarm"])
    n = {k: len(v) for k, v in models.items()}
    lines = [f"Models: A {n['A']}, B {n['B']} (YOLO11n, three seeds each); C {n['C']} (frame network), D {n['D']} "
             "(ConvGRU network), five training splits x three seeds each. Each cell: models with an alarm on the video.",
             "A and B: detections of class `smoke`; in brackets `smoke` or `fire`. A dash: video too short for C and D.", "",
             "| Video | Truth | Seen in the picture | Scene | A | B | C | D |", "|---|---|---|---|---|---|---|---|"]
    totals = collections.defaultdict(lambda: collections.Counter())
    for truth in ("event", "no_event", "unclear"):
        for m in manifest:
            if m["truth"] != truth:
                continue
            c = m["clip_id"]
            seen = ", ".join(x for x in (("smoke" if m["smoke_seen"] == "yes" else ""), ("flame" if m["flame_seen"] == "yes" else ""),
                                         (m["lookalike"] if m["lookalike"] not in ("none", "") else "")) if x) or "–"
            cdc = [f"{hits[(c, k)]}/{n[k]}" if c in scored else "–" for k in ("C", "D")]
            lines.append(f"| {c} | {truth} | {seen} | {m['scene']} | {hits[(c, 'A')]}/{n['A']} ({hits[(c, 'A+')]}) | "
                         f"{hits[(c, 'B')]}/{n['B']} ({hits[(c, 'B+')]}) | {cdc[0]} | {cdc[1]} |")
            for k in ("A", "B"):
                totals[truth][k] += hits[(c, k)] > 0
            if c in scored:
                for k in ("C", "D"):
                    totals[truth][k] += hits[(c, k)] > 0
                totals[truth]["scored"] += 1
            totals[truth]["videos"] += 1
    lines += ["", "Videos on which at least one model of the kind raises an alarm:", ""]
    for truth, t in totals.items():
        lines.append(f"- {truth}: A {t['A']}/{t['videos']}, B {t['B']}/{t['videos']}, C {t['C']}/{t['scored']}, D {t['D']}/{t['scored']}")
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
