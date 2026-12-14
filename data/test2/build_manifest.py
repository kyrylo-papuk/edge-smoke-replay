#!/usr/bin/env python3
"""Builds the manifest of the out-of-domain video set ("test 2") from our coarse video table.

  build_manifest.py VIDEO_TABLE.csv DATASETS_ROOT OUT.csv

Selection, fixed before any model was run on these videos (see PROTOCOL.md):
  fixed camera, picture quality "ok", not part of the Experiment 1 clip set, and one of
  MIVIA Fire, KMU Fire & Smoke, or the negative videos of the FIRESENSE fire set.
Truth per video:
  event     the publisher labels it fire or smoke, or our table saw smoke or flame in it
  no_event  the publisher labels it negative and our table saw neither smoke nor flame
  unclear   everything else; reported separately and counted neither way
The videos themselves are third-party and are not redistributed; this file lists names and facts only."""
import csv, sys
from pathlib import Path

FOLDER = {"MIVIA Fire": "mivia/mivia_fire", "KMU": "kmu/unpacked", "FIRESENSE fire": "firesense/fire_videos"}
PUBLISHER_EVENT = {("MIVIA Fire", "fire"), ("KMU", "smoke")}


def main():
    table, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = []
    for r in csv.DictReader(table.open(encoding="utf-8-sig")):
        if r["source"] not in FOLDER or r["camera"] != "fixed" or r["quality"] != "ok" or r["in_old_test"] != "no":
            continue
        if r["source"] == "FIRESENSE fire" and r["dataset_label"] != "negative":
            continue
        seen = "yes" in (r["smoke"], r["flame"])
        if (r["source"], r["dataset_label"]) in PUBLISHER_EVENT or seen:
            truth = "event"
        elif r["smoke"] == "no" and r["flame"] == "no":
            truth = "no_event"
        else:
            truth = "unclear"
        local = f"{FOLDER[r['source']]}/{r['file']}"
        if not (root / local).is_file():
            raise SystemExit(f"missing video: {root / local}")
        rows.append(dict(clip_id=r["id"], local_path=local, label="positive" if truth == "event" else "negative",
                         type=r["lookalike"] if truth != "event" else "event", scene_id=r["id"],
                         duration_seconds=r["seconds"], truth=truth, source=r["source"], file=r["file"],
                         publisher_label=r["dataset_label"], smoke_seen=r["smoke"], flame_seen=r["flame"],
                         lookalike=r["lookalike"], scene=r["scene"], size=r["size"], fps=r["fps"]))
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = {t: sum(r["truth"] == t for r in rows) for t in ("event", "no_event", "unclear")}
    print(len(rows), "videos", counts)


if __name__ == "__main__":
    main()
