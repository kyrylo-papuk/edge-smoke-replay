"""One row per trained pair (same split, same seed): frame network against ConvGRU network.

  pair_table.py GROUPS_JSON RUNS_DIR [TEST2_SUMMARY_JSON] > pairs.md

GROUPS_JSON is written by report_groups.py; RUNS_DIR holds split*_r*/<arm>/result.json; the optional third
file is the summary.json of score_videos.py. Counts only; nothing is selected or tuned here.
"""
import json
import statistics
import sys
from pathlib import Path

DAYS = {"0802": "2 Aug", "0803": "3 Aug", "0804": "4 Aug", "0808": "8 Aug", "0810": "10 Aug"}


def num(text):
    return int(text.split("/")[0])


def main():
    groups = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    runs = Path(sys.argv[2])
    test2 = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")) if len(sys.argv) > 3 else None
    by = {(g["split"], g["repeat"], g["arm"]): g for g in groups}
    t2 = {(m["split"], m["repeat"], m["arm"]): m for m in test2["models"]} if test2 else {}
    pairs = sorted({(s, r) for s, r, _ in by})
    head = ["Test day", "Seed", "Fire clips with alarm (frame; GRU)", "No-event clips with alarm (frame; GRU)",
            "Vapour clips with alarm (frame; GRU)", "Optimizer steps of planned (frame; GRU)",
            "ONNX step, ms p50 (frame; GRU)"]
    if test2:
        head += ["Other places: event videos (frame; GRU)", "Other places: no-event videos (frame; GRU)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tally = {k: [0, 0, 0] for k in ("fire", "no_event", "t2_event", "t2_no_event")}  # frame more, gru more, equal

    def count(key, a, b):
        tally[key][0 if a > b else 1 if b > a else 2] += 1

    ms = {"frame": [], "gru": []}
    for split, repeat in pairs:
        f, g = by[(split, repeat, "frame")], by[(split, repeat, "gru")]
        res = {arm: json.loads((runs / f"split{split}_r{repeat}" / arm / "result.json").read_text(encoding="utf-8"))
               for arm in ("frame", "gru")}
        cell = lambda key: f"{f['alarms_of_clips'].get(key, '–')}; {g['alarms_of_clips'].get(key, '–')}"
        count("fire", num(f["alarms_of_clips"]["fire"]), num(g["alarms_of_clips"]["fire"]))
        count("no_event", num(f["alarms_of_clips"]["no_event"]), num(g["alarms_of_clips"]["no_event"]))
        for arm in ms:
            ms[arm].append(res[arm]["onnx_step"]["cpu_ms_per_frame_p50"])
        row = [DAYS[f["test_day"]], str(f["seed"]), cell("fire"), cell("no_event"), cell("vapour"),
               "; ".join(f"{res[a]['optimizer_steps']}/{res[a]['expected_steps']}" for a in ("frame", "gru")),
               "; ".join(f"{res[a]['onnx_step']['cpu_ms_per_frame_p50']:.1f}" for a in ("frame", "gru"))]
        if test2:
            a, b = t2[(split, repeat, "frame")], t2[(split, repeat, "gru")]
            count("t2_event", num(a["event"]), num(b["event"]))
            count("t2_no_event", num(a["no_event"]), num(b["no_event"]))
            row += [f"{a['event']}; {b['event']}", f"{a['no_event']}; {b['no_event']}"]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"Pairs: {len(pairs)}. In how many pairs each network has the larger count (frame / GRU / equal):", ""]
    names = dict(fire="fire clips with alarm, same room", no_event="no-event clips with alarm, same room",
                 t2_event="event videos with alarm, other places", t2_no_event="no-event videos with alarm, other places")
    for key, (a, b, c) in tally.items():
        if key.startswith("t2") and not test2:
            continue
        lines.append(f"- {names[key]}: {a} / {b} / {c}")
    lines += ["", "ONNX streaming step on the laptop CPU, 2 threads, median of the per-model p50: "
              + "; ".join(f"{arm} {statistics.median(v):.1f} ms" for arm, v in ms.items()) + "."]
    sys.stdout.buffer.write(("\n".join(lines) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
