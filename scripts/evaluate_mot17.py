"""Compare our tracking and counting of PERSONS with the MOT17 ground truth.

Uses cached detections (scripts/cache_detections.py), so it runs in seconds.

1. Tracking scores (MOTA, IDF1, HOTA...) with the MOT17 protocol of the `trackers` package
   (same matching rules as the official TrackEval).
2. Counting: ground-truth boxes and our tracked boxes go through the SAME LineCounter and
   ZoneCounter; the two results are compared.

For counting, the reference is every annotated person: MOT17 classes 1 (pedestrian),
2 (person on vehicle) and 7 (static person), including hidden ones.

Usage:
    python scripts/evaluate_mot17.py --seq mot17-04 --gt data/gt/gt-04.txt --config configs/mot17-04.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path, to_pixels  # noqa: E402
from src.counter import LineCounter, ZoneCounter  # noqa: E402
from src.tracker import Tracker  # noqa: E402

PERSON = 0
GT_PERSON_CLASSES = (1, 2, 7)
NAMES = {PERSON: "person"}


def run_counters(frames: list[sv.Detections], cfg: dict, size) -> dict:
    w, h = size
    opts = cfg.get("counting") or {}
    lines = [LineCounter(l["name"], *to_pixels([l["start"], l["end"]], w, h), classes=[PERSON], **opts)
             for l in cfg.get("lines") or []]
    zones = [ZoneCounter(z["name"], to_pixels(z["polygon"], w, h), classes=[PERSON])
             for z in cfg.get("zones") or []]
    occupancy = {z.name: [] for z in zones}
    events = []
    for i, d in enumerate(frames):
        for c in lines:
            for e in c.update(d, NAMES, i):
                box = d.xyxy[list(d.tracker_id).index(e["tracker_id"])]
                events.append((e["source"], e["direction"], i, (box[0] + box[2]) / 2))
        for c in zones:
            c.update(d, NAMES, i)
        for z in zones:
            occupancy[z.name].append(z.current_count)
    return {"lines": {l.name: {k: l.count(k) for k in (l.dir_in, l.dir_out)} for l in lines},
            "events": events, "entered": {z.name: z.total_entries for z in zones}, "occupancy": occupancy}


def match_events(truth: list, ours: list, max_frames: int = 30, max_px: float = 100) -> int:
    """Crossings found at the same line, direction, moment (1 s) and place (one-to-one)."""
    pairs = sorted((abs(a[2] - b[2]), i, j) for i, a in enumerate(truth) for j, b in enumerate(ours)
                   if a[:2] == b[:2] and abs(a[2] - b[2]) <= max_frames and abs(a[3] - b[3]) <= max_px)
    used_t, used_o = set(), set()
    for _, i, j in pairs:
        if i not in used_t and j not in used_o:
            used_t.add(i)
            used_o.add(j)
    return len(used_t)


def load_gt(path: Path, n_frames: int) -> list[sv.Detections]:
    gt = np.loadtxt(path, delimiter=",")
    gt = gt[np.isin(gt[:, 7], GT_PERSON_CLASSES)]
    out = []
    for i in range(n_frames):
        r = gt[gt[:, 0] == i + 1]  # MOT frames start at 1
        out.append(sv.Detections(xyxy=np.column_stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]]),
                                 class_id=np.zeros(len(r), int), tracker_id=r[:, 1].astype(int))
                   if len(r) else sv.Detections.empty())
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="mot17-04")
    p.add_argument("--gt", default="data/gt/gt-04.txt")
    p.add_argument("--config", default="configs/mot17-04.yaml")
    p.add_argument("--model", default="yolov8n")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    cache = resolve_path("outputs/_cache") / f"{args.seq}_{args.model}_{args.imgsz}.npz"
    if not cache.exists():
        sys.exit(f"Missing {cache}\nRun: python scripts/cache_detections.py --source data/{args.seq}.mp4"
                 f" --model {args.model}.pt --imgsz {args.imgsz}")
    cfg = load_config(args.config)
    z = np.load(cache)
    rows, n, size = z["rows"], int(z["frames"]), z["size"]

    # --- our tracker, all classes, exactly as in the pipeline; persons are kept afterwards
    tracker = Tracker.from_config(cfg, float(z["fps"]))
    ours, mot = [], []
    for i in range(n):
        r = rows[rows[:, 0] == i]
        d = tracker(sv.Detections(xyxy=r[:, 1:5], confidence=r[:, 5], class_id=r[:, 6].astype(int))
                    if len(r) else sv.Detections.empty())
        if len(d):
            d = d[d.class_id == PERSON]
        ours.append(d)
        for b, t, c in zip(d.xyxy, d.tracker_id if len(d) else [], d.confidence if len(d) else []):
            mot.append(f"{i + 1},{t + 1},{b[0]:.1f},{b[1]:.1f},{b[2] - b[0]:.1f},{b[3] - b[1]:.1f},{c:.3f},-1,-1,-1")
    pred = cache.with_suffix(".mot.txt")
    pred.write_text("\n".join(mot) + "\n", encoding="utf-8")

    # --- 1. tracking scores
    from trackers.eval import evaluate_mot_sequence

    gt_path = resolve_path(args.gt)
    res = evaluate_mot_sequence(gt_path, pred, metrics=["CLEAR", "HOTA", "Identity"], class_config="mot17")
    c, hota, idm = res.CLEAR, res.HOTA, res.Identity
    pct = lambda v: round(100 * float(v), 1)
    tracking = {"MOTA": pct(c.MOTA), "IDF1": pct(idm.IDF1), "HOTA": pct(hota.HOTA),
                "recall": pct(c.CLR_Re), "precision": pct(c.CLR_Pr), "id_switches": int(c.IDSW)}

    # --- 2. counting
    ref, got = run_counters(load_gt(gt_path, n), cfg, size), run_counters(ours, cfg, size)
    zones = {}
    for name, truth in ref["occupancy"].items():
        t, o = np.array(truth), np.array(got["occupancy"][name])
        zones[name] = {"mean_inside_gt": round(float(t.mean()), 1), "mean_inside_ours": round(float(o.mean()), 1),
                       "mean_abs_error": round(float(np.abs(t - o).mean()), 2),
                       "entered_gt": ref["entered"][name], "entered_ours": got["entered"][name]}
    lines = {k: {"gt": ref["lines"][k], "ours": got["lines"][k]} for k in ref["lines"]}
    crossings = {"truth": len(ref["events"]), "ours": len(got["events"]),
                 "correct": match_events(ref["events"], got["events"])}
    ids = lambda frames: len({int(t) for d in frames if len(d) for t in d.tracker_id})
    report = {"sequence": args.seq, "model": args.model, "imgsz": args.imgsz, "frames": n,
              "inference_ms": round(float(z["inference_ms"]), 1), "device": str(z["device"]),
              "tracking": tracking, "crossings": crossings, "lines": lines, "zones": zones,
              "unique_persons_gt": ids(load_gt(gt_path, n)), "unique_ids_ours": ids(ours)}

    out = resolve_path("results") / f"{args.seq}_{args.model}_{args.imgsz}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{args.seq} | {args.model} imgsz {args.imgsz} | {n} frames")
    print("Tracking :", ", ".join(f"{k} {v}" for k, v in tracking.items()))
    tg = to = 0
    for k, v in lines.items():
        g, o = sum(v["gt"].values()), sum(v["ours"].values())
        tg, to = tg + g, to + o
        print(f"Line {k:<12}: truth {g:3d} {v['gt']} | ours {o:3d} {v['ours']}")
    print(f"All lines        : truth {tg} | ours {to} | correct (matched one by one) {crossings['correct']}")
    for k, v in zones.items():
        print(f"Zone {k:<12}: {v}")
    print(f"Unique persons   : truth {report['unique_persons_gt']} | our IDs {report['unique_ids_ours']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
