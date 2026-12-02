"""Per-frame pipeline: detect -> track -> count -> annotate.

Shared by the CLI scripts and the Streamlit dashboard.
"""
from __future__ import annotations

import time
from collections import Counter

import cv2
import numpy as np
import supervision as sv

from src.config import to_pixels
from src.counter import LineCounter, ZoneCounter
from src.detector import Detector
from src.tracker import Tracker

ZONE_COLOR = sv.Color.from_hex("#3B82F6")
FORBIDDEN_COLOR = sv.Color.from_hex("#EF4444")
LINE_COLOR = sv.Color.from_hex("#FACC15")


class SurveillancePipeline:
    def __init__(self, cfg: dict, width: int, height: int, fps: float,
                 detector: Detector | None = None):
        self.cfg = cfg
        self.width, self.height, self.fps = width, height, fps
        self.detector = detector or Detector.from_config(cfg)
        self.class_names = self.detector.class_names
        self.tracker = Tracker.from_config(cfg, frame_rate=fps)

        self.lines = [
            LineCounter(l["name"], *to_pixels([l["start"], l["end"]], width, height))
            for l in cfg.get("lines", []) or []
        ]
        self.zones = [
            ZoneCounter(z["name"], to_pixels(z["polygon"], width, height),
                        max_objects=z.get("max_objects"), forbidden=z.get("forbidden", False),
                        forbidden_classes=z.get("forbidden_classes"))
            for z in cfg.get("zones", []) or []
        ]

        scale = max(0.4, min(width, height) / 1080)
        self.box_annotator = sv.BoxAnnotator(thickness=max(1, int(2 * scale)))
        self.label_annotator = sv.LabelAnnotator(text_scale=0.5 * scale,
                                                 text_thickness=max(1, int(scale)))
        self.trace_annotator = sv.TraceAnnotator(trace_length=40, thickness=max(1, int(2 * scale)),
                                                 color_lookup=sv.ColorLookup.TRACK)
        self.line_annotators = [
            sv.LineZoneAnnotator(thickness=max(2, int(3 * scale)), color=LINE_COLOR,
                                 text_scale=0.6 * scale, text_thickness=max(1, int(2 * scale)))
            for _ in self.lines
        ]
        self.zone_annotators = [
            sv.PolygonZoneAnnotator(z.zone, color=FORBIDDEN_COLOR if z.forbidden else ZONE_COLOR,
                                    thickness=max(2, int(2 * scale)), text_scale=0.6 * scale,
                                    text_thickness=max(1, int(2 * scale)), opacity=0.15)
            for z in self.zones
        ]
        self.text_scale = 0.7 * scale
        self.frame_idx = 0
        self.last_timings: dict[str, float] = {}
        self.track_ids: set[int] = set()
        self.track_classes: Counter = Counter()  # unique track ids per class

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict], dict]:
        """Process one BGR frame. Returns (annotated frame, events, stats)."""
        t0 = time.perf_counter()
        detections = self.detector(frame)
        t1 = time.perf_counter()
        tracked = self.tracker(detections)
        t2 = time.perf_counter()
        for tid, cid in zip(tracked.tracker_id if len(tracked) else [], tracked.class_id if len(tracked) else []):
            if int(tid) not in self.track_ids:
                self.track_ids.add(int(tid))
                self.track_classes[self.class_names[int(cid)]] += 1

        events: list[dict] = []
        for counter in (*self.lines, *self.zones):
            events.extend(counter.update(tracked, self.class_names, self.frame_idx))
        for e in events:
            e["time_s"] = round(self.frame_idx / self.fps, 2)

        annotated = self.annotate(frame, tracked)
        t3 = time.perf_counter()
        self.last_timings = {"detect_ms": (t1 - t0) * 1000, "track_ms": (t2 - t1) * 1000,
                             "count_annotate_ms": (t3 - t2) * 1000, "total_ms": (t3 - t0) * 1000}
        stats = self.stats(tracked)
        self.frame_idx += 1
        return annotated, events, stats

    def annotate(self, frame: np.ndarray, tracked: sv.Detections) -> np.ndarray:
        out = frame.copy()
        for z, ann in zip(self.zones, self.zone_annotators):
            out = ann.annotate(out, label=f"{z.name}: {z.current_count}")
        if len(tracked):
            labels = [f"#{int(t)} {self.class_names[int(c)]}"
                      for t, c in zip(tracked.tracker_id, tracked.class_id)]
            out = self.trace_annotator.annotate(out, tracked)
            out = self.box_annotator.annotate(out, tracked)
            out = self.label_annotator.annotate(out, tracked, labels)
        for l, ann in zip(self.lines, self.line_annotators):
            out = ann.annotate(out, line_counter=l.zone)
        return self.draw_panel(out, len(tracked))

    def draw_panel(self, frame: np.ndarray, n_tracked: int) -> np.ndarray:
        fps = 1000 / self.last_timings["total_ms"] if self.last_timings.get("total_ms") else 0.0
        rows = [f"{self.detector.name} | {fps:.1f} FPS | tracked: {n_tracked}"]
        rows += [f"{l.name}: in {l.in_count} / out {l.out_count}" for l in self.lines]
        rows += [f"{z.name}: now {z.current_count} / entries {z.total_entries}" for z in self.zones]
        line_h = int(32 * self.text_scale / 0.7)
        w = int(max(len(r) for r in rows) * 14 * self.text_scale / 0.7) + 20
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, line_h * len(rows) + 12), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        for i, r in enumerate(rows):
            cv2.putText(frame, r, (10, line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                        self.text_scale, (255, 255, 255), max(1, int(2 * self.text_scale)), cv2.LINE_AA)
        return frame

    def stats(self, tracked: sv.Detections | None = None) -> dict:
        return {
            "frame": self.frame_idx,
            "tracked": 0 if tracked is None else len(tracked),
            "lines": {l.name: l.stats() for l in self.lines},
            "zones": {z.name: z.stats() for z in self.zones},
            "timings_ms": {k: round(v, 1) for k, v in self.last_timings.items()},
        }
