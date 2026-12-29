"""Per-frame pipeline: detect -> track -> count -> alerts -> annotate.

Shared by run_pipeline.py and the Streamlit dashboard.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv

from src.alerts import AlertManager
from src.config import to_pixels
from src.counter import LineCounter, ZoneCounter
from src.detector import Detector
from src.tracker import Tracker

ZONE_COLOR = sv.Color.from_hex("#3B82F6")       # blue: normal zone
FORBIDDEN_COLOR = sv.Color.from_hex("#EF4444")  # red: forbidden zone
SATURATED_COLOR = sv.Color.from_hex("#F97316")  # orange: zone above its max
LINE_COLORS = [(0, 215, 255), (255, 255, 0), (0, 255, 0)]  # BGR, one per line: yellow, cyan, green
ALERT_DISPLAY_SECONDS = 3.0


@dataclass
class FrameResult:
    frame: np.ndarray                 # annotated BGR frame
    events: list[dict] = field(default_factory=list)
    alerts: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _class_names(ids, names: dict) -> str:
    return ", ".join(names[i] for i in ids) if ids else "all classes"


class SurveillancePipeline:
    def __init__(self, cfg: dict, width: int, height: int, fps: float,
                 detector: Detector | None = None):
        self.cfg = cfg
        self.width, self.height, self.fps = width, height, fps
        self.detector = detector or Detector.from_config(cfg)
        self.class_names = self.detector.class_names
        self.tracker = Tracker.from_config(cfg, frame_rate=fps)

        self.lines = [
            LineCounter(l["name"], *to_pixels([l["start"], l["end"]], width, height),
                        classes=l.get("classes"), labels=l.get("labels"), **(cfg.get("counting") or {}))
            for l in cfg.get("lines", []) or []
        ]
        self.zones = [
            ZoneCounter(z["name"], to_pixels(z["polygon"], width, height), classes=z.get("classes"),
                        max_objects=z.get("max_objects"), forbidden=z.get("forbidden", False),
                        min_inside_frames=round((z.get("min_inside_seconds") or 0) * fps))
            for z in cfg.get("zones", []) or []
        ]
        self.alerts = AlertManager.from_config(cfg, self.zones, fps)

        s = max(0.4, min(width, height) / 1080)  # scale drawings with resolution
        self.scale = s
        self.box_annotator = sv.BoxAnnotator(thickness=max(1, int(2 * s)))
        self.label_annotator = sv.LabelAnnotator(text_scale=0.5 * s, text_thickness=max(1, int(s)))
        self.trace_annotator = sv.TraceAnnotator(trace_length=40, thickness=max(1, int(2 * s)),
                                                 color_lookup=sv.ColorLookup.TRACK)
        def zone_ann(zone, color):
            return sv.PolygonZoneAnnotator(zone.zone, color=color, thickness=max(2, int(2 * s)),
                                           text_scale=0.6 * s, text_thickness=max(1, int(2 * s)),
                                           opacity=0.15)

        self.zone_annotators = [zone_ann(z, FORBIDDEN_COLOR if z.forbidden else ZONE_COLOR)
                                for z in self.zones]
        self.zone_alert_annotators = [zone_ann(z, SATURATED_COLOR) for z in self.zones]

        self.frame_idx = 0
        self.last_timings: dict[str, float] = {}
        self.track_ids: set[int] = set()
        self.track_classes: Counter = Counter()  # unique track IDs per class
        self.recent_alerts: list[dict] = []

    # ------------------------------------------------------------------ process
    def process(self, frame: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()
        detections = self.detector(frame)
        t1 = time.perf_counter()
        tracked = self.tracker(detections)
        t2 = time.perf_counter()

        if len(tracked):
            for tid, cid in zip(tracked.tracker_id, tracked.class_id):
                if int(tid) not in self.track_ids:
                    self.track_ids.add(int(tid))
                    self.track_classes[self.class_names[int(cid)]] += 1

        events: list[dict] = []
        for counter in (*self.lines, *self.zones):
            events.extend(counter.update(tracked, self.class_names, self.frame_idx))
        for e in events:
            e["time_s"] = round(self.frame_idx / self.fps, 2)
        alerts = self.alerts.check(self.frame_idx, events)

        self.recent_alerts = [a for a in self.recent_alerts
                              if self.frame_idx - a["frame"] < ALERT_DISPLAY_SECONDS * self.fps]
        self.recent_alerts.extend(alerts)

        annotated = self.annotate(frame, tracked)
        t3 = time.perf_counter()
        self.last_timings = {"detect_ms": (t1 - t0) * 1000, "track_ms": (t2 - t1) * 1000,
                             "count_annotate_ms": (t3 - t2) * 1000, "total_ms": (t3 - t0) * 1000}
        stats = self.stats(len(tracked))
        self.frame_idx += 1
        return FrameResult(annotated, events, alerts, stats)

    # ----------------------------------------------------------------- drawing
    def annotate(self, frame: np.ndarray, tracked: sv.Detections) -> np.ndarray:
        out = frame.copy()
        for z, ann, alert_ann in zip(self.zones, self.zone_annotators, self.zone_alert_annotators):
            out = (alert_ann if z.saturated else ann).annotate(out, label=f"{z.name}: {z.current_count}")
        if len(tracked):
            labels = [f"#{int(t)} {self.class_names[int(c)]}"
                      for t, c in zip(tracked.tracker_id, tracked.class_id)]
            out = self.trace_annotator.annotate(out, tracked)
            out = self.box_annotator.annotate(out, tracked)
            out = self.label_annotator.annotate(out, tracked, labels)
        for i, l in enumerate(self.lines):
            self._draw_line(out, l, LINE_COLORS[i % len(LINE_COLORS)])
        out = self._draw_text_box(out, self.panel_rows(len(tracked)), (0, 0), (0, 0, 0))
        if self.recent_alerts:
            rows = ["ALERT: " + a["message"] for a in self.recent_alerts[-3:]]
            h = self._row_h() * len(rows) + 12
            out = self._draw_text_box(out, rows, (0, self.height - h), (0, 0, 200))
        return out

    def _draw_line(self, frame, line: LineCounter, color) -> None:
        """Line with a dark outline; its counts are written above its top end, never over it."""
        th = max(3, int(5 * self.scale))
        cv2.line(frame, line.start, line.end, (0, 0, 0), th + 4, cv2.LINE_AA)
        cv2.line(frame, line.start, line.end, color, th, cv2.LINE_AA)
        text = f"{line.name}: {line.dir_in} {line.count(line.dir_in)} | {line.dir_out} {line.count(line.dir_out)}"
        ts, tt = 0.6 * self.scale, max(1, int(2 * self.scale))
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, ts, tt)
        x, y = min(line.start, line.end, key=lambda p: p[1])
        x0 = int(np.clip(x - w // 2, 6, max(6, frame.shape[1] - w - 6)))
        y0 = max(h + 8, y - 14)
        cv2.rectangle(frame, (x0 - 6, y0 - h - 6), (x0 + w + 6, y0 + 7), color, -1)
        cv2.putText(frame, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, ts, (0, 0, 0), tt, cv2.LINE_AA)

    def panel_rows(self, n_tracked: int) -> list[str]:
        fps = 1000 / self.last_timings["total_ms"] if self.last_timings.get("total_ms") else 0.0
        rows = [f"Model {self.detector.name} | {fps:.1f} FPS | objects tracked now: {n_tracked}"]
        for l in self.lines:
            rows.append(f"Line '{l.name}' crossings: {l.dir_in} {l.count(l.dir_in)}"
                        f" | {l.dir_out} {l.count(l.dir_out)}")
        for z in self.zones:
            tag = " [FORBIDDEN]" if z.forbidden else (f" [max {z.max_objects}]" if z.max_objects else "")
            rows.append(f"Zone '{z.name}'{tag}: inside now {z.current_count}"
                        f" | entered total {z.total_entries}")
        summary = self.alerts.summary()
        rows.append("Alerts: " + (", ".join(f"{k} {v}" for k, v in summary.items()) or "none"))
        return rows

    def _row_h(self) -> int:
        return int(30 * self.scale)

    def _draw_text_box(self, frame, rows, origin, bg) -> np.ndarray:
        ts = 0.65 * self.scale
        th = max(1, int(2 * self.scale))
        row_h = self._row_h()
        w = max(cv2.getTextSize(r, cv2.FONT_HERSHEY_SIMPLEX, ts, th)[0][0] for r in rows) + 20
        x0, y0 = origin
        x1 = min(frame.shape[1], x0 + w)
        y1 = min(frame.shape[0], y0 + row_h * len(rows) + 12)
        roi = frame[y0:y1, x0:x1]  # blend only the panel area (full-frame blend is slow)
        bg_img = np.empty_like(roi)
        bg_img[:] = bg
        frame[y0:y1, x0:x1] = cv2.addWeighted(bg_img, 0.6, roi, 0.4, 0)
        for i, r in enumerate(rows):
            cv2.putText(frame, r, (x0 + 10, y0 + row_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                        ts, (255, 255, 255), th, cv2.LINE_AA)
        return frame

    # ------------------------------------------------------------------- stats
    def stats(self, n_tracked: int = 0) -> dict:
        return {
            "frame": self.frame_idx,
            "time_s": round(self.frame_idx / self.fps, 2),
            "tracked_now": n_tracked,
            "unique_tracks": len(self.track_ids),
            "unique_tracks_by_class": dict(self.track_classes),
            "lines": {l.name: l.stats() for l in self.lines},
            "zones": {z.name: z.stats() for z in self.zones},
            "alerts": self.alerts.summary(),
            "timings_ms": {k: round(v, 1) for k, v in self.last_timings.items()},
        }

    def describe(self) -> list[str]:
        """Plain-English description of lines and zones (for logs / README / dashboard)."""
        out = []
        for l in self.lines:
            out.append(f"Line '{l.name}': counts {_class_names(l.classes, self.class_names)}"
                       f" crossing {l.dir_in} or {l.dir_out}")
        for z in self.zones:
            rule = "FORBIDDEN (intrusion alert on entry)" if z.forbidden else (
                f"saturation alert above {z.max_objects} objects" if z.max_objects else "count only")
            out.append(f"Zone '{z.name}': counts {_class_names(z.classes, self.class_names)}, {rule}")
        return out
