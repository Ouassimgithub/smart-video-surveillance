"""Counting by virtual line (crossings per direction) and by polygon zone (occupancy, entries).

Both use the bottom-center of each box (feet of a person, ground between the
wheels of a vehicle) as the object's position.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import supervision as sv


def filter_classes(detections: sv.Detections, classes: list[int] | None) -> sv.Detections:
    """Keep only the given COCO class ids (None or [] = keep everything)."""
    if not classes or len(detections) == 0:
        return detections
    return detections[np.isin(detections.class_id, classes)]


def line_direction_labels(start, end) -> tuple[str, str]:
    """Human-readable names of supervision's "in" / "out" directions for a line.

    supervision counts "in" when the object's anchor moves to the side where
    cross(end - start, p - start) < 0. In image coordinates (y pointing down)
    that side is along the normal n = (vy, -vx).
    """
    vx, vy = end[0] - start[0], end[1] - start[1]
    nx, ny = vy, -vx
    if abs(nx) >= abs(ny):
        return ("left->right", "right->left") if nx > 0 else ("right->left", "left->right")
    return ("top->bottom", "bottom->top") if ny > 0 else ("bottom->top", "top->bottom")


class LineCounter:
    """Counts tracked objects whose ground point crosses a virtual line, per direction and class.

    A crossing is confirmed only after the object stayed ``min_crossing_frames`` consecutive
    frames on the new side: boxes shake by a few pixels, so an object walking along or
    stopping on the line would otherwise be counted several times.

    ``labels`` optionally renames the directions, e.g. ``{"right->left": "to gate"}``.
    """

    def __init__(self, name: str, start: np.ndarray, end: np.ndarray,
                 classes: list[int] | None = None, min_crossing_frames: int = 5,
                 labels: dict[str, str] | None = None):
        self.name = name
        self.start = tuple(int(v) for v in start)
        self.end = tuple(int(v) for v in end)
        self.classes = classes or []
        self.zone = sv.LineZone(start=sv.Point(*self.start), end=sv.Point(*self.end),
                                triggering_anchors=(sv.Position.BOTTOM_CENTER,),
                                minimum_crossing_threshold=min_crossing_frames)
        self.dir_in, self.dir_out = ((labels or {}).get(d, d)
                                     for d in line_direction_labels(self.start, self.end))
        self.by_direction: dict[str, Counter] = {self.dir_in: Counter(), self.dir_out: Counter()}

    def count(self, direction: str) -> int:
        return sum(self.by_direction[direction].values())

    @property
    def total(self) -> int:
        return self.count(self.dir_in) + self.count(self.dir_out)

    def update(self, detections: sv.Detections, class_names: dict, frame_idx: int) -> list[dict]:
        detections = filter_classes(detections, self.classes)
        crossed_in, crossed_out = self.zone.trigger(detections)  # also called when empty
        events = []
        for mask, direction in ((crossed_in, self.dir_in), (crossed_out, self.dir_out)):
            for i in np.flatnonzero(mask):
                cls = class_names[int(detections.class_id[i])]
                self.by_direction[direction][cls] += 1
                events.append({
                    "frame": frame_idx, "type": "line_cross", "source": self.name,
                    "direction": direction, "tracker_id": int(detections.tracker_id[i]),
                    "class_name": cls,
                })
        return events

    def stats(self) -> dict:
        return {"total": self.total,
                **{d: self.count(d) for d in (self.dir_in, self.dir_out)},
                "by_class": {d: dict(c) for d, c in self.by_direction.items()}}


class ZoneCounter:
    """Occupancy of a polygon zone and unique entries per class.

    - ``current_count``: objects inside on the current frame.
    - ``total_entries``: number of different track IDs that entered since the start
      (an object leaving and coming back is counted once).
    - ``min_inside_frames``: consecutive frames inside before an entry is recorded
      (ignores objects that only touch the zone).
    """

    def __init__(self, name: str, polygon: np.ndarray, classes: list[int] | None = None,
                 max_objects: int | None = None, forbidden: bool = False,
                 min_inside_frames: int = 1):
        self.name = name
        self.polygon = np.asarray(polygon, dtype=int)
        self.classes = classes or []
        self.zone = sv.PolygonZone(polygon=self.polygon,
                                   triggering_anchors=(sv.Position.BOTTOM_CENTER,))
        self.max_objects = max_objects
        self.forbidden = forbidden
        self.min_inside_frames = max(1, min_inside_frames)
        self._streak: dict[int, int] = {}  # consecutive frames inside, per track ID
        self.inside_ids: set[int] = set()
        self.seen_ids: set[int] = set()
        self.entries_by_class: Counter = Counter()
        self.current_by_class: Counter = Counter()
        self.max_simultaneous = 0

    @property
    def current_count(self) -> int:
        return len(self.inside_ids)

    @property
    def total_entries(self) -> int:
        return sum(self.entries_by_class.values())

    @property
    def saturated(self) -> bool:
        return self.max_objects is not None and self.current_count > self.max_objects

    def update(self, detections: sv.Detections, class_names: dict, frame_idx: int) -> list[dict]:
        detections = filter_classes(detections, self.classes)
        if len(detections) == 0:
            self.inside_ids, self.current_by_class, self._streak = set(), Counter(), {}
            return []
        inside = detections[self.zone.trigger(detections)]
        self.inside_ids = {int(t) for t in inside.tracker_id}
        self._streak = {t: self._streak.get(t, 0) + 1 for t in self.inside_ids}
        self.current_by_class = Counter(class_names[int(c)] for c in inside.class_id)
        self.max_simultaneous = max(self.max_simultaneous, len(self.inside_ids))

        events = []
        for tid, cid in zip(inside.tracker_id, inside.class_id):
            tid = int(tid)
            # One entry per track ID: boxes flickering on the zone border would
            # otherwise generate many spurious enter events.
            if tid in self.seen_ids or self._streak[tid] < self.min_inside_frames:
                continue
            cls = class_names[int(cid)]
            self.seen_ids.add(tid)
            self.entries_by_class[cls] += 1
            events.append({"frame": frame_idx, "type": "zone_enter", "source": self.name,
                           "tracker_id": tid, "class_name": cls})
        return events

    def stats(self) -> dict:
        return {"inside_now": self.current_count, "entered_total": self.total_entries,
                "inside_by_class": dict(self.current_by_class),
                "entered_by_class": dict(self.entries_by_class),
                "max_simultaneous": self.max_simultaneous,
                "max_objects": self.max_objects, "forbidden": self.forbidden}
