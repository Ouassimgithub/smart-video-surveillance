"""Counting by virtual line (in/out crossings) and by polygon zone (occupancy, entries)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import supervision as sv


class LineCounter:
    """Counts tracked objects crossing a virtual line, per direction and per class.

    Direction convention (supervision): walking along the line from ``start``
    to ``end``, objects crossing from the right side to the left are "in",
    the opposite are "out".
    """

    def __init__(self, name: str, start: np.ndarray, end: np.ndarray):
        self.name = name
        self.start = tuple(int(v) for v in start)
        self.end = tuple(int(v) for v in end)
        # Bottom-center anchor (feet / wheels): an object is counted when its ground
        # point crosses the line, robust to partial occlusion of the box.
        self.zone = sv.LineZone(start=sv.Point(*self.start), end=sv.Point(*self.end),
                                triggering_anchors=(sv.Position.BOTTOM_CENTER,))
        self.in_by_class: Counter = Counter()
        self.out_by_class: Counter = Counter()

    @property
    def in_count(self) -> int:
        return sum(self.in_by_class.values())

    @property
    def out_count(self) -> int:
        return sum(self.out_by_class.values())

    def update(self, detections: sv.Detections, class_names: dict, frame_idx: int) -> list[dict]:
        if len(detections) == 0:
            # still call trigger so absent tracks are aged out correctly
            self.zone.trigger(detections)
            return []
        crossed_in, crossed_out = self.zone.trigger(detections)
        events = []
        for mask, direction, counter in ((crossed_in, "in", self.in_by_class),
                                         (crossed_out, "out", self.out_by_class)):
            for i in np.flatnonzero(mask):
                cls = class_names[int(detections.class_id[i])]
                counter[cls] += 1
                events.append({
                    "frame": frame_idx, "type": f"line_{direction}", "source": self.name,
                    "tracker_id": int(detections.tracker_id[i]), "class_name": cls,
                })
        return events

    def stats(self) -> dict:
        return {"in": self.in_count, "out": self.out_count,
                "in_by_class": dict(self.in_by_class), "out_by_class": dict(self.out_by_class)}


class ZoneCounter:
    """Tracks occupancy of a polygon zone and counts unique entries per class.

    An object is inside when its bottom-center (feet / wheels) is in the polygon.
    """

    def __init__(self, name: str, polygon: np.ndarray, max_objects: int | None = None,
                 forbidden: bool = False, forbidden_classes: list[int] | None = None):
        self.name = name
        self.polygon = np.asarray(polygon, dtype=int)
        self.zone = sv.PolygonZone(polygon=self.polygon,
                                   triggering_anchors=(sv.Position.BOTTOM_CENTER,))
        self.max_objects = max_objects
        self.forbidden = forbidden
        self.forbidden_classes = forbidden_classes or []
        self.inside_ids: set[int] = set()
        self.seen_ids: set[int] = set()
        self.entries_by_class: Counter = Counter()
        self.current_by_class: Counter = Counter()
        self.max_simultaneous = 0
        self.last_inside = sv.Detections.empty()

    @property
    def current_count(self) -> int:
        return len(self.inside_ids)

    @property
    def total_entries(self) -> int:
        return sum(self.entries_by_class.values())

    def update(self, detections: sv.Detections, class_names: dict, frame_idx: int) -> list[dict]:
        if len(detections) == 0:
            self.inside_ids, self.current_by_class = set(), Counter()
            self.last_inside = sv.Detections.empty()
            return []
        mask = self.zone.trigger(detections)
        inside = detections[mask]
        self.last_inside = inside
        ids_now = {int(t) for t in inside.tracker_id}
        self.current_by_class = Counter(class_names[int(c)] for c in inside.class_id)

        events = []
        for i, tid in enumerate(inside.tracker_id):
            tid = int(tid)
            # One entry per track ID: boxes flickering on the zone border would
            # otherwise generate many spurious enter events.
            if tid in self.seen_ids:
                continue
            cls = class_names[int(inside.class_id[i])]
            self.seen_ids.add(tid)
            self.entries_by_class[cls] += 1
            events.append({
                "frame": frame_idx, "type": "zone_enter", "source": self.name,
                "tracker_id": tid, "class_name": cls, "class_id": int(inside.class_id[i]),
            })
        self.inside_ids = ids_now
        self.max_simultaneous = max(self.max_simultaneous, len(ids_now))
        return events

    def stats(self) -> dict:
        return {"current": self.current_count, "total_entries": self.total_entries,
                "current_by_class": dict(self.current_by_class),
                "entries_by_class": dict(self.entries_by_class),
                "max_simultaneous": self.max_simultaneous,
                "max_objects": self.max_objects, "forbidden": self.forbidden}
