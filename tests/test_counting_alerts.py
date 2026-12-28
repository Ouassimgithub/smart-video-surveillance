"""Counting and alert rules on synthetic trajectories (no model, no video)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.alerts import AlertManager  # noqa: E402
from src.config import to_pixels  # noqa: E402
from src.counter import LineCounter, ZoneCounter  # noqa: E402

NAMES = {0: "person", 2: "car"}
SQUARE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])


def dets(*objs):
    """objs: (track id, class id, foot x, foot y)"""
    if not objs:
        return sv.Detections.empty()
    a = np.array(objs, float)
    return sv.Detections(xyxy=np.column_stack([a[:, 2] - 10, a[:, 3] - 40, a[:, 2] + 10, a[:, 3]]),
                         class_id=a[:, 1].astype(int), tracker_id=a[:, 0].astype(int))


def cross(xs, cls=0, **kw):
    line = LineCounter("l", np.array([100, 0]), np.array([100, 200]), **kw)
    for f, x in enumerate(xs):
        line.update(dets((1, cls, x, 100)), NAMES, f)
    return line.count("left->right"), line.count("right->left")


def test_simple_crossings_and_direction():
    assert cross(range(50, 150, 5)) == (1, 0)
    assert cross(range(150, 50, -5)) == (0, 1)


def test_jitter_on_the_line_is_counted_once():
    jitter = [98, 103, 97, 104, 99, 102, 98, 103]
    assert cross([60, 70, 80, 90] + jitter + [110, 120, 130, 140, 150, 160]) == (1, 0)


def test_touching_the_line_and_going_back_is_not_a_crossing():
    assert cross([60, 80, 95, 102, 101, 95, 80, 60, 50, 40]) == (0, 0)


def test_real_return_trip_counts_both_ways():
    assert cross(list(range(50, 160, 5)) + list(range(160, 50, -5))) == (1, 1)


def test_line_class_filter():
    assert cross(range(50, 150, 5), cls=2, classes=[0]) == (0, 0)
    assert cross(range(50, 150, 5), cls=2) == (1, 0)


def test_zone_counts_an_object_once_and_filters_classes():
    z = ZoneCounter("z", SQUARE, classes=[0])
    for f, x in enumerate([50, 150, 50]):  # in, out, in again
        z.update(dets((1, 0, x, 50), (2, 2, 50, 50)), NAMES, f)
    assert (z.total_entries, z.current_count) == (1, 1)


def test_saturation_needs_duration_then_cooldown():
    z = ZoneCounter("z", SQUARE, max_objects=1)
    m = AlertManager([z], fps=10, cooldown_seconds=3, saturation_min_seconds=1)
    frames = []
    for f in range(60):
        z.update(dets((1, 0, 40, 50), (2, 0, 60, 50)), NAMES, f)
        frames += [a["frame"] for a in m.check(f, [])]
    assert frames == [9, 39]


@pytest.mark.parametrize("cls,expected", [(0, 1), (2, 0)])
def test_intrusion_only_for_zone_classes(cls, expected):
    z = ZoneCounter("z", SQUARE, classes=[0], forbidden=True)
    m = AlertManager([z], fps=10)
    n = sum(len(m.check(f, z.update(dets((1, cls, 50, 50)), NAMES, f))) for f in range(5))
    assert n == expected


def test_direction_labels_can_be_renamed():
    line = LineCounter("l", np.array([100, 0]), np.array([100, 200]), labels={"right->left": "to gate"})
    for f, x in enumerate(range(150, 50, -5)):
        line.update(dets((1, 0, x, 100)), NAMES, f)
    assert (line.count("to gate"), line.count("left->right")) == (1, 0)


def test_short_stay_in_zone_is_not_an_entry():
    z = ZoneCounter("z", SQUARE, forbidden=True, min_inside_frames=5)
    path = [50] * 4 + [150] + [50] * 5  # 4 frames inside, out, then 5 frames inside
    entries = [f for f, x in enumerate(path) if z.update(dets((1, 0, x, 50)), NAMES, f)]
    assert entries == [9]


def test_line_below_the_frame_counts_feet_cut_by_the_border():
    start, end = to_pixels([[0.3, 0.6], [0.7, 1.25]], 1000, 1000)
    line = LineCounter("l", start, end)
    for f, x in enumerate(range(900, 100, -20)):  # feet stuck on the bottom border
        line.update(dets((1, 0, x, 1000)), NAMES, f)
    assert line.total == 1
