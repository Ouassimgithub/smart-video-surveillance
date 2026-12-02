"""Multi-object tracking with ByteTrack (Roboflow `trackers` package, successor of sv.ByteTrack)."""
from __future__ import annotations

import supervision as sv
from trackers import ByteTrackTracker


class Tracker:
    """ByteTrack wrapper: assigns a persistent ``tracker_id`` to detections.

    Detections not (yet) confirmed as a track (tracker_id == -1) are dropped,
    so downstream counting only sees stable identities.
    """

    def __init__(
        self,
        frame_rate: float = 30.0,
        lost_track_buffer: int = 30,
        track_activation_threshold: float = 0.5,
        high_conf_det_threshold: float = 0.5,
        minimum_consecutive_frames: int = 2,
        minimum_iou_threshold: float = 0.1,
    ):
        self.params = dict(
            frame_rate=frame_rate,
            lost_track_buffer=lost_track_buffer,
            track_activation_threshold=track_activation_threshold,
            high_conf_det_threshold=high_conf_det_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            minimum_iou_threshold=minimum_iou_threshold,
        )
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict, frame_rate: float) -> "Tracker":
        t = cfg.get("tracker", {}) or {}
        return cls(frame_rate=frame_rate, **t)

    def reset(self) -> None:
        self._tracker = ByteTrackTracker(**self.params)

    def __call__(self, detections: sv.Detections) -> sv.Detections:
        tracked = self._tracker.update(detections)
        if tracked.tracker_id is None or len(tracked) == 0:
            return sv.Detections.empty()
        return tracked[tracked.tracker_id != -1]
