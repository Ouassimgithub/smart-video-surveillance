"""Configurable alerts: saturated zone and intrusion in a forbidden zone."""
from __future__ import annotations

from src.counter import ZoneCounter


class AlertManager:
    """Turns zone state and zone events into alerts.

    - ``zone_saturated``: a zone with ``max_objects`` holds more objects than allowed
      continuously for at least ``saturation_min_seconds`` (ignores 1-frame flicker).
      Then at most one alert every ``cooldown_seconds`` per zone.
    - ``intrusion``: an object (of the zone's ``classes``) enters a ``forbidden`` zone.
      One alert per track ID (entries are already unique per ID).
    """

    def __init__(self, zones: list[ZoneCounter], fps: float, cooldown_seconds: float = 10.0,
                 saturation_min_seconds: float = 1.0):
        self.zones = {z.name: z for z in zones}
        self.fps = fps
        self.cooldown_frames = int(cooldown_seconds * fps)
        self.min_saturated_frames = max(1, int(saturation_min_seconds * fps))
        self._last_saturation_frame: dict[str, int] = {}
        self._saturated_frames: dict[str, int] = {}  # consecutive saturated frames
        self.history: list[dict] = []

    @classmethod
    def from_config(cls, cfg: dict, zones: list[ZoneCounter], fps: float) -> "AlertManager":
        a = cfg.get("alerts", {}) or {}
        return cls(zones, fps, cooldown_seconds=a.get("cooldown_seconds", 10),
                   saturation_min_seconds=a.get("saturation_min_seconds", 1.0))

    def check(self, frame_idx: int, events: list[dict]) -> list[dict]:
        alerts: list[dict] = []
        t = round(frame_idx / self.fps, 2)

        for z in self.zones.values():
            if not z.saturated:
                self._saturated_frames[z.name] = 0
                continue
            self._saturated_frames[z.name] = self._saturated_frames.get(z.name, 0) + 1
            if self._saturated_frames[z.name] < self.min_saturated_frames:
                continue
            last = self._last_saturation_frame.get(z.name)
            if last is None or frame_idx - last >= self.cooldown_frames:
                self._last_saturation_frame[z.name] = frame_idx
                alerts.append({
                    "frame": frame_idx, "time_s": t, "type": "zone_saturated", "zone": z.name,
                    "tracker_id": None, "class_name": None,
                    "count": z.current_count, "threshold": z.max_objects,
                    "message": f"Zone '{z.name}' saturated: {z.current_count} objects (max {z.max_objects})",
                })

        for e in events:
            if e["type"] != "zone_enter":
                continue
            z = self.zones.get(e["source"])
            if z is None or not z.forbidden:
                continue
            alerts.append({
                "frame": frame_idx, "time_s": t, "type": "intrusion", "zone": z.name,
                "tracker_id": e["tracker_id"], "class_name": e["class_name"],
                "count": z.current_count, "threshold": None,
                "message": f"Intrusion in '{z.name}': {e['class_name']} #{e['tracker_id']}",
            })

        self.history.extend(alerts)
        return alerts

    def summary(self) -> dict:
        out: dict[str, int] = {}
        for a in self.history:
            out[a["type"]] = out.get(a["type"], 0) + 1
        return out
