"""SQLite event log: runs, counting events and alerts."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    source      TEXT,
    model       TEXT,
    device      TEXT,
    width       INTEGER,
    height      INTEGER,
    video_fps   REAL,
    frames      INTEGER,
    mean_fps    REAL,
    config_json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    created_at  TEXT NOT NULL,     -- wall-clock time of logging
    frame       INTEGER NOT NULL,
    time_s      REAL NOT NULL,     -- position in the video (seconds)
    type        TEXT NOT NULL,     -- line_cross | zone_enter
    source      TEXT NOT NULL,     -- line or zone name
    direction   TEXT,              -- line crossings only (e.g. left->right)
    tracker_id  INTEGER,
    class_name  TEXT
);
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    created_at  TEXT NOT NULL,
    frame       INTEGER NOT NULL,
    time_s      REAL NOT NULL,
    type        TEXT NOT NULL,     -- zone_saturated | intrusion
    zone        TEXT NOT NULL,
    tracker_id  INTEGER,
    class_name  TEXT,
    count       INTEGER,
    threshold   INTEGER,
    message     TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_alerts_run ON alerts(run_id);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class EventDB:
    """Small wrapper around sqlite3. Writes are buffered and committed every ``commit_every`` frames."""

    def __init__(self, path: str | Path, commit_every: int = 25):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # timeout: wait for another writer (e.g. a second dashboard tab) instead of failing;
        # WAL: readers (dashboard) never block the writer and vice versa.
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.commit_every = commit_every
        self._pending = 0
        self.run_id: int | None = None

    def start_run(self, source: str, model: str, device: str, width: int, height: int,
                  video_fps: float, config: dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (started_at, source, model, device, width, height, video_fps, config_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), source, model, device, width, height, video_fps, json.dumps(config)),
        )
        self.conn.commit()
        self.run_id = cur.lastrowid
        return self.run_id

    def log(self, events: list[dict], alerts: list[dict]) -> None:
        now = _now()
        if events:
            self.conn.executemany(
                "INSERT INTO events (run_id, created_at, frame, time_s, type, source, direction,"
                " tracker_id, class_name) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(self.run_id, now, e["frame"], e["time_s"], e["type"], e["source"],
                  e.get("direction"), e.get("tracker_id"), e.get("class_name")) for e in events],
            )
        if alerts:
            self.conn.executemany(
                "INSERT INTO alerts (run_id, created_at, frame, time_s, type, zone, tracker_id,"
                " class_name, count, threshold, message) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(self.run_id, now, a["frame"], a["time_s"], a["type"], a["zone"], a.get("tracker_id"),
                  a.get("class_name"), a.get("count"), a.get("threshold"), a.get("message"))
                 for a in alerts],
            )
        self._pending += 1
        if alerts or self._pending >= self.commit_every:
            self.conn.commit()
            self._pending = 0

    def end_run(self, frames: int, mean_fps: float) -> None:
        self.conn.execute("UPDATE runs SET ended_at = ?, frames = ?, mean_fps = ? WHERE id = ?",
                          (_now(), frames, mean_fps, self.run_id))
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


# ---- read helpers (dashboard) -------------------------------------------------

def read_table(path: str | Path, table: str, run_id: int | None = None):
    """Return a pandas DataFrame of ``runs``, ``events`` or ``alerts``."""
    import pandas as pd

    if table not in {"runs", "events", "alerts"}:
        raise ValueError(table)
    with sqlite3.connect(path) as conn:
        if run_id is None or table == "runs":
            return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY id", conn)
        return pd.read_sql_query(f"SELECT * FROM {table} WHERE run_id = ? ORDER BY id",
                                 conn, params=(run_id,))
