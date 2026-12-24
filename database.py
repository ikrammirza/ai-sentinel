"""SQLite storage for AI Sentinel: cameras, their zones, and the results of each run.

Uses only the standard library. A connection is opened per operation, so one Database object
can be shared between Streamlit sessions.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from activity import ActivitySegment
from event_engine import SecurityEvent, ZoneVisitRecord

RUN_RUNNING = "running"
RUN_FINISHED = "finished"
RUN_STOPPED = "stopped"
RUN_ERROR = "error"

# visits and events keep their own copy of the zone name and type, so history stays correct
# after a zone is renamed or deleted. Times ending in _s are video seconds.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE
);
CREATE TABLE IF NOT EXISTS zones (
    camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    name TEXT NOT NULL,
    zone_type TEXT NOT NULL,
    polygon TEXT NOT NULL,
    color TEXT NOT NULL,
    loiter_s REAL NOT NULL,
    inactive_s REAL NOT NULL DEFAULT 0,
    unattended_s REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (camera_id, position)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    video_name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    status TEXT NOT NULL,
    processed_until_s REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS visits (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    visit_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    zone_name TEXT NOT NULL,
    zone_type TEXT NOT NULL,
    entry_s REAL NOT NULL,
    exit_s REAL,
    end_reason TEXT,
    PRIMARY KEY (run_id, visit_no)
);
CREATE TABLE IF NOT EXISTS events (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    zone_name TEXT NOT NULL,
    timestamp_s REAL NOT NULL,
    description TEXT NOT NULL,
    snapshot_path TEXT,
    PRIMARY KEY (run_id, event_id)
);
CREATE TABLE IF NOT EXISTS activities (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    segment_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    activity TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    inactive_s REAL NOT NULL,
    PRIMARY KEY (run_id, segment_no)
);
"""


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            # Databases created before activity rules existed lack these columns.
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(zones)")}
            for column in ("inactive_s", "unattended_s"):
                if column not in existing:
                    conn.execute(f"ALTER TABLE zones ADD COLUMN {column} REAL NOT NULL DEFAULT 0")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Commit on success, roll back on error, and always close."""
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _camera_id(conn: sqlite3.Connection, name: str) -> int:
        name = name.strip()
        if not name:
            raise ValueError("The camera needs a name.")
        conn.execute("INSERT OR IGNORE INTO cameras (name) VALUES (?)", (name,))
        return conn.execute("SELECT id FROM cameras WHERE name = ?", (name,)).fetchone()["id"]

    # ---------- zones ----------
    def cameras_with_zones(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM cameras WHERE id IN (SELECT camera_id FROM zones) ORDER BY name"
            ).fetchall()
        return [row["name"] for row in rows]

    def save_zones(self, camera: str, zones: list[dict]) -> None:
        """Replace the camera's saved zones (dicts as returned by load_zones)."""
        with self._connect() as conn:
            camera_id = self._camera_id(conn, camera)
            conn.execute("DELETE FROM zones WHERE camera_id = ?", (camera_id,))
            conn.executemany(
                "INSERT INTO zones (camera_id, position, name, zone_type, polygon, color, loiter_s, "
                "inactive_s, unattended_s) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        camera_id,
                        i,
                        z["name"].strip(),
                        z["type"],
                        json.dumps(z["points"]),
                        z["color"],
                        z["loiter_s"],
                        z["inactive_s"],
                        z["unattended_s"],
                    )
                    for i, z in enumerate(zones)
                ],
            )

    def load_zones(self, camera: str) -> list[dict]:
        """Return the camera's saved zones, or [] when it has none."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT z.* FROM zones z JOIN cameras c ON c.id = z.camera_id "
                "WHERE c.name = ? ORDER BY z.position",
                (camera.strip(),),
            ).fetchall()
        return [
            {
                "name": row["name"],
                "type": row["zone_type"],
                "points": [tuple(point) for point in json.loads(row["polygon"])],
                "color": row["color"],
                "loiter_s": row["loiter_s"],
                "inactive_s": row["inactive_s"],
                "unattended_s": row["unattended_s"],
            }
            for row in rows
        ]

    # ---------- runs ----------
    def start_run(self, camera: str, video_name: str) -> int:
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO runs (camera_id, video_name, started_at, status) VALUES (?, ?, ?, ?)",
                (self._camera_id(conn, camera), video_name, started_at, RUN_RUNNING),
            )
            return cursor.lastrowid

    def save_run(
        self,
        run_id: int,
        status: str,
        processed_until_s: float,
        visits: list[ZoneVisitRecord],
        events: list[SecurityEvent],
        activities: list[ActivitySegment] | None = None,
    ) -> None:
        """Store the run's current results. Safe to call repeatedly while it is running."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, processed_until_s = ? WHERE id = ?",
                (status, processed_until_s, run_id),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO visits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (run_id, v.visit_no, v.track_id, v.zone_name, v.zone_type, v.entry_s, v.exit_s, v.end_reason)
                    for v in visits
                ],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (run_id, e.event_id, e.event_type, e.track_id, e.zone_name, e.timestamp_s, e.description, e.snapshot_path)
                    for e in events
                ],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO activities VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (run_id, a.segment_no, a.track_id, a.activity, a.start_s, a.end_s, a.inactive_s)
                    for a in activities or []
                ],
            )
