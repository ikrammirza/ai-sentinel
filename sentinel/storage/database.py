"""SQLite storage for AI Sentinel: cameras, zones, workers, shifts, and the results of each run.

Uses only the standard library. A connection is opened per operation, so one Database object
can be shared between Streamlit sessions.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from time import time as unix_time

from sentinel.activity.monitor import ActivitySegment
from sentinel.vision.cameras import Camera
from sentinel.zones.engine import SecurityEvent
from sentinel.zones.presence import ZoneVisitRecord
from sentinel.workforce import Shift, StationHour, StationStatus

RUN_RUNNING = "running"
RUN_FINISHED = "finished"
RUN_STOPPED = "stopped"
RUN_ERROR = "error"
LIVE_RUN_NAME = "Live"  # video_name of runs made by the background service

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
    work_type TEXT NOT NULL DEFAULT 'machine',
    crew_size INTEGER NOT NULL DEFAULT 1,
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
CREATE TABLE IF NOT EXISTS workers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    code TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS shifts (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    breaks TEXT NOT NULL
);
-- A worker has one station per shift. Stations are found by camera and zone name.
CREATE TABLE IF NOT EXISTS assignments (
    shift_id INTEGER NOT NULL REFERENCES shifts(id) ON DELETE CASCADE,
    worker_id INTEGER NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    zone_name TEXT NOT NULL COLLATE NOCASE,
    PRIMARY KEY (shift_id, worker_id)
);
CREATE TABLE IF NOT EXISTS live_status (
    camera_id INTEGER PRIMARY KEY REFERENCES cameras(id) ON DELETE CASCADE,
    state TEXT NOT NULL,
    message TEXT NOT NULL,
    updated_at REAL NOT NULL,
    fps REAL NOT NULL,
    people INTEGER NOT NULL,
    stations TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS service (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    pid INTEGER NOT NULL,
    heartbeat REAL NOT NULL,
    stop_requested INTEGER NOT NULL
);
-- Live results per clock hour and shift, for the reports. shift_date is the day the shift began.
CREATE TABLE IF NOT EXISTS station_hours (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    zone_name TEXT NOT NULL,
    hour_start TEXT NOT NULL,
    shift_name TEXT NOT NULL,
    shift_date TEXT NOT NULL,
    work_type TEXT NOT NULL,
    crew_size INTEGER NOT NULL,
    active_s REAL NOT NULL,
    idle_s REAL NOT NULL,
    unclear_s REAL NOT NULL,
    away_s REAL NOT NULL,
    break_s REAL NOT NULL,
    expected_s REAL NOT NULL,
    PRIMARY KEY (run_id, zone_name, hour_start, shift_name)
);
CREATE INDEX IF NOT EXISTS station_hours_by_date ON station_hours (shift_date);
CREATE TABLE IF NOT EXISTS station_totals (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    zone_name TEXT NOT NULL,
    work_type TEXT NOT NULL,
    crew_size INTEGER NOT NULL,
    active_s REAL NOT NULL,
    idle_s REAL NOT NULL,
    unclear_s REAL NOT NULL,
    away_s REAL NOT NULL,
    break_s REAL NOT NULL,
    expected_s REAL NOT NULL,
    PRIMARY KEY (run_id, zone_name)
);
"""


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")  # pages can read while the service writes
            conn.executescript(_SCHEMA)
            # Columns that databases from earlier versions lack.
            for table, column, definition in (
                ("zones", "inactive_s", "REAL NOT NULL DEFAULT 0"),
                ("zones", "unattended_s", "REAL NOT NULL DEFAULT 0"),
                ("zones", "work_type", "TEXT NOT NULL DEFAULT 'machine'"),
                ("zones", "crew_size", "INTEGER NOT NULL DEFAULT 1"),
                ("runs", "recorded_at", "TEXT"),  # local clock time at the start of the video
                ("cameras", "source", "TEXT NOT NULL DEFAULT ''"),  # '' = no live connection
                ("cameras", "username", "TEXT NOT NULL DEFAULT ''"),
                ("cameras", "password", "BLOB NOT NULL DEFAULT x''"),  # encrypted, see cameras.py
                ("cameras", "enabled", "INTEGER NOT NULL DEFAULT 1"),
            ):
                if column not in {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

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

    # ---------- cameras ----------
    def load_cameras(self) -> list[Camera]:
        """Cameras with a live connection."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cameras WHERE source <> '' ORDER BY name").fetchall()
        return [
            Camera(r["id"], r["name"], r["source"], r["username"], bytes(r["password"]), bool(r["enabled"]))
            for r in rows
        ]

    def save_camera(self, camera: Camera) -> None:
        """Add (camera_id 0) or update a camera. Adding uses an existing entry of the same name, so
        zones that were drawn earlier are kept."""
        name = camera.name.strip()
        with self._connect() as conn:
            camera_id = camera.camera_id or self._camera_id(conn, name)
            conn.execute(
                "UPDATE cameras SET name = ?, source = ?, username = ?, password = ?, enabled = ? WHERE id = ?",
                (name, camera.source, camera.username, camera.password_encrypted, camera.enabled, camera_id),
            )

    def remove_connection(self, camera_id: int) -> None:
        """Forget the address and password. Zones, crews and history stay."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE cameras SET source = '', username = '', password = x'' WHERE id = ?", (camera_id,)
            )
            conn.execute("DELETE FROM live_status WHERE camera_id = ?", (camera_id,))

    # ---------- background service ----------
    def service_started(self, pid: int) -> None:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO service VALUES (1, ?, ?, 0)", (pid, unix_time()))
            conn.execute("DELETE FROM live_status")
            conn.execute(  # left over from a crash or power cut
                "UPDATE runs SET status = ? WHERE status = ? AND video_name = ?",
                (RUN_STOPPED, RUN_RUNNING, LIVE_RUN_NAME),
            )

    def service_heartbeat(self) -> bool:
        """Tell the pages that the service is alive. Returns True when it should stop."""
        with self._connect() as conn:
            conn.execute("UPDATE service SET heartbeat = ?", (unix_time(),))
            return bool(conn.execute("SELECT stop_requested FROM service").fetchone()["stop_requested"])

    def service_stopped(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM service")
            conn.execute("DELETE FROM live_status")

    def request_service_stop(self) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE service SET stop_requested = 1")

    def service_age_s(self) -> float | None:
        """Seconds since the service's last sign of life, or None when it is not running."""
        with self._connect() as conn:
            row = conn.execute("SELECT heartbeat FROM service").fetchone()
        return max(0.0, unix_time() - row["heartbeat"]) if row else None

    def publish_status(
        self, camera_id: int, state: str, message: str, fps: float, people: int, stations: list[StationStatus]
    ) -> None:
        rows = [
            {
                "name": s.zone.name,
                "status": s.label,
                "crew_size": s.zone.crew_size,
                "present": s.present,
                "active": s.active,
                "idle": s.idle,
                "unclear": s.unclear,
            }
            for s in stations
        ]
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO live_status VALUES (?, ?, ?, ?, ?, ?, ?)",
                (camera_id, state, message, unix_time(), fps, people, json.dumps(rows)),
            )

    def clear_status(self, camera_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM live_status WHERE camera_id = ?", (camera_id,))

    def load_status(self) -> dict[int, dict]:
        """camera_id -> newest status from the service."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM live_status").fetchall()
        return {
            row["camera_id"]: {**dict(row), "stations": json.loads(row["stations"])} for row in rows
        }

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
                "inactive_s, unattended_s, work_type, crew_size) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                        z["work_type"],
                        z["crew_size"],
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
                "work_type": row["work_type"],
                "crew_size": row["crew_size"],
            }
            for row in rows
        ]

    # ---------- workers, shifts and assignments ----------
    @staticmethod
    def _delete_missing(conn: sqlite3.Connection, table: str, kept_ids: list[int]) -> None:
        for row in conn.execute(f"SELECT id FROM {table}").fetchall():
            if row["id"] not in kept_ids:
                conn.execute(f"DELETE FROM {table} WHERE id = ?", (row["id"],))

    def load_workers(self) -> list[dict]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute("SELECT id, name, code FROM workers ORDER BY name")]

    def save_workers(self, workers: list[dict]) -> None:
        """Replace the worker list. Rows with an id are updated; missing workers are deleted
        together with their assignments."""
        with self._connect() as conn:
            self._delete_missing(conn, "workers", [w["id"] for w in workers if w["id"]])
            for worker in workers:
                values = (worker["name"].strip(), worker["code"].strip())
                if worker["id"]:
                    conn.execute("UPDATE workers SET name = ?, code = ? WHERE id = ?", (*values, worker["id"]))
                else:
                    conn.execute("INSERT INTO workers (name, code) VALUES (?, ?)", values)

    def load_shifts(self) -> list[Shift]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM shifts ORDER BY start_time, name").fetchall()
        return [
            Shift(
                row["id"],
                row["name"],
                time.fromisoformat(row["start_time"]),
                time.fromisoformat(row["end_time"]),
                tuple((time.fromisoformat(a), time.fromisoformat(b)) for a, b in json.loads(row["breaks"])),
            )
            for row in rows
        ]

    def save_shifts(self, shifts: list[Shift]) -> None:
        """Replace the shifts. shift_id 0 means new; missing shifts lose their assignments."""
        with self._connect() as conn:
            self._delete_missing(conn, "shifts", [s.shift_id for s in shifts if s.shift_id])
            for shift in shifts:
                breaks = json.dumps([[a.isoformat(), b.isoformat()] for a, b in shift.breaks])
                values = (shift.name.strip(), shift.start.isoformat(), shift.end.isoformat(), breaks)
                if shift.shift_id:
                    conn.execute(
                        "UPDATE shifts SET name = ?, start_time = ?, end_time = ?, breaks = ? WHERE id = ?",
                        (*values, shift.shift_id),
                    )
                else:
                    conn.execute(
                        "INSERT INTO shifts (name, start_time, end_time, breaks) VALUES (?, ?, ?, ?)", values
                    )

    def load_assignments(self, shift_id: int) -> list[dict]:
        """Dicts with worker_id, worker, camera and zone for one shift."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT a.worker_id, w.name AS worker, c.name AS camera, a.zone_name AS zone "
                "FROM assignments a JOIN workers w ON w.id = a.worker_id "
                "JOIN cameras c ON c.id = a.camera_id WHERE a.shift_id = ? ORDER BY w.name",
                (shift_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_crew(self, shift_id: int, camera: str, zone: str, worker_ids: list[int]) -> None:
        """Set the crew of one station. Workers assigned elsewhere in this shift are moved."""
        with self._connect() as conn:
            camera_id = self._camera_id(conn, camera)
            conn.execute(
                "DELETE FROM assignments WHERE shift_id = ? AND camera_id = ? AND zone_name = ?",
                (shift_id, camera_id, zone),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO assignments (shift_id, worker_id, camera_id, zone_name) VALUES (?, ?, ?, ?)",
                [(shift_id, worker_id, camera_id, zone) for worker_id in worker_ids],
            )

    # ---------- runs ----------
    def start_run(self, camera: str, video_name: str, recorded_at: datetime | None = None) -> int:
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO runs (camera_id, video_name, started_at, status, recorded_at) VALUES (?, ?, ?, ?, ?)",
                (
                    self._camera_id(conn, camera),
                    video_name,
                    started_at,
                    RUN_RUNNING,
                    recorded_at.isoformat() if recorded_at else None,
                ),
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
        stations: list[StationStatus] | None = None,
        hours: list[StationHour] | None = None,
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
            conn.executemany(
                "INSERT OR REPLACE INTO station_totals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        run_id,
                        s.zone.name,
                        s.zone.work_type,
                        s.zone.crew_size,
                        s.active_s,
                        s.idle_s,
                        s.unclear_s,
                        s.away_s,
                        s.break_s,
                        s.expected_s,
                    )
                    for s in stations or []
                ],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO station_hours VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        run_id,
                        h.status.zone.name,
                        h.hour_start.isoformat(),
                        h.shift_name,
                        h.shift_date.isoformat(),
                        h.status.zone.work_type,
                        h.status.zone.crew_size,
                        h.status.active_s,
                        h.status.idle_s,
                        h.status.unclear_s,
                        h.status.away_s,
                        h.status.break_s,
                        h.status.expected_s,
                    )
                    for h in hours or []
                ],
            )

    # ---------- reports ----------
    def load_station_hours(self, first: date, last: date) -> list[dict]:
        """Hourly station figures of all live cameras for shifts that began on first..last."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.name AS camera, h.zone_name AS station, h.shift_name AS shift, h.shift_date, "
                "h.hour_start, h.work_type, h.crew_size, h.active_s, h.idle_s, h.unclear_s, h.away_s, "
                "h.break_s, h.expected_s FROM station_hours h JOIN runs r ON r.id = h.run_id "
                "JOIN cameras c ON c.id = r.camera_id WHERE h.shift_date BETWEEN ? AND ? "
                "ORDER BY h.hour_start, c.name, h.zone_name",
                (first.isoformat(), last.isoformat()),
            ).fetchall()
        return [dict(row) for row in rows]

    def load_live_events(self, start: datetime, end: datetime) -> list[dict]:
        """Alerts of the live cameras in start..end, newest first, with their clock time."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.name AS camera, r.recorded_at, e.event_type, e.zone_name AS zone, e.timestamp_s, "
                "e.description, e.snapshot_path FROM events e JOIN runs r ON r.id = e.run_id "
                "JOIN cameras c ON c.id = r.camera_id "
                "WHERE r.video_name = ? AND r.recorded_at BETWEEN ? AND ?",
                # A live run ends at midnight, so it started at most one day before its alerts.
                (LIVE_RUN_NAME, (start - timedelta(days=1)).isoformat(), end.isoformat()),
            ).fetchall()
        events = []
        for row in rows:
            clock = datetime.fromisoformat(row["recorded_at"]) + timedelta(seconds=row["timestamp_s"])
            if start <= clock <= end:
                events.append({**dict(row), "clock": clock})
        return sorted(events, key=lambda event: event["clock"], reverse=True)
