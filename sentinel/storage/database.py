"""SQLite storage for AI Sentinel: cameras, zones, workers, and the results of each run.

Uses only the standard library. A connection is opened per operation, so one Database object
can be shared between Streamlit sessions. Schema versions after the original layout are applied by
hand with sentinel/storage/migrate.py, never on opening; this module works with both layouts.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import time as unix_time

from sentinel.activity.monitor import ActivitySegment
from sentinel.vision.cameras import Camera
from sentinel.zones.engine import SecurityEvent
from sentinel.zones.presence import ZoneVisitRecord

RUN_RUNNING = "running"
RUN_FINISHED = "finished"
RUN_STOPPED = "stopped"
RUN_ERROR = "error"
LIVE_RUN_NAME = "Live"  # video_name of runs made by the background service

WORKER_NAME_MAX = 60
WORKER_CODE_MAX = 20


class WorkerError(ValueError):
    """A worker change that was refused; the message says what to do."""


@dataclass(frozen=True)
class Worker:
    id: int
    name: str
    code: str  # the worker ID shown to people (employee code)
    active: bool  # False = archived: history kept, hidden from assignment
    created_at: str | None  # None for workers added before these were recorded
    updated_at: str | None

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
-- The former shifts, assignments, station_hours and station_totals tables are no longer created.
-- Databases that have them keep them until migrate.py moves them to legacy_* tables.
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

    def publish_status(self, camera_id: int, state: str, message: str, fps: float, people: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO live_status VALUES (?, ?, ?, ?, ?, ?, ?)",
                # The last column held station status; it stays in the table and is now always empty.
                (camera_id, state, message, unix_time(), fps, people, "[]"),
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

    # ---------- workers ----------
    @staticmethod
    def _delete_missing(conn: sqlite3.Connection, table: str, kept_ids: list[int]) -> None:
        for row in conn.execute(f"SELECT id FROM {table}").fetchall():
            if row["id"] not in kept_ids:
                conn.execute(f"DELETE FROM {table} WHERE id = ?", (row["id"],))

    def load_workers(self) -> list[dict]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute("SELECT id, name, code FROM workers ORDER BY name")]

    # One worker at a time. These need the v2 layout (see schema_version); a refused change raises
    # WorkerError with a message for the operator.
    def schema_version(self) -> int:
        with self._connect() as conn:
            return conn.execute("PRAGMA user_version").fetchone()[0]

    def list_workers(self, include_archived: bool = False) -> list[Worker]:
        query = "SELECT id, name, code, active, created_at, updated_at FROM workers"
        if not include_archived:
            query += " WHERE active = 1"
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY name COLLATE NOCASE").fetchall()
        return [_worker(row) for row in rows]

    def get_worker(self, worker_id: int) -> Worker | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, code, active, created_at, updated_at FROM workers WHERE id = ?", (worker_id,)
            ).fetchone()
        return _worker(row) if row else None

    def add_worker(self, name: str, code: str) -> int:
        name, code = _clean_worker(name, code)
        with self._connect() as conn:
            _check_unique(conn, name, code, worker_id=None)
            try:
                return conn.execute("INSERT INTO workers (name, code) VALUES (?, ?)", (name, code)).lastrowid
            except sqlite3.IntegrityError as exc:
                raise WorkerError(_integrity_message(exc)) from exc

    def update_worker(self, worker_id: int, name: str, code: str) -> None:
        name, code = _clean_worker(name, code)
        with self._connect() as conn:
            _require_worker(conn, worker_id)
            _check_unique(conn, name, code, worker_id)
            try:
                conn.execute(
                    "UPDATE workers SET name = ?, code = ? WHERE id = ? AND (name IS NOT ? OR code IS NOT ?)",
                    (name, code, worker_id, name, code),
                )
            except sqlite3.IntegrityError as exc:
                raise WorkerError(_integrity_message(exc)) from exc

    def set_worker_active(self, worker_id: int, active: bool) -> None:
        """Archive (False) or restore (True). Nothing else about the worker changes."""
        with self._connect() as conn:
            _require_worker(conn, worker_id)
            conn.execute("UPDATE workers SET active = ? WHERE id = ? AND active <> ?", (int(active), worker_id, int(active)))

    def delete_worker(self, worker_id: int) -> None:
        """Remove the worker. Nothing refers to workers yet (old crew assignments are in
        legacy_assignments, without links), so no other data changes."""
        with self._connect() as conn:
            _require_worker(conn, worker_id)
            conn.execute("DELETE FROM workers WHERE id = ?", (worker_id,))

    def save_workers(self, workers: list[dict]) -> None:
        """Replace the worker list. Rows with an id are updated; missing workers are deleted."""
        with self._connect() as conn:
            self._delete_missing(conn, "workers", [w["id"] for w in workers if w["id"]])
            # Free changed codes first, so two workers can swap codes even where codes are unique.
            current = {row["id"]: row["code"] for row in conn.execute("SELECT id, code FROM workers")}
            for worker in workers:
                if worker["id"] and current.get(worker["id"]) != worker["code"].strip():
                    conn.execute("UPDATE workers SET code = ? WHERE id = ?", (f"~pending~{worker['id']}", worker["id"]))
            for worker in workers:
                values = (worker["name"].strip(), worker["code"].strip())
                if worker["id"]:
                    conn.execute("UPDATE workers SET name = ?, code = ? WHERE id = ?", (*values, worker["id"]))
                else:
                    conn.execute("INSERT INTO workers (name, code) VALUES (?, ?)", values)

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


# ---------- worker helpers ----------
def _worker(row: sqlite3.Row) -> Worker:
    return Worker(row["id"], row["name"], row["code"], bool(row["active"]), row["created_at"], row["updated_at"])


def _clean_worker(name: str, code: str) -> tuple[str, str]:
    name, code = " ".join((name or "").split()), (code or "").strip()
    if not name:
        raise WorkerError("Enter the worker's name.")
    if not code:
        raise WorkerError("Enter the worker ID (employee code).")
    if len(name) > WORKER_NAME_MAX:
        raise WorkerError(f"The name is too long: at most {WORKER_NAME_MAX} characters.")
    if len(code) > WORKER_CODE_MAX:
        raise WorkerError(f"The worker ID is too long: at most {WORKER_CODE_MAX} characters.")
    return name, code


def _require_worker(conn: sqlite3.Connection, worker_id: int) -> None:
    if not conn.execute("SELECT 1 FROM workers WHERE id = ?", (worker_id,)).fetchone():
        raise WorkerError("This worker no longer exists. It may have been deleted in another window; reload the page.")


def _check_unique(conn: sqlite3.Connection, name: str, code: str, worker_id: int | None) -> None:
    """Friendly messages before the database constraints would refuse (archived workers count too)."""
    others = "SELECT name, code, active FROM workers WHERE id IS NOT ? AND lower({0}) = lower(?)"
    row = conn.execute(others.format("name"), (worker_id, name)).fetchone()
    if row:
        raise WorkerError(f"There is already a worker named {row['name']}{'' if row['active'] else ' (archived)'}. "
                          "Add an initial or a number to tell them apart.")
    row = conn.execute(others.format("trim(code)"), (worker_id, code)).fetchone()
    if row:
        raise WorkerError(f"Worker ID {code} already belongs to {row['name']}{'' if row['active'] else ' (archived)'}. "
                          "Each worker needs a different ID.")


def _integrity_message(exc: sqlite3.IntegrityError) -> str:
    text = str(exc)
    if "workers.code" in text:
        return "That worker ID is already in use. Each worker needs a different ID."
    if "workers.name" in text:
        return "There is already a worker with that name."
    if "employee code" in text:
        return "Enter the worker ID (employee code)."
    return f"The database refused the change: {text}"
