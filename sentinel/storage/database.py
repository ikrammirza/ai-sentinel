"""SQLite storage for AI Sentinel: cameras, zones, workers, and the results of each run.

Uses only the standard library. A connection is opened per operation, so one Database object
can be shared between Streamlit sessions.

Schema versions: a brand-new database file is created directly at the latest version. An existing
database is never migrated on opening; that is done by hand with sentinel/storage/migrate.py, which
backs it up first. The worker methods need version 2, the zone methods version 3, the
monitoring session methods version 4, the identity methods version 5, the work region and
behaviour methods version 6, and objects and object interactions version 7.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import time as unix_time

from sentinel import config
from sentinel.activity.monitor import ActivitySegment
from sentinel.storage import migrate
from sentinel.vision.cameras import Camera
from sentinel.zones.engine import SecurityEvent
from sentinel.zones.geometry import ZoneConfigError, validate_polygon
from sentinel.zones.presence import ZoneVisitRecord

RUN_RUNNING = "running"
RUN_FINISHED = "finished"
RUN_STOPPED = "stopped"
RUN_ERROR = "error"

WORKER_NAME_MAX = 60
WORKER_CODE_MAX = 20


class WorkerError(ValueError):
    """A worker change that was refused; the message says what to do."""


class ZoneError(ValueError):
    """A zone change that was refused; the message says what to do."""


class SessionError(ValueError):
    """A monitoring session change that was refused; the message says what to do."""


# Monitoring sessions (version 4). A video session waits as QUEUED until the runner takes it; a live
# session starts RUNNING. FINISHED, STOPPED, INTERRUPTED and FAILED are final.
SESSION_LIVE = "live"
SESSION_VIDEO = "video"
SESSION_QUEUED = "queued"
SESSION_RUNNING = "running"
SESSION_PAUSED = "paused"
SESSION_FINISHED = "finished"  # the whole video was processed
SESSION_STOPPED = "stopped"  # stopped by the operator, or a live connection period that ended
SESSION_INTERRUPTED = "interrupted"  # the runner stopped while the session was open
SESSION_FAILED = "failed"
SESSION_OPEN = (SESSION_QUEUED, SESSION_RUNNING, SESSION_PAUSED)
SESSION_FINAL = (SESSION_FINISHED, SESSION_STOPPED, SESSION_INTERRUPTED, SESSION_FAILED)
REQUEST_PAUSE, REQUEST_RESUME, REQUEST_STOP = "pause", "resume", "stop"
ENTRY_CROSSED, ENTRY_FIRST_SEEN_INSIDE = "crossed", "first_seen_inside"


@dataclass(frozen=True)
class MonitoringSession:
    id: int
    camera_id: int
    camera_name: str
    kind: str  # SESSION_LIVE or SESSION_VIDEO
    source_label: str  # the camera name, or the uploaded file's name
    video_path: str | None
    frame_step: int  # analyse every Nth frame of a video
    created_at: str  # UTC
    started_at: str | None  # local wall-clock time of session second 0, when known
    wall_clock_known: bool  # False: a video without "Recorded at"; show video time instead
    status: str
    requested_state: str | None  # a command waiting for the runner
    processed_until_s: float
    duration_s: float | None  # video length; None for live sessions
    fps: float | None
    frame_w: int | None
    frame_h: int | None
    people: int  # people in view at the last update
    analysis_fps: float
    updated_at: str | None  # UTC time of the runner's last update
    error: str | None
    ended_at: str | None  # UTC


@dataclass(frozen=True)
class SessionZone:
    """A zone as it was when its session started."""

    id: int  # session_zones.id: what zone visits refer to
    zone_id: int | None  # the live zone; None after it was deleted
    position: int
    name: str
    points: list[tuple[float, float]]
    color: str
    work_profile: str
    worker_ids: tuple[int, ...]


@dataclass(frozen=True)
class IdentityLink:
    """Track track_id of a session is this worker (None: not a worker) from from_s until to_s."""

    id: int
    session_id: int
    track_id: int
    worker_id: int | None
    worker_name: str | None
    worker_code: str | None
    from_s: float
    to_s: float | None  # None: until the track ends
    source: str  # manual, handover or reid
    status: str  # confirmed, suggested or rejected
    created_at: str  # UTC
    superseded_at: str | None  # set when a later correction replaced this link
    note: str | None

    @property
    def current(self) -> bool:
        return self.superseded_at is None

    def covers(self, t: float) -> bool:
        return self.from_s <= t and (self.to_s is None or t < self.to_s)

    @property
    def label(self) -> str:
        """Text for the picture: ASCII only, because the video font has no other letters."""
        if self.worker_id is None:
            return "Not a worker"
        name, code = self.worker_name or "", self.worker_code or ""
        if name.isascii() and code.isascii():
            return f"{name} ({code})"
        return code if code.isascii() else f"Worker {self.worker_id}"


@dataclass(frozen=True)
class TrackRecord:
    track_id: int
    first_s: float
    last_s: float


@dataclass(frozen=True)
class SegmentRecord:
    """A period of one track: visible (state ''), a posture, or a movement state."""

    seg_no: int  # numbered per session and kind; a record saved again with its number replaces the old one
    track_id: int
    state: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class WorkRegionRecord:
    """A work region of a zone (version 6): a machine panel, bench or keyboard in the picture."""

    id: int
    zone_id: int
    position: int
    name: str
    kind: str  # a key of config.WORK_REGION_KINDS
    points: list[tuple[float, float]]


@dataclass(frozen=True)
class SessionWorkRegion:
    """A work region as it was when its session started."""

    id: int
    session_zone_id: int
    region_id: int | None  # the live region; None after it was deleted
    position: int
    name: str
    kind: str
    points: list[tuple[float, float]]


@dataclass(frozen=True)
class ObjectRecord:
    """An object found in a session's pictures (see objects/scene.py)."""

    object_no: int
    label: str
    category: str
    box: list[float]  # normalized x1, y1, x2, y2
    first_s: float
    last_s: float
    sightings: int
    confidence: float


@dataclass(frozen=True)
class InteractionRecord:
    """An interaction of one track with an object (see objects/interactions.py)."""

    seg_no: int
    track_id: int
    object_no: int | None
    label: str
    category: str
    kind: str
    description: str
    start_s: float
    end_s: float
    evidence: float


@dataclass(frozen=True)
class BehaviourRecord:
    """A behaviour period of one track (see behaviour/monitor.py)."""

    seg_no: int
    track_id: int
    behaviour: str
    start_s: float
    end_s: float
    evidence: float
    detail: dict


@dataclass(frozen=True)
class Zone:
    id: int
    camera_id: int
    position: int  # display order within the camera
    name: str
    points: list[tuple[float, float]]  # normalized (x, y), 0..1 from the top-left corner
    color: str  # #RRGGBB
    work_profile: str  # a key of config.WORK_PROFILES
    worker_ids: tuple[int, ...]  # assigned workers


@dataclass(frozen=True)
class Worker:
    id: int
    name: str
    code: str  # the worker ID shown to people (employee code)
    active: bool  # False = archived: history kept, hidden from assignment
    created_at: str | None  # None for workers added before these were recorded
    updated_at: str | None

# The original (version 1) layout of the tables that are still created for a brand-new file; the
# migrations in migrate.py then bring it to the latest version. Times ending in _s are video seconds.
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
-- The former shifts, assignments, station_hours and station_totals tables, and since version 4 runs,
-- visits, events and activities, are no longer created. Databases that have them keep them until
-- migrate.py moves them to legacy_* tables; monitoring results go to the version 4 session tables.
"""


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        brand_new = not self.path.exists() or self.path.stat().st_size == 0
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
                existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                if existing and column not in existing:  # no columns: the table is not there (runs at v4)
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        if brand_new:
            self._bring_new_database_up_to_date()

    def _bring_new_database_up_to_date(self) -> None:
        """Apply the migrations to a database created just now (it holds no data, so no backup)."""
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row  # what the migration functions expect
        try:
            if migrate.version(conn) == migrate.V1:
                try:
                    migrate.upgrade(conn)
                except (migrate.MigrationError, sqlite3.Error):
                    if migrate.version(conn) != migrate.LATEST:  # not another process creating it at the same time
                        raise
        finally:
            conn.close()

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

    def set_camera_enabled(self, camera_id: int, enabled: bool) -> None:
        """Start (True) or stop (False) live monitoring of a camera; the runner follows within seconds."""
        with self._connect() as conn:
            conn.execute("UPDATE cameras SET enabled = ? WHERE id = ?", (int(enabled), camera_id))

    def remove_connection(self, camera_id: int) -> None:
        """Forget the address and password. Zones, crews and history stay."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE cameras SET source = '', username = '', password = x'' WHERE id = ?", (camera_id,)
            )
            conn.execute("DELETE FROM live_status WHERE camera_id = ?", (camera_id,))

    def all_cameras(self) -> list[Camera]:
        """Every camera, including those used only for uploaded videos (no address)."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cameras ORDER BY name COLLATE NOCASE").fetchall()
        return [
            Camera(r["id"], r["name"], r["source"], r["username"], bytes(r["password"]), bool(r["enabled"]))
            for r in rows
        ]

    # ---------- background service ----------
    def service_started(self, pid: int) -> None:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO service VALUES (1, ?, ?, 0)", (pid, unix_time()))
            conn.execute("DELETE FROM live_status")
            # Sessions left open by a crash or power cut: see interrupt_open_sessions.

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

    # ---------- zones by id (version 3) ----------
    def list_zones(self, camera_id: int) -> list[Zone]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM zones WHERE camera_id = ? ORDER BY position, id", (camera_id,)
            ).fetchall()
            return [_zone(conn, row) for row in rows]

    def get_zone(self, zone_id: int) -> Zone | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM zones WHERE id = ?", (zone_id,)).fetchone()
            return _zone(conn, row) if row else None

    def save_zone(
        self, camera_id: int, zone_id: int | None, name: str, points: list, color: str, work_profile: str
    ) -> int:
        """Add (zone_id None) or update a zone in place. Its id and worker assignments are kept."""
        name = " ".join((name or "").split())
        if not name:
            raise ZoneError("Enter a name for the zone.")
        if len(name) > config.ZONE_NAME_MAX:
            raise ZoneError(f"The zone name is too long: at most {config.ZONE_NAME_MAX} characters.")
        if not name.isascii():
            raise ZoneError("Use plain English letters and digits in zone names: other scripts cannot be drawn on the video.")
        try:
            polygon = validate_polygon(points)
        except ZoneConfigError as exc:
            raise ZoneError(str(exc)) from exc
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", color or ""):
            raise ZoneError("Pick a colour for the zone.")
        if work_profile not in config.WORK_PROFILES:
            raise ZoneError("Choose a work profile for the zone.")
        polygon_json = json.dumps([[round(x, 4), round(y, 4)] for x, y in polygon])
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM cameras WHERE id = ?", (camera_id,)).fetchone():
                raise ZoneError("This camera no longer exists. Reload the page.")
            if zone_id is not None:
                _require_zone(conn, zone_id)
            clash = conn.execute(
                "SELECT 1 FROM zones WHERE camera_id = ? AND lower(name) = lower(?) AND id IS NOT ?",
                (camera_id, name, zone_id),
            ).fetchone()
            if clash:
                raise ZoneError(f"This camera already has a zone named {name}. Each zone needs its own name.")
            if zone_id is None:
                position = conn.execute(
                    "SELECT COALESCE(MAX(position) + 1, 0) FROM zones WHERE camera_id = ?", (camera_id,)
                ).fetchone()[0]
                return conn.execute(
                    "INSERT INTO zones (camera_id, position, name, zone_type, polygon, color, loiter_s, work_type, "
                    "work_profile) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        camera_id, position, name, config.DEFAULT_ZONE_TYPE, polygon_json, color,
                        config.LOITERING_THRESHOLD_S, config.DEFAULT_WORK_TYPE, work_profile,
                    ),
                ).lastrowid
            conn.execute(
                "UPDATE zones SET name = ?, polygon = ?, color = ?, work_profile = ? WHERE id = ?",
                (name, polygon_json, color, work_profile, zone_id),
            )
            return zone_id

    def delete_zone(self, zone_id: int) -> None:
        """Remove the zone and its worker assignments. Past visits and events keep the zone name."""
        with self._connect() as conn:
            _require_zone(conn, zone_id)
            conn.execute("DELETE FROM zones WHERE id = ?", (zone_id,))

    def set_zone_workers(self, zone_id: int, worker_ids: list[int]) -> None:
        """Make these the zone's assigned workers. Archived workers already assigned may stay;
        new assignments must be active workers."""
        wanted = set(worker_ids)
        with self._connect() as conn:
            _require_zone(conn, zone_id)
            current = {r[0] for r in conn.execute("SELECT worker_id FROM zone_workers WHERE zone_id = ?", (zone_id,))}
            for worker_id in wanted - current:
                row = conn.execute("SELECT name, active FROM workers WHERE id = ?", (worker_id,)).fetchone()
                if row is None:
                    raise ZoneError("A selected worker no longer exists. Reload the page.")
                if not row["active"]:
                    raise ZoneError(f"{row['name']} is archived and cannot be assigned. Restore them on the Workers page first.")
                conn.execute("INSERT INTO zone_workers (zone_id, worker_id) VALUES (?, ?)", (zone_id, worker_id))
            for worker_id in current - wanted:
                conn.execute("DELETE FROM zone_workers WHERE zone_id = ? AND worker_id = ?", (zone_id, worker_id))

    def worker_zone_names(self) -> dict[int, list[str]]:
        """worker id -> ["Camera: Zone", ...] for the Workers page."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT zw.worker_id, c.name AS camera, z.name AS zone FROM zone_workers zw "
                "JOIN zones z ON z.id = zw.zone_id JOIN cameras c ON c.id = z.camera_id "
                "ORDER BY c.name COLLATE NOCASE, z.position"
            ).fetchall()
        names: dict[int, list[str]] = {}
        for row in rows:
            names.setdefault(row["worker_id"], []).append(f"{row['camera']}: {row['zone']}")
        return names

    # ---------- work regions (version 6) ----------
    def list_work_regions(self, zone_id: int) -> list[WorkRegionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM work_regions WHERE zone_id = ? ORDER BY position, id", (zone_id,)
            ).fetchall()
        return [_work_region(row) for row in rows]

    def camera_work_regions(self, camera_id: int) -> list[WorkRegionRecord]:
        """Every work region of the camera's zones, in zone order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT r.* FROM work_regions r JOIN zones z ON z.id = r.zone_id WHERE z.camera_id = ? "
                "ORDER BY z.position, z.id, r.position, r.id",
                (camera_id,),
            ).fetchall()
        return [_work_region(row) for row in rows]

    def save_work_region(self, zone_id: int, region_id: int | None, name: str, kind: str, points: list) -> int:
        """Add (region_id None) or update a work region of a zone. Names are unique within the zone."""
        name = " ".join((name or "").split())
        if not name:
            raise ZoneError("Enter a name for the work region.")
        if len(name) > config.WORK_REGION_NAME_MAX:
            raise ZoneError(f"The work region name is too long: at most {config.WORK_REGION_NAME_MAX} characters.")
        if not name.isascii():
            raise ZoneError("Use plain English letters and digits in work region names: other scripts cannot be drawn on the video.")
        if kind not in config.WORK_REGION_KINDS:
            raise ZoneError("Choose what kind of work region this is.")
        try:
            polygon = validate_polygon(points)
        except ZoneConfigError as exc:
            raise ZoneError(str(exc).replace("zone polygon", "work region")) from exc
        polygon_json = json.dumps([[round(x, 4), round(y, 4)] for x, y in polygon])
        with self._connect() as conn:
            _require_zone(conn, zone_id)
            if region_id is not None:
                row = conn.execute("SELECT zone_id FROM work_regions WHERE id = ?", (region_id,)).fetchone()
                if row is None or row["zone_id"] != zone_id:
                    raise ZoneError("This work region no longer exists. It may have been deleted in another window; reload the page.")
            clash = conn.execute(
                "SELECT 1 FROM work_regions WHERE zone_id = ? AND lower(name) = lower(?) AND id IS NOT ?",
                (zone_id, name, region_id),
            ).fetchone()
            if clash:
                raise ZoneError(f"This zone already has a work region named {name}. Each work region needs its own name.")
            if region_id is None:
                position = conn.execute(
                    "SELECT COALESCE(MAX(position) + 1, 0) FROM work_regions WHERE zone_id = ?", (zone_id,)
                ).fetchone()[0]
                return conn.execute(
                    "INSERT INTO work_regions (zone_id, position, name, kind, polygon) VALUES (?, ?, ?, ?, ?)",
                    (zone_id, position, name, kind, polygon_json),
                ).lastrowid
            conn.execute(
                "UPDATE work_regions SET name = ?, kind = ?, polygon = ?, updated_at = ? WHERE id = ?",
                (name, kind, polygon_json, _utc_now(), region_id),
            )
            return region_id

    def delete_work_region(self, region_id: int) -> None:
        with self._connect() as conn:
            if conn.execute("DELETE FROM work_regions WHERE id = ?", (region_id,)).rowcount == 0:
                raise ZoneError("This work region no longer exists. It may have been deleted in another window; reload the page.")

    # ---------- workers ----------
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
        """Remove the worker and their zone assignments (zone_workers). Old crew assignments are in
        legacy_assignments, without links, so they stay."""
        with self._connect() as conn:
            _require_worker(conn, worker_id)
            conn.execute("DELETE FROM workers WHERE id = ?", (worker_id,))

    # ---------- runs (the main page, up to version 3) ----------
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

    # ---------- monitoring sessions (version 4) ----------
    def create_video_session(
        self, camera_id: int, source_label: str, video_path: str, frame_step: int = 1,
        recorded_at: datetime | None = None,
    ) -> int:
        """Queue an uploaded video. recorded_at: local time of the video's first frame, if known."""
        if frame_step < 1:
            raise SessionError("Analyse every frame or every Nth frame (N of at least 1).")
        with self._connect() as conn:
            _require_camera(conn, camera_id)
            return conn.execute(
                "INSERT INTO sessions (camera_id, kind, source_label, video_path, frame_step, started_at, "
                "wall_clock_known, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    camera_id, SESSION_VIDEO, source_label, video_path, frame_step,
                    recorded_at.isoformat(timespec="seconds") if recorded_at else None,
                    int(recorded_at is not None), SESSION_QUEUED,
                ),
            ).lastrowid

    def start_live_session(self, camera_id: int, started_at: datetime, frame_w: int, frame_h: int) -> int:
        """Open a live session (one uninterrupted connection period) and copy the camera's zones."""
        with self._connect() as conn:
            row = conn.execute("SELECT name FROM cameras WHERE id = ?", (camera_id,)).fetchone()
            if row is None:
                raise SessionError("This camera no longer exists.")
            session_id = conn.execute(
                "INSERT INTO sessions (camera_id, kind, source_label, started_at, wall_clock_known, status, "
                "frame_w, frame_h, updated_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)",
                (camera_id, SESSION_LIVE, row["name"], started_at.isoformat(timespec="seconds"), SESSION_RUNNING,
                 frame_w, frame_h, _utc_now()),
            ).lastrowid
            _copy_zones(conn, session_id, camera_id)
            return session_id

    def begin_video_session(
        self, session_id: int, fps: float, frame_w: int, frame_h: int, duration_s: float | None
    ) -> None:
        """The runner opened the video: record its properties, copy the zones, mark it running."""
        with self._connect() as conn:
            session = _require_session(conn, session_id)
            if session["status"] != SESSION_QUEUED:
                raise SessionError(f"Session {session_id} is {session['status']}, not queued.")
            conn.execute(
                "UPDATE sessions SET status = ?, fps = ?, frame_w = ?, frame_h = ?, duration_s = ?, updated_at = ? "
                "WHERE id = ?",
                (SESSION_RUNNING, fps, frame_w, frame_h, duration_s, _utc_now(), session_id),
            )
            if not conn.execute("SELECT 1 FROM session_zones WHERE session_id = ?", (session_id,)).fetchone():
                _copy_zones(conn, session_id, session["camera_id"])

    def session_zones(self, session_id: int) -> list[SessionZone]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM session_zones WHERE session_id = ? ORDER BY position", (session_id,)
            ).fetchall()
            zones = []
            for row in rows:
                workers = tuple(
                    r[0] for r in conn.execute(
                        "SELECT worker_id FROM session_zone_workers WHERE session_zone_id = ? ORDER BY worker_id",
                        (row["id"],),
                    )
                )
                points = [(float(x), float(y)) for x, y in json.loads(row["polygon"])]
                zones.append(SessionZone(row["id"], row["zone_id"], row["position"], row["name"], points,
                                         row["color"], row["work_profile"], workers))
            return zones

    def session_work_regions(self, session_id: int) -> list[SessionWorkRegion]:
        """The work regions copied into the session ([] before version 6)."""
        with self._connect() as conn:
            if migrate.version(conn) < migrate.V6:
                return []
            rows = conn.execute(
                "SELECT r.* FROM session_work_regions r JOIN session_zones z ON z.id = r.session_zone_id "
                "WHERE r.session_id = ? ORDER BY z.position, r.position",
                (session_id,),
            ).fetchall()
        return [
            SessionWorkRegion(row["id"], row["session_zone_id"], row["region_id"], row["position"], row["name"],
                              row["kind"], [(float(x), float(y)) for x, y in json.loads(row["polygon"])])
            for row in rows
        ]

    def list_sessions(self, camera_id: int | None = None, limit: int | None = None) -> list[MonitoringSession]:
        """Newest first."""
        query = _SESSION_SELECT + (" WHERE s.camera_id = ?" if camera_id is not None else "") + " ORDER BY s.id DESC"
        params: tuple = (camera_id,) if camera_id is not None else ()
        if limit is not None:
            query += " LIMIT ?"
            params += (limit,)
        with self._connect() as conn:
            return [_session(row) for row in conn.execute(query, params)]

    def get_session(self, session_id: int) -> MonitoringSession | None:
        with self._connect() as conn:
            row = conn.execute(_SESSION_SELECT + " WHERE s.id = ?", (session_id,)).fetchone()
        return _session(row) if row else None

    def next_queued_video(self) -> MonitoringSession | None:
        """The oldest queued video session: videos are processed one at a time, in order."""
        with self._connect() as conn:
            row = conn.execute(
                _SESSION_SELECT + " WHERE s.kind = ? AND s.status = ? ORDER BY s.id LIMIT 1",
                (SESSION_VIDEO, SESSION_QUEUED),
            ).fetchone()
        return _session(row) if row else None

    def request_session(self, session_id: int, request: str) -> None:
        """Ask the runner to pause, resume or stop a session. A queued session is stopped at once."""
        if request not in (REQUEST_PAUSE, REQUEST_RESUME, REQUEST_STOP):
            raise SessionError(f"Unknown request {request!r}.")
        with self._connect() as conn:
            session = _require_session(conn, session_id)
            status = session["status"]
            if status in SESSION_FINAL:
                raise SessionError(f"This session has already ended ({status}).")
            if request == REQUEST_STOP and status == SESSION_QUEUED:
                conn.execute(
                    "UPDATE sessions SET status = ?, requested_state = NULL, ended_at = ? WHERE id = ?",
                    (SESSION_STOPPED, _utc_now(), session_id),
                )
                return
            if request == REQUEST_PAUSE and status != SESSION_RUNNING:
                raise SessionError("Only a running session can be paused.")
            if request == REQUEST_RESUME and status != SESSION_PAUSED:
                raise SessionError("Only a paused session can be resumed.")
            if request in (REQUEST_PAUSE, REQUEST_RESUME) and session["kind"] != SESSION_VIDEO:
                raise SessionError("Live sessions cannot be paused; stop the camera instead.")
            conn.execute("UPDATE sessions SET requested_state = ? WHERE id = ?", (request, session_id))

    def take_session_request(self, session_id: int) -> str | None:
        """For the runner: return the waiting command, if any, and clear it."""
        with self._connect() as conn:
            row = conn.execute("SELECT requested_state FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                return REQUEST_STOP  # deleted while running
            if row["requested_state"]:
                conn.execute("UPDATE sessions SET requested_state = NULL WHERE id = ?", (session_id,))
            return row["requested_state"]

    def set_session_status(self, session_id: int, status: str, error: str | None = None) -> None:
        """For the runner. A final status also records when the session ended."""
        if status not in SESSION_OPEN + SESSION_FINAL:
            raise SessionError(f"Unknown session status {status!r}.")
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET status = ?, error = COALESCE(?, error), updated_at = ?, "
                "ended_at = CASE WHEN ? THEN ? ELSE ended_at END WHERE id = ?",
                (status, error, _utc_now(), int(status in SESSION_FINAL), _utc_now(), session_id),
            )

    def interrupt_open_sessions(self) -> int:
        """For the runner when it starts: sessions left running or paused by an earlier runner end as
        INTERRUPTED with their results so far. Queued videos stay queued."""
        with self._connect() as conn:
            return conn.execute(
                "UPDATE sessions SET status = ?, requested_state = NULL, ended_at = COALESCE(updated_at, ?) "
                "WHERE status IN (?, ?)",
                (SESSION_INTERRUPTED, _utc_now(), SESSION_RUNNING, SESSION_PAUSED),
            ).rowcount

    def save_session_progress(
        self,
        session_id: int,
        processed_until_s: float,
        people: int,
        analysis_fps: float,
        tracks: list[TrackRecord],
        visible: list[SegmentRecord],
        visits: list[ZoneVisitRecord],
        postures: list[SegmentRecord],
        motions: list[SegmentRecord],
        behaviours: list[BehaviourRecord] | None = None,
        objects: list[ObjectRecord] | None = None,
        interactions: list[InteractionRecord] | None = None,
    ) -> None:
        """Store what changed since the last save. Records saved again replace the earlier copy, so
        open periods can be saved repeatedly as they grow. A visit's zone_id is the session zone id.
        behaviours need version 6, objects and interactions version 7."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET processed_until_s = ?, people = ?, analysis_fps = ?, updated_at = ? WHERE id = ?",
                (processed_until_s, people, analysis_fps, _utc_now(), session_id),
            )
            conn.executemany(
                "INSERT INTO tracks VALUES (?, ?, ?, ?) ON CONFLICT (session_id, track_id) DO UPDATE SET "
                "first_s = min(first_s, excluded.first_s), last_s = max(last_s, excluded.last_s)",
                [(session_id, t.track_id, t.first_s, t.last_s) for t in tracks],
            )
            for table, column, records in (
                ("track_segments", None, visible),
                ("posture_segments", "posture", postures),
                ("motion_segments", "state", motions),
            ):
                if column is None:
                    rows = [(session_id, r.seg_no, r.track_id, r.start_s, r.end_s) for r in records]
                    conn.executemany(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?, ?, ?)", rows)
                else:
                    rows = [(session_id, r.seg_no, r.track_id, r.state, r.start_s, r.end_s) for r in records]
                    conn.executemany(f"INSERT OR REPLACE INTO {table} VALUES (?, ?, ?, ?, ?, ?)", rows)
            conn.executemany(
                "INSERT OR REPLACE INTO zone_visits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        session_id, v.visit_no, v.track_id, int(v.zone_id), v.entry_s, v.exit_s,
                        ENTRY_FIRST_SEEN_INSIDE if v.appeared_inside else ENTRY_CROSSED, v.end_reason,
                    )
                    for v in visits
                ],
            )
            if behaviours:
                conn.executemany(
                    "INSERT OR REPLACE INTO behaviour_segments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (session_id, b.seg_no, b.track_id, b.behaviour, b.start_s, b.end_s, b.evidence,
                         json.dumps(b.detail, sort_keys=True))
                        for b in behaviours
                    ],
                )
            if objects:
                conn.executemany(
                    "INSERT OR REPLACE INTO session_objects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (session_id, o.object_no, o.label, o.category, json.dumps(o.box), o.first_s, o.last_s,
                         o.sightings, o.confidence)
                        for o in objects
                    ],
                )
            if interactions:
                conn.executemany(
                    "INSERT OR REPLACE INTO object_interactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (session_id, i.seg_no, i.track_id, i.object_no, i.label, i.category, i.kind, i.description,
                         i.start_s, i.end_s, i.evidence)
                        for i in interactions
                    ],
                )

    def session_facts(self, session_id: int) -> dict[str, list[dict]]:
        """Everything recorded for a session, for the Monitoring page: tracks, visible, visits
        (with the zone name), postures, motions, behaviours (version 6; [] before), objects and
        interactions (version 7; [] before), each as a list of plain rows in time order."""
        with self._connect() as conn:
            def rows(query: str) -> list[dict]:
                return [dict(r) for r in conn.execute(query, (session_id,))]

            behaviours = []
            if migrate.version(conn) >= migrate.V6:
                behaviours = rows(
                    "SELECT seg_no, track_id, behaviour, start_s, end_s, evidence, detail FROM behaviour_segments "
                    "WHERE session_id = ? ORDER BY start_s"
                )
                for row in behaviours:
                    row["detail"] = json.loads(row["detail"] or "{}")
            objects, interactions = [], []
            if migrate.version(conn) >= migrate.V7:
                objects = rows(
                    "SELECT object_no, label, category, box, first_s, last_s, sightings, confidence "
                    "FROM session_objects WHERE session_id = ? ORDER BY object_no"
                )
                for row in objects:
                    row["box"] = json.loads(row["box"] or "[]")
                interactions = rows(
                    "SELECT seg_no, track_id, object_no, label, category, kind, description, start_s, end_s, evidence "
                    "FROM object_interactions WHERE session_id = ? ORDER BY start_s"
                )
            return {
                "behaviours": behaviours,
                "objects": objects,
                "interactions": interactions,
                "tracks": rows("SELECT track_id, first_s, last_s FROM tracks WHERE session_id = ? ORDER BY track_id"),
                "visible": rows(
                    "SELECT seg_no, track_id, start_s, end_s FROM track_segments WHERE session_id = ? ORDER BY start_s"
                ),
                "visits": rows(
                    "SELECT v.visit_no, v.track_id, v.session_zone_id, z.name AS zone_name, v.entry_s, v.exit_s, "
                    "v.entry_kind, v.end_reason FROM zone_visits v JOIN session_zones z ON z.id = v.session_zone_id "
                    "WHERE v.session_id = ? ORDER BY v.entry_s"
                ),
                "postures": rows(
                    "SELECT seg_no, track_id, posture, start_s, end_s FROM posture_segments WHERE session_id = ? "
                    "ORDER BY start_s"
                ),
                "motions": rows(
                    "SELECT seg_no, track_id, state, start_s, end_s FROM motion_segments WHERE session_id = ? "
                    "ORDER BY start_s"
                ),
            }

    def delete_session(self, session_id: int) -> str | None:
        """Delete a session that has ended, with everything recorded for it. Returns its uploaded video
        path, if any, for the caller to delete the file."""
        with self._connect() as conn:
            session = _require_session(conn, session_id)
            if session["status"] not in SESSION_FINAL and session["status"] != SESSION_QUEUED:
                raise SessionError("Stop this session before deleting it.")
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))  # facts go with it
            return session["video_path"]

    # ---------- identity (version 5) ----------
    def track_links(self, session_id: int, include_superseded: bool = False) -> list[IdentityLink]:
        """The session's identity links by track and time; current ones only unless asked."""
        query = _LINK_SELECT + " WHERE l.session_id = ?"
        if not include_superseded:
            query += " AND l.superseded_at IS NULL"
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY l.track_id, l.from_s, l.id", (session_id,)).fetchall()
        return [_link(row) for row in rows]

    def assign_track(
        self, session_id: int, track_id: int, worker_id: int | None, from_s: float = 0.0, note: str | None = None
    ) -> int:
        """Confirm that a tracked person is this worker (None: not a worker) from from_s until the track
        ends. Earlier links of the track from that moment on are superseded; a link that started earlier
        keeps its part before from_s. Refused for archived workers, and when the worker is already
        linked to another person of this session who was visible at the same time."""
        from_s = max(0.0, float(from_s))
        with self._connect() as conn:
            _require_session(conn, session_id)
            if worker_id is not None:
                worker = conn.execute("SELECT name, active FROM workers WHERE id = ?", (worker_id,)).fetchone()
                if worker is None:
                    raise SessionError("This worker no longer exists. Reload the page.")
                if not worker["active"]:
                    raise SessionError(f"{worker['name']} is archived and cannot be assigned. Restore them on the Workers page first.")
                clash = _identity_clash(conn, session_id, track_id, worker_id, from_s)
                if clash is not None:
                    other, at_s = clash
                    raise SessionError(
                        f"{worker['name']} is already Person {other}, who was in view at the same time "
                        f"(at {at_s:.1f} s of the session). One worker cannot be two people at once: unassign "
                        f"Person {other} first, or assign from a later moment."
                    )
            link_id = conn.execute(
                "INSERT INTO identity_links (session_id, track_id, worker_id, from_s, source, status, note) "
                "VALUES (?, ?, ?, ?, 'manual', 'confirmed', ?)",
                (session_id, track_id, worker_id, from_s, note),
            ).lastrowid
            _cut_links(conn, session_id, track_id, from_s, link_id)
            return link_id

    def unassign_track(self, session_id: int, track_id: int, from_s: float = 0.0) -> int:
        """Remove the track's identity from from_s on (the history is kept). Returns how many links changed."""
        with self._connect() as conn:
            _require_session(conn, session_id)
            return _cut_links(conn, session_id, track_id, max(0.0, float(from_s)), None)

    def carry_identities(self, session_id: int, continuations: list[tuple[int, int, float]]) -> list[tuple[int, int, str]]:
        """Give a later track the identity of the earlier track it continues (see
        monitoring/people.find_continuations), as a confirmed link with source 'handover'.

        continuations: (earlier track, later track, earlier track's last time), in time order, so chains
        carry on. Only a worker identity (not "not a worker") is carried, only to a track that has never
        had a link (an operator's correction or unassignment is never overridden), never for an archived
        worker, and never when the worker was in view as another person at the same time.
        Returns (later track, worker id, worker name) for each identity carried."""
        made: list[tuple[int, int, str]] = []
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is None:
                return made
            for earlier, later, earlier_last_s in continuations:
                if conn.execute(
                    "SELECT 1 FROM identity_links WHERE session_id = ? AND track_id = ?", (session_id, later)
                ).fetchone():
                    continue
                row = conn.execute(
                    "SELECT l.worker_id, w.name, w.active FROM identity_links l JOIN workers w ON w.id = l.worker_id "
                    "WHERE l.session_id = ? AND l.track_id = ? AND l.superseded_at IS NULL AND l.status = 'confirmed' "
                    "AND l.from_s <= ? AND (l.to_s IS NULL OR l.to_s > ?) ORDER BY l.from_s DESC LIMIT 1",
                    (session_id, earlier, earlier_last_s, earlier_last_s),
                ).fetchone()
                if row is None or not row["active"]:
                    continue
                if _identity_clash(conn, session_id, later, row["worker_id"], 0.0) is not None:
                    continue
                conn.execute(
                    "INSERT INTO identity_links (session_id, track_id, worker_id, from_s, source, status, note) "
                    "VALUES (?, ?, ?, 0, 'handover', 'confirmed', ?)",
                    (session_id, later, row["worker_id"], f"Carried over from Person {earlier}"),
                )
                made.append((later, row["worker_id"], row["name"]))
        return made

    def identity_labels(self, session_id: int, t: float) -> dict[int, str]:
        """track_id -> picture label for the confirmed links that cover session time t."""
        return {
            link.track_id: link.label
            for link in self.track_links(session_id)
            if link.status == "confirmed" and link.covers(t)
        }

    def worker_link_sessions(self, worker_id: int) -> int:
        """In how many sessions the worker has current identity links (for the delete warning)."""
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'identity_links'").fetchone():
                return 0
            return conn.execute(
                "SELECT COUNT(DISTINCT session_id) FROM identity_links WHERE worker_id = ? AND superseded_at IS NULL",
                (worker_id,),
            ).fetchone()[0]


# ---------- identity helpers ----------
_LINK_SELECT = (
    "SELECT l.*, w.name AS worker_name, w.code AS worker_code FROM identity_links l "
    "LEFT JOIN workers w ON w.id = l.worker_id"
)


def _link(row: sqlite3.Row) -> IdentityLink:
    return IdentityLink(
        row["id"], row["session_id"], row["track_id"], row["worker_id"], row["worker_name"], row["worker_code"],
        row["from_s"], row["to_s"], row["source"], row["status"], row["created_at"], row["superseded_at"], row["note"],
    )


def _cut_links(conn: sqlite3.Connection, session_id: int, track_id: int, from_s: float, replaced_by: int | None) -> int:
    """Supersede the track's current links from from_s on. A link that started before from_s is
    replaced by a copy that ends at from_s, so its earlier part stays attributed."""
    rows = conn.execute(
        "SELECT * FROM identity_links WHERE session_id = ? AND track_id = ? AND superseded_at IS NULL "
        "AND (to_s IS NULL OR to_s > ?) AND id IS NOT ?",
        (session_id, track_id, from_s, replaced_by),
    ).fetchall()
    now = _utc_now()
    for row in rows:
        conn.execute(
            "UPDATE identity_links SET superseded_at = ?, superseded_by = ? WHERE id = ?", (now, replaced_by, row["id"])
        )
        if row["from_s"] < from_s:
            conn.execute(
                "INSERT INTO identity_links (session_id, track_id, worker_id, from_s, to_s, source, confidence, "
                "status, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, track_id, row["worker_id"], row["from_s"], from_s, row["source"], row["confidence"],
                 row["status"], row["note"]),
            )
    return len(rows)


def _visible(conn: sqlite3.Connection, session_id: int, track_id: int, lo: float, hi: float | None) -> list[tuple[float, float]]:
    """The track's visible periods, clipped to lo..hi (hi None: no end)."""
    top = float("inf") if hi is None else hi
    rows = conn.execute(
        "SELECT start_s, end_s FROM track_segments WHERE session_id = ? AND track_id = ? AND end_s >= ? AND start_s < ?",
        (session_id, track_id, lo, top),
    ).fetchall()
    return [(max(r["start_s"], lo), min(r["end_s"], top)) for r in rows]


def _identity_clash(
    conn: sqlite3.Connection, session_id: int, track_id: int, worker_id: int, from_s: float
) -> tuple[int, float] | None:
    """(other track, time) when the worker's current link to another track of the session covers a
    moment at which both tracks were visible, else None."""
    mine = _visible(conn, session_id, track_id, from_s, None)
    if not mine:
        return None
    others = conn.execute(
        "SELECT track_id, from_s, to_s FROM identity_links WHERE session_id = ? AND worker_id = ? "
        "AND superseded_at IS NULL AND status = 'confirmed' AND track_id <> ?",
        (session_id, worker_id, track_id),
    ).fetchall()
    for other in others:
        for start, end in _visible(conn, session_id, other["track_id"], other["from_s"], other["to_s"]):
            for my_start, my_end in mine:
                if max(start, my_start) <= min(end, my_end):
                    return other["track_id"], max(start, my_start)
    return None


# ---------- session helpers ----------
_SESSION_SELECT = "SELECT s.*, c.name AS camera_name FROM sessions s JOIN cameras c ON c.id = s.camera_id"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _session(row: sqlite3.Row) -> MonitoringSession:
    return MonitoringSession(
        row["id"], row["camera_id"], row["camera_name"], row["kind"], row["source_label"], row["video_path"],
        row["frame_step"], row["created_at"], row["started_at"], bool(row["wall_clock_known"]), row["status"],
        row["requested_state"], row["processed_until_s"], row["duration_s"], row["fps"], row["frame_w"],
        row["frame_h"], row["people"], row["analysis_fps"], row["updated_at"], row["error"], row["ended_at"],
    )


def _require_session(conn: sqlite3.Connection, session_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        raise SessionError("This session no longer exists. It may have been deleted in another window; reload the page.")
    return row


def _require_camera(conn: sqlite3.Connection, camera_id: int) -> None:
    if not conn.execute("SELECT 1 FROM cameras WHERE id = ?", (camera_id,)).fetchone():
        raise SessionError("This camera no longer exists. Reload the page.")


def _copy_zones(conn: sqlite3.Connection, session_id: int, camera_id: int) -> None:
    """Copy the camera's active zones, their assigned workers and (version 6) their work regions
    into the session."""
    zones = conn.execute(
        "SELECT id, name, polygon, color, work_profile FROM zones WHERE camera_id = ? AND active = 1 "
        "ORDER BY position, id",
        (camera_id,),
    ).fetchall()
    for position, zone in enumerate(zones):
        session_zone_id = conn.execute(
            "INSERT INTO session_zones (session_id, zone_id, position, name, polygon, color, work_profile) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, zone["id"], position, zone["name"], zone["polygon"], zone["color"], zone["work_profile"]),
        ).lastrowid
        conn.execute(
            "INSERT INTO session_zone_workers (session_zone_id, worker_id) "
            "SELECT ?, worker_id FROM zone_workers WHERE zone_id = ?",
            (session_zone_id, zone["id"]),
        )
        if migrate.version(conn) >= migrate.V6:
            conn.execute(
                "INSERT INTO session_work_regions (session_id, session_zone_id, region_id, position, name, kind, polygon) "
                "SELECT ?, ?, id, position, name, kind, polygon FROM work_regions WHERE zone_id = ? ORDER BY position, id",
                (session_id, session_zone_id, zone["id"]),
            )


# ---------- zone helpers ----------
def _zone(conn: sqlite3.Connection, row: sqlite3.Row) -> Zone:
    workers = tuple(
        r[0] for r in conn.execute("SELECT worker_id FROM zone_workers WHERE zone_id = ? ORDER BY worker_id", (row["id"],))
    )
    profile = row["work_profile"] if row["work_profile"] in config.WORK_PROFILES else config.DEFAULT_WORK_PROFILE
    points = [(float(x), float(y)) for x, y in json.loads(row["polygon"])]
    return Zone(row["id"], row["camera_id"], row["position"], row["name"], points, row["color"], profile, workers)


def _work_region(row: sqlite3.Row) -> WorkRegionRecord:
    points = [(float(x), float(y)) for x, y in json.loads(row["polygon"])]
    return WorkRegionRecord(row["id"], row["zone_id"], row["position"], row["name"], row["kind"], points)


def _require_zone(conn: sqlite3.Connection, zone_id: int) -> None:
    if not conn.execute("SELECT 1 FROM zones WHERE id = ?", (zone_id,)).fetchone():
        raise ZoneError("This zone no longer exists. It may have been deleted in another window; reload the page.")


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
