"""Numbered, backed-up schema migrations for the AI Sentinel database.

Migrations never run by themselves: they run only when this module is started by hand with a path,
so an open app cannot change a database while it is in use.

    python -m sentinel.storage.migrate PATH                 back up, check, then migrate PATH to the latest version
    python -m sentinel.storage.migrate PATH --rollback      undo the newest version (one step back)
    python -m sentinel.storage.migrate PATH --status        show the version and table row counts

PATH must be given. The app's own database (config.DB_PATH) also needs --confirm-real, and the app
and the camera service must be stopped first.

Version 2 (Phase 3 Step 5) keeps everything the app still uses exactly where it is
(cameras, zones, workers, runs, visits, events, activities, live status, service) and:
- workers: adds active, created_at and updated_at (unknown for existing workers, kept by triggers
  from then on), and makes the employee code required and unique (index and triggers). A worker
  without a code gets a generated W### code; duplicate codes stop the migration.
- zones: adds active and work_profile, mapped from the old work type (kept by triggers).
- moves the tables nothing uses any more (shifts, assignments, station_hours, station_totals) to
  legacy_* copies without foreign keys, so deleting a worker or camera can no longer erase them.
  Their original definitions are kept in legacy_catalog, which is what makes the rollback exact.
Rollback: restore the backup file, or run --rollback, which rebuilds the v1 layout from the
legacy_* tables and legacy_catalog without losing rows added since the migration.

Version 3 (Phase 4 Step 2) gives zones a stable id so workers can be assigned to them:
- zones: rebuilt with id INTEGER PRIMARY KEY and a unique name per camera (ignoring case); every row
  and column is kept, and work_profile becomes an ordinary column the operator sets (the v2 triggers
  that derived it from the old work type are dropped). Duplicate zone names stop the migration.
- zone_workers: new table of (zone, worker) assignments, removed with their zone or worker.
The previous zones definition and triggers are kept in schema_backup. Rollback refuses while any
worker is assigned to a zone (those assignments have nowhere to go in v2); restore the backup instead.

Version 4 (Phase 4 Step 3a) stores monitoring sessions, for live cameras and uploaded videos alike:
- sessions: one live connection period or one video run, with its status, progress and commands.
- session_zones, session_zone_workers: the zones and their assigned workers as they were when the
  session started, so editing zones later cannot change past results.
- tracks, track_segments (periods a track was actually visible), zone_visits, posture_segments and
  motion_segments: the facts the runner records, in session seconds.
- runs, visits, events and activities move to legacy_* copies (recorded in legacy_catalog), like the
  v2 legacy tables: nothing is deleted and nothing is attributed to workers.
Rollback refuses once any session exists; restore the backup instead.
The monitoring runner needs version 4; the main page stops saving its results at version 4.

Version 5 (Phase 4 Step 4) records who each tracked person is:
- identity_links: "track T of session S is worker W from from_s to to_s" (to_s NULL: until the track
  ends; worker NULL: not a worker), with its source, status and when it was made. Corrections never
  delete a link: they mark it superseded (superseded_at, superseded_by), so the history is kept.
  A deleted worker's links are removed with them, which makes that time unattributed again.
Rollback refuses once any link exists; restore the backup instead.

Version 6 (Phase B) adds work regions and behaviour cues:
- work_regions: parts of a zone where the hands or eyes are during work (machine panel, bench,
  keyboard...), each with a name unique in its zone, a kind and a polygon; removed with their zone.
- session_work_regions: the regions as they were when a session started, like session_zones.
- behaviour_segments: the behaviour periods the runner records (phone call, talking, hands at work...),
  with the share of the window that showed the cue and a small JSON detail.
Rollback refuses once any work region or behaviour period exists; restore the backup instead.

Version 7 adds automatic objects and person-object interactions (sentinel/objects):
- session_objects: the objects found in a session's pictures (name, category, box, when seen).
- object_interactions: who had their hands on, held, sat on or looked at which object, from when to
  when, with the words for it ("operating the CNC lathe machine").
Rollback refuses once any object or interaction is recorded; restore the backup instead.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

V1, V2, V3, V4, V5, V6, V7 = 0, 2, 3, 4, 5, 6, 7  # the original database has no version number (user_version 0)
LATEST = V7

LEGACY_TABLES = ("assignments", "shifts", "station_hours", "station_totals")  # children first
WORK_PROFILES = {"machine": "machine_tending", "tools": "hands_on", "computer": "hands_on"}
SERVICE_ALIVE_S = 30.0  # a service heartbeat newer than this means the camera service is running

_PROFILE_CASE = (
    "CASE NEW.work_type "
    + " ".join(f"WHEN '{old}' THEN '{new}'" for old, new in WORK_PROFILES.items())
    + " ELSE 'unknown' END"
)
_NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"

_V2_OBJECTS = f"""
CREATE UNIQUE INDEX workers_code_unique ON workers (code COLLATE NOCASE);
CREATE TRIGGER workers_code_required_insert BEFORE INSERT ON workers
    WHEN NEW.code IS NULL OR trim(NEW.code) = ''
    BEGIN SELECT RAISE(ABORT, 'Every worker needs an employee code.'); END;
CREATE TRIGGER workers_code_required_update BEFORE UPDATE OF code ON workers
    WHEN NEW.code IS NULL OR trim(NEW.code) = ''
    BEGIN SELECT RAISE(ABORT, 'Every worker needs an employee code.'); END;
CREATE TRIGGER workers_created AFTER INSERT ON workers
    BEGIN UPDATE workers SET created_at = {_NOW}, updated_at = {_NOW} WHERE id = NEW.id; END;
CREATE TRIGGER workers_updated AFTER UPDATE OF name, code, active ON workers
    BEGIN UPDATE workers SET updated_at = {_NOW} WHERE id = NEW.id; END;
CREATE TRIGGER zones_profile_insert AFTER INSERT ON zones WHEN NEW.work_profile IS NULL
    BEGIN UPDATE zones SET work_profile = {_PROFILE_CASE}
          WHERE camera_id = NEW.camera_id AND position = NEW.position; END;
CREATE TRIGGER zones_profile_update AFTER UPDATE OF work_type ON zones
    BEGIN UPDATE zones SET work_profile = {_PROFILE_CASE}
          WHERE camera_id = NEW.camera_id AND position = NEW.position; END;
"""
_V2_TRIGGERS = (
    "workers_code_required_insert",
    "workers_code_required_update",
    "workers_created",
    "workers_updated",
    "zones_profile_insert",
    "zones_profile_update",
)
_V2_COLUMNS = (  # table, column, definition
    ("workers", "active", "INTEGER NOT NULL DEFAULT 1"),
    ("workers", "created_at", "TEXT"),
    ("workers", "updated_at", "TEXT"),
    ("zones", "active", "INTEGER NOT NULL DEFAULT 1"),
    ("zones", "work_profile", "TEXT"),
)


class MigrationError(RuntimeError):
    pass


def _connect(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise MigrationError(f"No database at {path}")
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)  # transactions are explicit
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = OFF")  # tables are copied and dropped; checked at the end
    return conn


def version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _tables(conn: sqlite3.Connection) -> list[str]:
    return [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    ]


def row_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in _tables(conn)}


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r["name"] for r in conn.execute(f'PRAGMA table_info("{table}")')]


def _check_integrity(conn: sqlite3.Connection, what: str) -> None:
    result = [r[0] for r in conn.execute("PRAGMA integrity_check")]
    if result != ["ok"]:
        raise MigrationError(f"Integrity check failed for {what}: {result[:5]}")
    problems = conn.execute("PRAGMA foreign_key_check").fetchall()
    if problems:
        raise MigrationError(f"Foreign key check failed for {what}: {[tuple(p) for p in problems[:5]]}")


def _check_not_in_use(conn: sqlite3.Connection) -> None:
    if "service" in _tables(conn):
        row = conn.execute("SELECT heartbeat FROM service").fetchone()
        if row and datetime.now(timezone.utc).timestamp() - row["heartbeat"] < SERVICE_ALIVE_S:
            raise MigrationError("The camera service is running. Stop it on the Cameras page first.")


def backup(path: Path) -> Path:
    """Copy the database with SQLite's backup API to backups/ next to it and verify the copy."""
    folder = path.parent / "backups"
    folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = folder / f"{path.stem}_v{version_of(path)}_{stamp}.db"
    source = _connect(path)
    try:
        _check_integrity(source, str(path))
        expected = row_counts(source)
        with sqlite3.connect(target) as copy:
            source.backup(copy)
        copy = _connect(target)
        try:
            _check_integrity(copy, str(target))
            if row_counts(copy) != expected:
                raise MigrationError(f"The backup's row counts differ from {path}")
        finally:
            copy.close()
    finally:
        source.close()
    return target


def version_of(path: Path) -> int:
    conn = _connect(path)
    try:
        return version(conn)
    finally:
        conn.close()


def _generated_codes(conn: sqlite3.Connection) -> list[tuple[int, str, str]]:
    """Codes for workers that have none (W001, W002, ...), skipping codes already taken."""
    taken = {r["code"].strip().lower() for r in conn.execute("SELECT code FROM workers WHERE code IS NOT NULL")}
    generated, number = [], 0
    for row in conn.execute("SELECT id, name FROM workers WHERE code IS NULL OR trim(code) = '' ORDER BY id"):
        while True:
            number += 1
            code = f"W{number:03d}"
            if code.lower() not in taken:
                break
        taken.add(code.lower())
        generated.append((row["id"], row["name"], code))
    return generated


def migrate_to_v2(conn: sqlite3.Connection) -> list[str]:
    """Run inside one transaction. Returns notes for the operator."""
    if version(conn) != V1:
        raise MigrationError(f"Expected a v1 database (user_version {V1}), found user_version {version(conn)}")
    notes = []
    duplicates = conn.execute(
        "SELECT lower(trim(code)) AS c, group_concat(name, ', ') AS names FROM workers "
        "WHERE trim(code) <> '' GROUP BY lower(trim(code)) HAVING COUNT(*) > 1"
    ).fetchall()
    if duplicates:
        raise MigrationError(
            "Workers share an employee code; give each a unique code on the Workers page first: "
            + "; ".join(f"{d['c']}: {d['names']}" for d in duplicates)
        )

    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("UPDATE workers SET code = trim(code) WHERE code <> trim(code)")
        for worker_id, name, code in _generated_codes(conn):
            conn.execute("UPDATE workers SET code = ? WHERE id = ?", (code, worker_id))
            notes.append(f"Worker {name!r} had no employee code and was given {code}.")
        for table, column, definition in _V2_COLUMNS:
            if column not in _columns(conn, table):
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        conn.execute(f"UPDATE zones SET work_profile = {_PROFILE_CASE.replace('NEW.', '')}")

        conn.execute(
            "CREATE TABLE legacy_catalog (name TEXT PRIMARY KEY, original_sql TEXT NOT NULL, "
            "index_sql TEXT NOT NULL, rows INTEGER NOT NULL, moved_at TEXT NOT NULL)"
        )
        for table in LEGACY_TABLES:
            if table not in _tables(conn):
                continue
            original = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()[0]
            indexes = [
                r[0]
                for r in conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = ? AND sql IS NOT NULL", (table,)
                )
            ]
            rows = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            conn.execute(f"CREATE TABLE legacy_{table} AS SELECT * FROM {table}")
            if conn.execute(f"SELECT COUNT(*) FROM legacy_{table}").fetchone()[0] != rows:
                raise MigrationError(f"Copying {table} lost rows")
            conn.execute(
                "INSERT INTO legacy_catalog VALUES (?, ?, ?, ?, ?)",
                (table, original, "".join(f"{sql};\n" for sql in indexes), rows, datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            conn.execute(f"DROP TABLE {table}")  # its indexes go with it
            notes.append(f"Moved {table} ({rows} rows) to legacy_{table}.")

        for statement in _split(_V2_OBJECTS):  # not executescript, which would commit early
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {V2}")
        _check_integrity(conn, "the migrated database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return notes


def rollback_v2(conn: sqlite3.Connection) -> list[str]:
    """Undo migrate_to_v2 inside one transaction, keeping every row."""
    if version(conn) != V2:
        raise MigrationError(f"Expected a v2 database (user_version {V2}), found user_version {version(conn)}")
    notes = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        for trigger in _V2_TRIGGERS:
            conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        conn.execute("DROP INDEX IF EXISTS workers_code_unique")
        catalog = conn.execute("SELECT * FROM legacy_catalog").fetchall()
        for entry in sorted(catalog, key=lambda e: LEGACY_TABLES.index(e["name"]), reverse=True):  # parents first
            table = entry["name"]
            conn.execute(entry["original_sql"])
            columns = ", ".join(f'"{c}"' for c in _columns(conn, f"legacy_{table}"))
            conn.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM legacy_{table}")
            index_sql = entry["index_sql"].strip()
            for statement in _split(index_sql if not index_sql or index_sql.endswith(";") else index_sql + ";"):
                conn.execute(statement)
            conn.execute(f"DROP TABLE legacy_{table}")
            notes.append(f"Restored {table} from legacy_{table}.")
        conn.execute("DROP TABLE legacy_catalog")
        for table, column, _definition in reversed(_V2_COLUMNS):
            if column in _columns(conn, table):
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        notes.append("Removed the v2 columns, triggers and index. Generated worker codes and trimmed codes are kept.")
        conn.execute(f"PRAGMA user_version = {V1}")
        _check_integrity(conn, "the rolled-back database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return notes


_ZONES_V3 = """
CREATE TABLE zones_v3 (
    id INTEGER PRIMARY KEY,
    camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    zone_type TEXT NOT NULL,
    polygon TEXT NOT NULL,
    color TEXT NOT NULL,
    loiter_s REAL NOT NULL,
    inactive_s REAL NOT NULL DEFAULT 0,
    unattended_s REAL NOT NULL DEFAULT 0,
    work_type TEXT NOT NULL DEFAULT 'machine',
    crew_size INTEGER NOT NULL DEFAULT 1,
    active INTEGER NOT NULL DEFAULT 1,
    work_profile TEXT NOT NULL DEFAULT 'hands_on',
    UNIQUE (camera_id, name)
)"""
_V3_OBJECTS = f"""
CREATE INDEX zones_by_camera ON zones (camera_id, position);
CREATE TABLE zone_workers (
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    worker_id INTEGER NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    assigned_at TEXT NOT NULL DEFAULT ({_NOW}),
    PRIMARY KEY (zone_id, worker_id)
);
CREATE INDEX zone_workers_by_worker ON zone_workers (worker_id);
"""
# The zones columns of v2, in order: copied into v3 and back on rollback.
_ZONE_COLUMNS_V2 = (
    "camera_id", "position", "name", "zone_type", "polygon", "color", "loiter_s",
    "inactive_s", "unattended_s", "work_type", "crew_size", "active", "work_profile",
)


def migrate_to_v3(conn: sqlite3.Connection) -> list[str]:
    """Run inside one transaction. Returns notes for the operator."""
    if version(conn) != V2:
        raise MigrationError(f"Expected a v2 database (user_version {V2}), found user_version {version(conn)}")
    duplicates = conn.execute(
        "SELECT c.name AS camera, lower(z.name) AS zone, COUNT(*) AS n FROM zones z JOIN cameras c ON c.id = z.camera_id "
        "GROUP BY z.camera_id, lower(z.name) HAVING COUNT(*) > 1"
    ).fetchall()
    if duplicates:
        raise MigrationError(
            "Some cameras have two zones with the same name; rename one of them first: "
            + "; ".join(f"{d['camera']}: {d['zone']} ({d['n']}x)" for d in duplicates)
        )
    notes = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute("SELECT COUNT(*) FROM zones").fetchone()[0]
        conn.execute("CREATE TABLE schema_backup (name TEXT PRIMARY KEY, sql TEXT NOT NULL)")
        for kind, name in (("table", "zones"), ("trigger", "zones_profile_insert"), ("trigger", "zones_profile_update")):
            row = conn.execute("SELECT sql FROM sqlite_master WHERE type = ? AND name = ?", (kind, name)).fetchone()
            if row:
                conn.execute("INSERT INTO schema_backup VALUES (?, ?)", (f"v2:{name}", row[0]))
        conn.execute("DROP TRIGGER IF EXISTS zones_profile_insert")
        conn.execute("DROP TRIGGER IF EXISTS zones_profile_update")
        conn.execute(_ZONES_V3)
        columns = ", ".join(_ZONE_COLUMNS_V2)
        selected = ", ".join("COALESCE(work_profile, 'hands_on')" if c == "work_profile" else c for c in _ZONE_COLUMNS_V2)
        conn.execute(f"INSERT INTO zones_v3 ({columns}) SELECT {selected} FROM zones ORDER BY camera_id, position")
        if conn.execute("SELECT COUNT(*) FROM zones_v3").fetchone()[0] != rows:
            raise MigrationError("Copying the zones lost rows")
        conn.execute("DROP TABLE zones")
        conn.execute("ALTER TABLE zones_v3 RENAME TO zones")
        for statement in _split(_V3_OBJECTS):
            conn.execute(statement)
        notes.append(f"Gave the {rows} zone(s) a stable id and added worker assignments (zone_workers).")
        conn.execute(f"PRAGMA user_version = {V3}")
        _check_integrity(conn, "the migrated database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return notes


def rollback_v3(conn: sqlite3.Connection) -> list[str]:
    """Undo migrate_to_v3 inside one transaction. Refuses while workers are assigned to zones."""
    if version(conn) != V3:
        raise MigrationError(f"Expected a v3 database (user_version {V3}), found user_version {version(conn)}")
    assigned = conn.execute("SELECT COUNT(*) FROM zone_workers").fetchone()[0]
    if assigned:
        raise MigrationError(
            f"{assigned} worker assignment(s) to zones exist and cannot be kept in v2. "
            "Restore the backup made before the v3 migration instead, or remove the assignments first."
        )
    saved = {row["name"]: row["sql"] for row in conn.execute("SELECT name, sql FROM schema_backup")}
    if "v2:zones" not in saved:
        raise MigrationError("schema_backup has no copy of the v2 zones table; restore the backup instead")
    notes = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DROP TABLE zone_workers")
        conn.execute("DROP INDEX IF EXISTS zones_by_camera")
        conn.execute("ALTER TABLE zones RENAME TO zones_v3_old")
        conn.execute(saved["v2:zones"])
        columns = ", ".join(_ZONE_COLUMNS_V2)
        # v2 keys zones by (camera, position): number them again in their current order.
        renumbered = "ROW_NUMBER() OVER (PARTITION BY camera_id ORDER BY position, id) - 1"
        selected = ", ".join(renumbered if c == "position" else c for c in _ZONE_COLUMNS_V2)
        conn.execute(f"INSERT INTO zones ({columns}) SELECT {selected} FROM zones_v3_old")
        conn.execute("DROP TABLE zones_v3_old")
        for name in ("v2:zones_profile_insert", "v2:zones_profile_update"):
            if name in saved:
                conn.execute(saved[name])
        conn.execute("DROP TABLE schema_backup")
        notes.append("Restored the v2 zones table and triggers; zone ids and zone_workers are gone.")
        conn.execute(f"PRAGMA user_version = {V2}")
        _check_integrity(conn, "the rolled-back database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return notes


_V4_LEGACY_TABLES = ("activities", "events", "visits", "runs")  # children first
_V4_TABLES = (  # parents last, so dropping them in this order is safe
    "motion_segments", "posture_segments", "zone_visits", "track_segments", "tracks",
    "session_zone_workers", "session_zones", "sessions",
)
_V4_OBJECTS = f"""
CREATE TABLE sessions (
    id INTEGER PRIMARY KEY,
    camera_id INTEGER NOT NULL REFERENCES cameras(id),
    kind TEXT NOT NULL CHECK (kind IN ('live', 'video')),
    source_label TEXT NOT NULL,
    video_path TEXT,
    frame_step INTEGER NOT NULL DEFAULT 1 CHECK (frame_step >= 1),
    created_at TEXT NOT NULL DEFAULT ({_NOW}),
    started_at TEXT,
    wall_clock_known INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'paused', 'finished', 'stopped', 'interrupted', 'failed')),
    requested_state TEXT CHECK (requested_state IN ('pause', 'resume', 'stop')),
    processed_until_s REAL NOT NULL DEFAULT 0,
    duration_s REAL,
    fps REAL,
    frame_w INTEGER,
    frame_h INTEGER,
    people INTEGER NOT NULL DEFAULT 0,
    analysis_fps REAL NOT NULL DEFAULT 0,
    updated_at TEXT,
    error TEXT,
    ended_at TEXT
);
CREATE INDEX sessions_by_camera ON sessions (camera_id, id);
CREATE INDEX sessions_by_status ON sessions (status);
CREATE TABLE session_zones (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    zone_id INTEGER REFERENCES zones(id) ON DELETE SET NULL,
    position INTEGER NOT NULL,
    name TEXT NOT NULL,
    polygon TEXT NOT NULL,
    color TEXT NOT NULL,
    work_profile TEXT NOT NULL,
    UNIQUE (session_id, position)
);
CREATE INDEX session_zones_by_zone ON session_zones (zone_id);
CREATE TABLE session_zone_workers (
    session_zone_id INTEGER NOT NULL REFERENCES session_zones(id) ON DELETE CASCADE,
    worker_id INTEGER NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
    PRIMARY KEY (session_zone_id, worker_id)
);
CREATE INDEX session_zone_workers_by_worker ON session_zone_workers (worker_id);
CREATE TABLE tracks (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    first_s REAL NOT NULL,
    last_s REAL NOT NULL,
    PRIMARY KEY (session_id, track_id)
);
CREATE TABLE track_segments (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seg_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    PRIMARY KEY (session_id, seg_no)
);
CREATE INDEX track_segments_by_track ON track_segments (session_id, track_id);
CREATE TABLE zone_visits (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    visit_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    session_zone_id INTEGER NOT NULL REFERENCES session_zones(id) ON DELETE CASCADE,
    entry_s REAL NOT NULL,
    exit_s REAL,
    entry_kind TEXT NOT NULL CHECK (entry_kind IN ('crossed', 'first_seen_inside')),
    end_reason TEXT,
    PRIMARY KEY (session_id, visit_no)
);
CREATE INDEX zone_visits_by_track ON zone_visits (session_id, track_id);
CREATE INDEX zone_visits_by_zone ON zone_visits (session_zone_id);
CREATE TABLE posture_segments (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seg_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    posture TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    PRIMARY KEY (session_id, seg_no)
);
CREATE INDEX posture_segments_by_track ON posture_segments (session_id, track_id);
CREATE TABLE motion_segments (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seg_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    PRIMARY KEY (session_id, seg_no)
);
CREATE INDEX motion_segments_by_track ON motion_segments (session_id, track_id);
"""


def migrate_to_v4(conn: sqlite3.Connection) -> list[str]:
    """Run inside one transaction. Returns notes for the operator."""
    if version(conn) != V3:
        raise MigrationError(f"Expected a v3 database (user_version {V3}), found user_version {version(conn)}")
    if "legacy_catalog" not in _tables(conn):
        raise MigrationError("legacy_catalog is missing; this database did not come through the v2 migration")
    clashes = [t for t in _V4_TABLES + tuple(f"legacy_{t}" for t in _V4_LEGACY_TABLES) if t in _tables(conn)]
    if clashes:
        raise MigrationError(f"Tables already exist: {', '.join(clashes)}")
    notes = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table in _V4_LEGACY_TABLES:
            if table in _tables(conn):
                notes.append(_move_to_legacy(conn, table))
        for statement in _split(_V4_OBJECTS):
            conn.execute(statement)
        notes.append("Added monitoring sessions and their tables (sessions, tracks, visits, posture, movement).")
        conn.execute(f"PRAGMA user_version = {V4}")
        _check_integrity(conn, "the migrated database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return notes


def rollback_v4(conn: sqlite3.Connection) -> list[str]:
    """Undo migrate_to_v4 inside one transaction. Refuses once any session exists."""
    if version(conn) != V4:
        raise MigrationError(f"Expected a v4 database (user_version {V4}), found user_version {version(conn)}")
    sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    if sessions:
        raise MigrationError(
            f"{sessions} monitoring session(s) exist and cannot be kept in v3. "
            "Restore the backup made before the v4 migration instead."
        )
    entries = {
        row["name"]: row
        for row in conn.execute(
            f"SELECT * FROM legacy_catalog WHERE name IN ({', '.join('?' * len(_V4_LEGACY_TABLES))})", _V4_LEGACY_TABLES
        )
    }
    notes = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table in _V4_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table}")  # their indexes go with them
        for table in reversed(_V4_LEGACY_TABLES):  # parents first
            if table in entries:
                notes.append(_restore_from_legacy(conn, entries[table]))
        notes.append("Removed the monitoring session tables.")
        conn.execute(f"PRAGMA user_version = {V3}")
        _check_integrity(conn, "the rolled-back database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return notes


_V5_OBJECTS = f"""
CREATE TABLE identity_links (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    worker_id INTEGER REFERENCES workers(id) ON DELETE CASCADE,
    from_s REAL NOT NULL DEFAULT 0,
    to_s REAL,
    source TEXT NOT NULL DEFAULT 'manual' CHECK (source IN ('manual', 'handover', 'reid')),
    confidence REAL,
    status TEXT NOT NULL DEFAULT 'confirmed' CHECK (status IN ('confirmed', 'suggested', 'rejected')),
    created_at TEXT NOT NULL DEFAULT ({_NOW}),
    superseded_at TEXT,
    superseded_by INTEGER REFERENCES identity_links(id) ON DELETE SET NULL,
    note TEXT,
    CHECK (to_s IS NULL OR to_s > from_s)
);
CREATE INDEX identity_links_by_track ON identity_links (session_id, track_id);
CREATE INDEX identity_links_by_worker ON identity_links (worker_id);
"""


def migrate_to_v5(conn: sqlite3.Connection) -> list[str]:
    """Run inside one transaction. Returns notes for the operator."""
    if version(conn) != V4:
        raise MigrationError(f"Expected a v4 database (user_version {V4}), found user_version {version(conn)}")
    if "identity_links" in _tables(conn):
        raise MigrationError("Table identity_links already exists")
    conn.execute("BEGIN IMMEDIATE")
    try:
        for statement in _split(_V5_OBJECTS):
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {V5}")
        _check_integrity(conn, "the migrated database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ["Added identity links (which worker each tracked person is)."]


def rollback_v5(conn: sqlite3.Connection) -> list[str]:
    """Undo migrate_to_v5 inside one transaction. Refuses once any link exists."""
    if version(conn) != V5:
        raise MigrationError(f"Expected a v5 database (user_version {V5}), found user_version {version(conn)}")
    links = conn.execute("SELECT COUNT(*) FROM identity_links").fetchone()[0]
    if links:
        raise MigrationError(
            f"{links} identity link(s) exist and cannot be kept in v4. Restore the backup made before the v5 "
            "migration instead."
        )
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DROP TABLE identity_links")
        conn.execute(f"PRAGMA user_version = {V4}")
        _check_integrity(conn, "the rolled-back database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ["Removed the identity links table."]


_V6_TABLES = ("behaviour_segments", "session_work_regions", "work_regions")  # children first
_V6_OBJECTS = f"""
CREATE TABLE work_regions (
    id INTEGER PRIMARY KEY,
    zone_id INTEGER NOT NULL REFERENCES zones(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    kind TEXT NOT NULL,
    polygon TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT ({_NOW}),
    updated_at TEXT NOT NULL DEFAULT ({_NOW}),
    UNIQUE (zone_id, name)
);
CREATE INDEX work_regions_by_zone ON work_regions (zone_id, position);
CREATE TABLE session_work_regions (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    session_zone_id INTEGER NOT NULL REFERENCES session_zones(id) ON DELETE CASCADE,
    region_id INTEGER REFERENCES work_regions(id) ON DELETE SET NULL,
    position INTEGER NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    polygon TEXT NOT NULL
);
CREATE INDEX session_work_regions_by_session ON session_work_regions (session_id);
CREATE TABLE behaviour_segments (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seg_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    behaviour TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    evidence REAL NOT NULL DEFAULT 0,
    detail TEXT NOT NULL DEFAULT '{{}}',
    PRIMARY KEY (session_id, seg_no)
);
CREATE INDEX behaviour_segments_by_track ON behaviour_segments (session_id, track_id);
"""


def migrate_to_v6(conn: sqlite3.Connection) -> list[str]:
    """Run inside one transaction. Returns notes for the operator."""
    if version(conn) != V5:
        raise MigrationError(f"Expected a v5 database (user_version {V5}), found user_version {version(conn)}")
    clashes = [t for t in _V6_TABLES if t in _tables(conn)]
    if clashes:
        raise MigrationError(f"Tables already exist: {', '.join(clashes)}")
    conn.execute("BEGIN IMMEDIATE")
    try:
        for statement in _split(_V6_OBJECTS):
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {V6}")
        _check_integrity(conn, "the migrated database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ["Added work regions (machine panels, benches, keyboards inside zones) and behaviour periods."]


def rollback_v6(conn: sqlite3.Connection) -> list[str]:
    """Undo migrate_to_v6 inside one transaction. Refuses once any work region or behaviour period exists."""
    if version(conn) != V6:
        raise MigrationError(f"Expected a v6 database (user_version {V6}), found user_version {version(conn)}")
    regions = conn.execute("SELECT COUNT(*) FROM work_regions").fetchone()[0]
    periods = conn.execute("SELECT COUNT(*) FROM behaviour_segments").fetchone()[0]
    if regions or periods:
        raise MigrationError(
            f"{regions} work region(s) and {periods} behaviour period(s) exist and cannot be kept in v5. "
            "Restore the backup made before the v6 migration instead."
        )
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table in _V6_TABLES:
            conn.execute(f"DROP TABLE {table}")
        conn.execute(f"PRAGMA user_version = {V5}")
        _check_integrity(conn, "the rolled-back database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ["Removed the work region and behaviour tables."]


_V7_TABLES = ("object_interactions", "session_objects")
_V7_OBJECTS = """
CREATE TABLE session_objects (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    object_no INTEGER NOT NULL,
    label TEXT NOT NULL,
    category TEXT NOT NULL,
    box TEXT NOT NULL,
    first_s REAL NOT NULL,
    last_s REAL NOT NULL,
    sightings INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, object_no)
);
CREATE TABLE object_interactions (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seg_no INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    object_no INTEGER,
    label TEXT NOT NULL,
    category TEXT NOT NULL,
    kind TEXT NOT NULL,
    description TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    evidence REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, seg_no)
);
CREATE INDEX object_interactions_by_track ON object_interactions (session_id, track_id);
"""


def migrate_to_v7(conn: sqlite3.Connection) -> list[str]:
    """Run inside one transaction. Returns notes for the operator."""
    if version(conn) != V6:
        raise MigrationError(f"Expected a v6 database (user_version {V6}), found user_version {version(conn)}")
    clashes = [t for t in _V7_TABLES if t in _tables(conn)]
    if clashes:
        raise MigrationError(f"Tables already exist: {', '.join(clashes)}")
    conn.execute("BEGIN IMMEDIATE")
    try:
        for statement in _split(_V7_OBJECTS):
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {V7}")
        _check_integrity(conn, "the migrated database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ["Added automatic objects and person-object interactions."]


def rollback_v7(conn: sqlite3.Connection) -> list[str]:
    """Undo migrate_to_v7 inside one transaction. Refuses once any object or interaction is recorded."""
    if version(conn) != V7:
        raise MigrationError(f"Expected a v7 database (user_version {V7}), found user_version {version(conn)}")
    objects = conn.execute("SELECT COUNT(*) FROM session_objects").fetchone()[0]
    interactions = conn.execute("SELECT COUNT(*) FROM object_interactions").fetchone()[0]
    if objects or interactions:
        raise MigrationError(
            f"{objects} object(s) and {interactions} interaction(s) are recorded and cannot be kept in v6. "
            "Restore the backup made before the v7 migration instead."
        )
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table in _V7_TABLES:
            conn.execute(f"DROP TABLE {table}")
        conn.execute(f"PRAGMA user_version = {V6}")
        _check_integrity(conn, "the rolled-back database")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return ["Removed the object and interaction tables."]


def _move_to_legacy(conn: sqlite3.Connection, table: str) -> str:
    """Copy a table to legacy_<table> (no foreign keys), record its definition, drop it."""
    original = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()[0]
    indexes = [
        r[0]
        for r in conn.execute("SELECT sql FROM sqlite_master WHERE type = 'index' AND tbl_name = ? AND sql IS NOT NULL", (table,))
    ]
    rows = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    conn.execute(f"CREATE TABLE legacy_{table} AS SELECT * FROM {table}")
    if conn.execute(f"SELECT COUNT(*) FROM legacy_{table}").fetchone()[0] != rows:
        raise MigrationError(f"Copying {table} lost rows")
    conn.execute(
        "INSERT INTO legacy_catalog VALUES (?, ?, ?, ?, ?)",
        (table, original, "".join(f"{sql};\n" for sql in indexes), rows, datetime.now(timezone.utc).isoformat(timespec="seconds")),
    )
    conn.execute(f"DROP TABLE {table}")  # its indexes go with it
    return f"Moved {table} ({rows} rows) to legacy_{table}."


def _restore_from_legacy(conn: sqlite3.Connection, entry: sqlite3.Row) -> str:
    """Undo _move_to_legacy for one legacy_catalog entry, keeping every row."""
    table = entry["name"]
    conn.execute(entry["original_sql"])
    columns = ", ".join(f'"{c}"' for c in _columns(conn, f"legacy_{table}"))
    conn.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM legacy_{table}")
    index_sql = entry["index_sql"].strip()
    for statement in _split(index_sql if not index_sql or index_sql.endswith(";") else index_sql + ";"):
        conn.execute(statement)
    conn.execute(f"DROP TABLE legacy_{table}")
    conn.execute("DELETE FROM legacy_catalog WHERE name = ?", (table,))
    return f"Restored {table} from legacy_{table}."


def upgrade(conn: sqlite3.Connection, target: int = LATEST) -> list[str]:
    """Apply every pending migration up to target, in order (each in its own transaction)."""
    notes = []
    if version(conn) == V1:
        notes += migrate_to_v2(conn)
    if version(conn) == V2 and target >= V3:
        notes += migrate_to_v3(conn)
    if version(conn) == V3 and target >= V4:
        notes += migrate_to_v4(conn)
    if version(conn) == V4 and target >= V5:
        notes += migrate_to_v5(conn)
    if version(conn) == V5 and target >= V6:
        notes += migrate_to_v6(conn)
    if version(conn) == V6 and target >= V7:
        notes += migrate_to_v7(conn)
    if version(conn) != target:
        raise MigrationError(f"Database is at version {version(conn)}; this program migrates up to {target}")
    return notes


def rollback_latest(conn: sqlite3.Connection) -> list[str]:
    """Undo the newest migration only."""
    current = version(conn)
    if current == V7:
        return rollback_v7(conn)
    if current == V6:
        return rollback_v6(conn)
    if current == V5:
        return rollback_v5(conn)
    if current == V4:
        return rollback_v4(conn)
    if current == V3:
        return rollback_v3(conn)
    if current == V2:
        return rollback_v2(conn)
    raise MigrationError(f"Nothing to roll back at user_version {current}")


def _split(script: str) -> list[str]:
    """Split SQL into complete statements (trigger bodies contain semicolons)."""
    statements, current = [], ""
    for line in script.splitlines(keepends=True):
        current += line
        if sqlite3.complete_statement(current):
            if current.strip():
                statements.append(current.strip())
            current = ""
    if current.strip():
        raise MigrationError(f"Incomplete SQL statement: {current[:80]}")
    return statements


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="the database file to change")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rollback", action="store_true", help="undo the newest version")
    action.add_argument("--status", action="store_true", help="only show the version and row counts")
    parser.add_argument("--confirm-real", action="store_true", help="required to change the app's own database")
    args = parser.parse_args(argv)
    path = args.path.resolve()

    if args.status:
        conn = _connect(path)
        try:
            print(f"{path}: user_version {version(conn)}")
            for table, count in row_counts(conn).items():
                print(f"  {table:20} {count}")
        finally:
            conn.close()
        return 0

    from sentinel import config  # only to recognize the app's own database

    if path == Path(config.DB_PATH).resolve() and not args.confirm_real:
        parser.error("this is the app's own database: stop the app and the camera service, then add --confirm-real")
    if Path(f"{path}-wal").exists() and Path(f"{path}-wal").stat().st_size:
        parser.error(f"{path.name} has unwritten changes in its WAL file; close every program that uses it first")
    try:
        conn = _connect(path)
        try:
            _check_not_in_use(conn)
            if not args.rollback and version(conn) == LATEST:
                print(f"{path.name} is already at the latest version ({LATEST}); nothing to do.")
                return 0
        finally:
            conn.close()
        saved = backup(path)
        print(f"Backup: {saved} (integrity and row counts verified)")
        conn = _connect(path)
        try:
            notes = rollback_latest(conn) if args.rollback else upgrade(conn)
            print(f"{path.name} is now at user_version {version(conn)}")
        finally:
            conn.close()
    except MigrationError as exc:
        print(f"Stopped, nothing changed: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(" -", note)
    print(f"To undo: replace {path.name} with the backup, or run with --rollback" if not args.rollback else "Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
