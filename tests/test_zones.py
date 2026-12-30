"""Unit test for zone storage and worker assignments, on temporary databases only.

Run from the project folder: python tests/test_zones.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.storage import migrate  # noqa: E402
from sentinel.storage.database import Database, ZoneError  # noqa: E402

SQUARE = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]
failures: list[str] = []


def check(label: str, ok: bool) -> None:
    print(("ok   " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def refused(label: str, action, expected_text: str) -> None:
    try:
        action()
    except ZoneError as exc:
        check(f"{label} (message: {exc})", expected_text.lower() in str(exc).lower())
    else:
        check(f"{label}: was accepted", False)


def camera(db: Database, name: str) -> int:
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute("INSERT INTO cameras (name) VALUES (?)", (name,))
        return conn.execute("SELECT id FROM cameras WHERE name = ?", (name,)).fetchone()[0]


def check_zone_methods(db: Database) -> None:
    check("a new database is at the latest version", db.schema_version() == migrate.LATEST)
    hall, yard = camera(db, "Hall"), camera(db, "Yard")
    check("all_cameras lists cameras without an address", [c.name for c in db.all_cameras()] == ["Hall", "Yard"])

    lathe = db.save_zone(hall, None, " Lathe  1 ", SQUARE, "#3DDC97", "machine_tending")
    bench = db.save_zone(hall, None, "Bench", SQUARE, "#00B4FF", "hands_on")
    zones = db.list_zones(hall)
    check("add: listed in the order added, name tidied", [(z.name, z.position) for z in zones] == [("Lathe 1", 0), ("Bench", 1)])
    check("add: polygon, colour and profile stored", (zones[0].points, zones[0].color, zones[0].work_profile) == (SQUARE, "#3DDC97", "machine_tending"))
    db.save_zone(yard, None, "Bench", SQUARE, "#00B4FF", "hands_on")
    check("the same name is allowed on another camera", len(db.list_zones(yard)) == 1)

    refused("empty name refused", lambda: db.save_zone(hall, None, " ", SQUARE, "#000000", "hands_on"), "name")
    refused("same name on the same camera refused", lambda: db.save_zone(hall, None, "bench", SQUARE, "#000000", "hands_on"), "already has a zone named")
    refused("non-English letters refused", lambda: db.save_zone(hall, None, "Zoné", SQUARE, "#000000", "hands_on"), "plain English")
    refused("two corners refused", lambda: db.save_zone(hall, None, "Tiny", SQUARE[:2], "#000000", "hands_on"), "at least 3")
    refused("bad colour refused", lambda: db.save_zone(hall, None, "Tiny", SQUARE, "red", "hands_on"), "colour")
    refused("unknown profile refused", lambda: db.save_zone(hall, None, "Tiny", SQUARE, "#000000", "office"), "work profile")
    refused("unknown camera refused", lambda: db.save_zone(999, None, "Tiny", SQUARE, "#000000", "hands_on"), "camera no longer exists")
    check("refused changes added nothing", len(db.list_zones(hall)) == 2)

    mirza = db.add_worker("Mirza", "1234")
    keerthana = db.add_worker("Keerthana", "12345")
    db.set_zone_workers(lathe, [mirza, keerthana])
    check("assign: workers stored", db.get_zone(lathe).worker_ids == tuple(sorted((mirza, keerthana))))
    moved = [(0.2, 0.2), (0.9, 0.2), (0.9, 0.9)]
    db.save_zone(hall, lathe, "Lathe 2", moved, "#FF4D6A", "hands_on")
    after = db.get_zone(lathe)
    check("edit in place: same id, new values", (after.id, after.name, after.points, after.color, after.work_profile) == (lathe, "Lathe 2", moved, "#FF4D6A", "hands_on"))
    check("edit in place: assignments kept", after.worker_ids == tuple(sorted((mirza, keerthana))))
    check("worker_zone_names", db.worker_zone_names() == {mirza: ["Hall: Lathe 2"], keerthana: ["Hall: Lathe 2"]})

    db.set_worker_active(keerthana, False)
    db.set_zone_workers(lathe, [mirza, keerthana])
    check("an archived worker already assigned may stay", keerthana in db.get_zone(lathe).worker_ids)
    refused("an archived worker cannot be newly assigned", lambda: db.set_zone_workers(bench, [keerthana]), "archived")
    refused("an unknown worker cannot be assigned", lambda: db.set_zone_workers(bench, [999]), "no longer exists")
    db.set_zone_workers(lathe, [mirza])
    check("unassign: removed", db.get_zone(lathe).worker_ids == (mirza,))

    db.delete_worker(mirza)
    check("deleting a worker removes their assignments", db.get_zone(lathe).worker_ids == ())
    archer = db.add_worker("Arun", "W-1")
    db.set_zone_workers(bench, [archer])
    db.delete_zone(bench)
    check("delete zone: gone", db.get_zone(bench) is None and [z.name for z in db.list_zones(hall)] == ["Lathe 2"])
    with closing(sqlite3.connect(db.path)) as conn:
        left = conn.execute("SELECT COUNT(*) FROM zone_workers WHERE zone_id = ?", (bench,)).fetchone()[0]
    check("delete zone: its assignments are removed too", left == 0)
    check("delete zone: the worker stays", db.get_worker(archer) is not None)
    refused("editing a deleted zone refused", lambda: db.save_zone(hall, bench, "Bench", SQUARE, "#000000", "hands_on"), "no longer exists")
    refused("assigning to a deleted zone refused", lambda: db.set_zone_workers(bench, [archer]), "no longer exists")
    refused("deleting a deleted zone refused", lambda: db.delete_zone(bench), "no longer exists")

    saved = db.load_zones("Hall")
    check("load_zones (main page and camera service) still works", [z["name"] for z in saved] == ["Lathe 2"])


def check_v3_migration(folder: Path) -> None:
    """A v2 database with zones: migrate to v3 and back, keeping every zone."""
    path = folder / "v2.db"
    db = Database(path)
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        while migrate.version(conn) > migrate.V3:  # a new database is at the latest version
            migrate.rollback_latest(conn)
        migrate.rollback_v3(conn)  # step back to v2 for the test
        check("rollback to v2 on an empty database", migrate.version(conn) == migrate.V2)
        conn.execute("INSERT INTO cameras (name) VALUES ('Camera 1')")
        for position, name in enumerate(("Restricted Zone A", "Zone 2")):
            conn.execute(
                "INSERT INTO zones (camera_id, position, name, zone_type, polygon, color, loiter_s, work_type) "
                "VALUES (1, ?, ?, 'restricted', '[[0.1,0.1],[0.5,0.1],[0.5,0.5]]', '#FF4D6A', 10, 'machine')",
                (position, name),
            )
        before = [tuple(r) for r in conn.execute("SELECT camera_id, position, name, polygon, work_profile FROM zones ORDER BY position")]
        check("v2 trigger still sets the profile from the work type", [r[4] for r in before] == ["machine_tending"] * 2)
        migrate.migrate_to_v3(conn)
        after = [tuple(r) for r in conn.execute("SELECT camera_id, position, name, polygon, work_profile FROM zones ORDER BY position")]
        check("v3: every zone kept with its values", after == before and migrate.version(conn) == migrate.V3)
        check("v3: zones have ids", [r[0] for r in conn.execute("SELECT id FROM zones ORDER BY position")] == [1, 2])
    zone = Database(path).list_zones(1)[0]
    Database(path).set_zone_workers(zone.id, [Database(path).add_worker("Mirza", "1234")])
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            migrate.rollback_v3(conn)
            check("rollback refused while assignments exist", False)
        except migrate.MigrationError:
            check("rollback refused while assignments exist", migrate.version(conn) == migrate.V3)
        conn.execute("DELETE FROM zone_workers")
        migrate.rollback_v3(conn)
        back = [tuple(r) for r in conn.execute("SELECT camera_id, position, name, polygon, work_profile FROM zones ORDER BY position")]
        check("rollback: zones back in the v2 layout", back == before and migrate.version(conn) == migrate.V2)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        check_zone_methods(Database(Path(tmp) / "zones.db"))
    with tempfile.TemporaryDirectory() as tmp:
        check_v3_migration(Path(tmp))
    print("RESULT:", "PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
