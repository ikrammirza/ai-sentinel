"""Unit test: several independent zones in the same camera view, each with its own settings and work
regions, through storage, session copies and the zone engine. Also the v6 migration. Temporary
databases only.

A video is analysed with the zones of the camera chosen for it, so "several zones in one video" means
several zones on that camera. Run from the project folder: python tests/test_multizone.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config  # noqa: E402
from sentinel.monitoring.session import work_regions  # noqa: E402
from sentinel.storage import migrate  # noqa: E402
from sentinel.storage.database import BehaviourRecord, Database, SegmentRecord, ZoneError  # noqa: E402
from sentinel.zones.engine import EventEngine, ZoneDef  # noqa: E402

LEFT = [(0.0, 0.5), (0.4, 0.5), (0.4, 1.0), (0.0, 1.0)]
RIGHT = [(0.6, 0.5), (1.0, 0.5), (1.0, 1.0), (0.6, 1.0)]
MIDDLE = [(0.3, 0.5), (0.7, 0.5), (0.7, 1.0), (0.3, 1.0)]  # overlaps both
PANEL = [(0.1, 0.2), (0.3, 0.2), (0.3, 0.4), (0.1, 0.4)]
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


def new_camera(db: Database, name: str) -> int:
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute("INSERT INTO cameras (name) VALUES (?)", (name,))
        return conn.execute("SELECT id FROM cameras WHERE name = ?", (name,)).fetchone()[0]


def check_independent_zones(db: Database) -> None:
    cam = new_camera(db, "Uploads only")
    other_cam = new_camera(db, "Camera 2")
    ana, ravi = db.add_worker("Ana", "W1"), db.add_worker("Ravi", "W2")
    cnc = db.save_zone(cam, None, "CNC 1", LEFT, "#FFC800", "machine_tending")
    bench = db.save_zone(cam, None, "Bench", RIGHT, "#00B4FF", "hands_on")
    desk = db.save_zone(cam, None, "Design desk", MIDDLE, "#3DDC97", "computer_work")
    db.set_zone_workers(cnc, [ana])
    db.set_zone_workers(bench, [ravi])
    zones = {z.name: z for z in db.list_zones(cam)}
    check("three zones on one camera, in the order drawn", [z.name for z in db.list_zones(cam)] == ["CNC 1", "Bench", "Design desk"])
    check("each zone keeps its own profile", [zones[n].work_profile for n in ("CNC 1", "Bench", "Design desk")]
          == ["machine_tending", "hands_on", "computer_work"])
    check("each zone keeps its own workers", (zones["CNC 1"].worker_ids, zones["Bench"].worker_ids, zones["Design desk"].worker_ids)
          == ((ana,), (ravi,), ()))
    check("overlapping zones are allowed", zones["Design desk"].points == MIDDLE)
    check("another camera is unaffected", db.list_zones(other_cam) == [])

    before = {z.id: z for z in db.list_zones(cam)}
    db.save_zone(cam, bench, "Bench A", [(0.6, 0.4), (1.0, 0.4), (1.0, 1.0)], "#FF4D6A", "machine_tending")
    after = {z.id: z for z in db.list_zones(cam)}
    check("editing one zone leaves the others exactly as they were", after[cnc] == before[cnc] and after[desk] == before[desk])
    check("the edited zone changed in place (same id, workers kept)", after[bench].name == "Bench A" and after[bench].worker_ids == (ravi,))

    # Work regions belong to one zone each.
    panel = db.save_work_region(cnc, None, "Control panel", "machine_panel", PANEL)
    db.save_work_region(cnc, None, "Door", "machine_load", [(0.0, 0.1), (0.1, 0.1), (0.1, 0.3)])
    db.save_work_region(bench, None, "Control panel", "bench", [(0.7, 0.3), (0.9, 0.3), (0.9, 0.5)])
    check("the same region name is allowed in another zone",
          [r.name for r in db.list_work_regions(bench)] == ["Control panel"])
    check("a zone lists only its own regions", [r.name for r in db.list_work_regions(cnc)] == ["Control panel", "Door"])
    check("camera_work_regions lists every zone's regions", len(db.camera_work_regions(cam)) == 3)
    refused("duplicate region name in one zone", lambda: db.save_work_region(cnc, None, "control PANEL", "bench", PANEL), "already has")
    refused("unknown region kind", lambda: db.save_work_region(cnc, None, "X", "toaster", PANEL), "kind")
    refused("two corners", lambda: db.save_work_region(cnc, None, "X", "bench", PANEL[:2]), "at least 3")
    refused("non-English name", lambda: db.save_work_region(cnc, None, "पैनल", "bench", PANEL), "plain English")
    refused("a region cannot be moved to another zone by id", lambda: db.save_work_region(bench, panel, "P", "bench", PANEL), "no longer exists")
    db.save_work_region(cnc, panel, "Main panel", "machine_panel", PANEL)
    check("editing a region keeps its id", [r.id for r in db.list_work_regions(cnc) if r.name == "Main panel"] == [panel])

    # A video session copies every zone with its own regions.
    session = db.create_video_session(cam, "clip.mp4", "clip.mp4")
    db.begin_video_session(session, 25.0, 1920, 1080, 10.0)
    copied = db.session_zones(session)
    regions = db.session_work_regions(session)
    check("the session copies all three zones", [z.name for z in copied] == ["CNC 1", "Bench A", "Design desk"])
    by_zone = {z.name: [r.name for r in regions if r.session_zone_id == z.id] for z in copied}
    check("each copied zone has its own regions", by_zone == {"CNC 1": ["Main panel", "Door"], "Bench A": ["Control panel"], "Design desk": []})
    built = work_regions(copied, regions)
    check("regions for the behaviour monitor carry their zone's colour and profile",
          {(r.name, r.color_hex, r.work_profile) for r in built if r.zone_id == str(copied[0].id)}
          == {("Main panel", "#FFC800", "machine_tending"), ("Door", "#FFC800", "machine_tending")})

    db.save_work_region(cnc, None, "Later", "bench", PANEL)
    check("regions added later do not change a session that started", len(db.session_work_regions(session)) == 3)

    db.delete_zone(bench)
    check("deleting a zone removes its regions only", [r.name for r in db.camera_work_regions(cam)] == ["Main panel", "Door", "Later"])
    check("the session keeps its copy of the deleted zone's region", len(db.session_work_regions(session)) == 3)

    # Behaviour periods are stored per session and removed with it.
    db.save_session_progress(session, 5.0, 1, 10.0, [], [SegmentRecord(1, 1, "", 0.0, 5.0)], [], [], [],
                             [BehaviourRecord(1, 1, "phone_call", 0.0, 3.0, 0.8, {"phone_seen": 1})])
    db.save_session_progress(session, 6.0, 1, 10.0, [], [], [], [], [],
                             [BehaviourRecord(1, 1, "phone_call", 0.0, 4.0, 0.9, {"phone_seen": 2})])
    facts = db.session_facts(session)
    check("an open behaviour period saved again replaces the old copy",
          [(b["behaviour"], b["end_s"], b["detail"]) for b in facts["behaviours"]] == [("phone_call", 4.0, {"phone_seen": 2})])
    db.set_session_status(session, "finished")
    db.delete_session(session)
    with closing(sqlite3.connect(db.path)) as conn:
        left = [conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("behaviour_segments", "session_work_regions")]
    check("deleting the session removes its behaviour periods and region copies", left == [0, 0])


def check_engine_counts_each_zone(snapshots: Path) -> None:
    zones = [ZoneDef("a", "Left", LEFT), ZoneDef("b", "Right", RIGHT), ZoneDef("c", "Middle", MIDDLE)]
    engine = EventEngine(zones, transition_frames=1, lost_timeout_s=2.0, snapshot_dir=snapshots)
    frame = np.zeros((100, 100, 3), np.uint8)

    def person(track_id, x):  # feet at (x, 90)
        return {"label": "PERSON", "track_id": track_id, "bbox": (x - 5, 40, x + 5, 90), "confidence": 0.9}

    for step in range(20):  # person 1 walks from left to right; person 2 stays in the middle
        t = step * 0.5
        engine.update([person(1, 10 + step * 4.5), person(2, 50)], t, frame)
    engine.finalize(10.0)
    visits = [(v.track_id, v.zone_name) for v in engine.visits]
    check("a person walking across visits each zone in turn", [z for tid, z in visits if tid == 1] == ["Left", "Middle", "Right"])
    check("a person standing in the overlap counts only in the zone around them", [z for tid, z in visits if tid == 2] == ["Middle"])
    check("visits of different zones overlap in time where zones overlap",
          any(v.zone_name == "Left" and w.zone_name == "Middle" and v.track_id == w.track_id == 1 and w.entry_s < v.exit_s
              for v in engine.visits for w in engine.visits))


def check_v6_migration(folder: Path) -> None:
    path = folder / "v5.db"
    db = Database(path)
    cam = new_camera(db, "Camera 1")
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        migrate.rollback_v7(conn)  # a new database is at the latest version; step back to v5 with data in it
        migrate.rollback_v6(conn)
        check("rollback to v5 on a database without regions", migrate.version(conn) == migrate.V5)
    zone = db.save_zone(cam, None, "Press", LEFT, "#FFC800", "machine_tending")
    session = db.create_video_session(cam, "a.mp4", "a.mp4")
    db.begin_video_session(session, 25.0, 640, 360, 4.0)
    check("at v5: sessions have no work regions and no behaviour facts",
          db.session_work_regions(session) == [] and db.session_facts(session)["behaviours"] == [])
    db.save_session_progress(session, 1.0, 0, 0.0, [], [], [], [], [], None)  # what the v5 runner does
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        migrate.upgrade(conn, migrate.V6)
        check("upgrade from v5 reaches v6", migrate.version(conn) == migrate.V6)
    check("zones and sessions are kept", [z.name for z in db.list_zones(cam)] == ["Press"] and db.get_session(session) is not None)
    db.save_work_region(zone, None, "Panel", "machine_panel", PANEL)
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            migrate.rollback_v6(conn)
            check("rollback refused while work regions exist", False)
        except migrate.MigrationError:
            check("rollback refused while work regions exist", migrate.version(conn) == migrate.V6)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        check_independent_zones(Database(Path(tmp) / "zones.db"))
    with tempfile.TemporaryDirectory() as tmp:
        check_engine_counts_each_zone(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        check_v6_migration(Path(tmp))
    check("the work region kinds have labels", all(config.WORK_REGION_KINDS.values()))
    print("RESULT:", "PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
