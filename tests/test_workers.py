"""Unit test for the worker storage methods, on temporary databases only.

Run from the project folder: python tests/test_workers.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.storage import migrate  # noqa: E402
from sentinel.storage.database import WORKER_CODE_MAX, WORKER_NAME_MAX, Database, WorkerError  # noqa: E402

failures: list[str] = []


def check(label: str, ok: bool) -> None:
    print(("ok   " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def refused(label: str, action, expected_text: str) -> None:
    try:
        action()
    except WorkerError as exc:
        check(f"{label} (message: {exc})", expected_text.lower() in str(exc).lower())
    else:
        check(f"{label}: was accepted", False)


def v2_database(folder: Path) -> Database:
    db = Database(folder / "workers.db")
    if db.schema_version() < migrate.V2:
        conn = sqlite3.connect(db.path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            migrate.migrate_to_v2(conn)
        finally:
            conn.close()
    return db


def check_worker_methods(db: Database) -> None:
    mirza = db.add_worker("  Mirza  ", " 1234 ")
    keerthana = db.add_worker("Keerthana", "12345")
    workers = db.list_workers()
    check("add: names and IDs trimmed, listed by name", [(w.name, w.code) for w in workers] == [("Keerthana", "12345"), ("Mirza", "1234")])
    check("add: active, with added/changed times", all(w.active and w.created_at and w.updated_at for w in workers))

    refused("add: empty name refused", lambda: db.add_worker("  ", "9"), "name")
    refused("add: empty worker ID refused", lambda: db.add_worker("Arun", " "), "worker ID")
    refused("add: long name refused", lambda: db.add_worker("A" * (WORKER_NAME_MAX + 1), "9"), "too long")
    refused("add: long worker ID refused", lambda: db.add_worker("Arun", "9" * (WORKER_CODE_MAX + 1)), "too long")
    refused("add: same name in other case refused", lambda: db.add_worker("mirza", "9"), "already a worker named Mirza")
    refused("add: same worker ID refused", lambda: db.add_worker("Arun", "1234"), "already belongs to Mirza")
    refused("add: same letters in another case refused", lambda: (db.add_worker("Arun", "w-1"), db.add_worker("Bala", "W-1")), "already belongs to Arun")
    arun = next(w.id for w in db.list_workers() if w.name == "Arun")
    check("refused changes added nothing", len(db.list_workers()) == 3)

    before = db.get_worker(mirza)
    db.update_worker(mirza, "Mirza", "1234")
    check("update: saving unchanged values changes nothing", db.get_worker(mirza) == before)
    db.update_worker(mirza, "Mirza Baig", "W001")
    after = db.get_worker(mirza)
    check("update: name and worker ID changed", (after.name, after.code) == ("Mirza Baig", "W001"))
    check("update: added time kept", after.created_at == before.created_at)
    refused("update: another worker's ID refused", lambda: db.update_worker(keerthana, "Keerthana", "w001"), "already belongs to Mirza Baig")
    refused("update: another worker's name refused", lambda: db.update_worker(keerthana, "MIRZA BAIG", "12345"), "already a worker named")
    check("update: refused change left the worker as it was", (db.get_worker(keerthana).name, db.get_worker(keerthana).code) == ("Keerthana", "12345"))

    before_k = db.get_worker(keerthana)
    db.set_worker_active(keerthana, False)
    archived = db.get_worker(keerthana)
    check("archive: hidden from the normal list", keerthana not in [w.id for w in db.list_workers()])
    check("archive: listed with archived workers", keerthana in [w.id for w in db.list_workers(include_archived=True)])
    check("archive: name, ID and added time kept", (archived.name, archived.code, archived.created_at, archived.active) == (before_k.name, before_k.code, before_k.created_at, False))
    refused("archive: an archived worker's ID stays reserved", lambda: db.add_worker("Kavya", "12345"), "(archived)")
    db.set_worker_active(keerthana, True)
    check("restore: back in the normal list", keerthana in [w.id for w in db.list_workers()])

    db.delete_worker(arun)
    check("delete: worker removed", db.get_worker(arun) is None and len(db.list_workers(include_archived=True)) == 2)
    check("delete: other workers untouched", {w.id for w in db.list_workers()} == {mirza, keerthana})
    refused("update of a deleted worker refused", lambda: db.update_worker(arun, "Arun", "w-1"), "no longer exists")
    refused("archive of a deleted worker refused", lambda: db.set_worker_active(arun, False), "no longer exists")
    refused("delete of a deleted worker refused", lambda: db.delete_worker(arun), "no longer exists")


def check_database_versions(folder: Path) -> None:
    fresh = Database(folder / "new.db")
    check("a brand-new database is created at the latest version", fresh.schema_version() == migrate.LATEST)
    with closing(sqlite3.connect(fresh.path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    check("a brand-new database has the tables the app uses", {"cameras", "zones", "workers", "sessions", "zone_visits", "identity_links", "work_regions", "behaviour_segments"} <= tables)
    check("a brand-new database has no retired tables", not {"shifts", "assignments", "station_hours", "station_totals"} & tables)
    check("opening it again keeps the latest version", Database(fresh.path).schema_version() == migrate.LATEST)

    old = folder / "old.db"
    with closing(sqlite3.connect(old)) as conn, conn:  # an existing database in the original layout, with a worker
        conn.execute("CREATE TABLE workers (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, code TEXT NOT NULL DEFAULT '')")
        conn.execute("INSERT INTO workers (name, code) VALUES ('Mirza', '1234')")
    db = Database(old)
    check("an existing database is not migrated on opening", db.schema_version() == migrate.V1)
    check("its workers are untouched", db.load_workers() == [{"id": 1, "name": "Mirza", "code": "1234"}])
    check("no backups are made on opening", not (folder / "backups").exists())


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        check_worker_methods(v2_database(Path(tmp)))
    with tempfile.TemporaryDirectory() as tmp:
        check_database_versions(Path(tmp))
    print("RESULT:", "PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
