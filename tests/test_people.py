"""Checks for identity carry-over: find_continuations (monitoring/people.py) and
Database.carry_identities, on a temporary database only.

Run from the project folder: python tests/test_people.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.monitoring.people import find_continuations  # noqa: E402
from sentinel.storage.database import Database, SegmentRecord, TrackRecord  # noqa: E402

BOX = [100, 100, 150, 300]  # 200 px tall: the distance limit at 0.75 is 150 px


def track(first, last, first_box=BOX, last_box=BOX):
    return {"first_s": first, "first_box": list(first_box), "last_s": last, "last_box": list(last_box)}


def check_find_continuations() -> None:
    near = [120, 100, 170, 300]
    far = [500, 100, 550, 300]
    # Lost, then found again close by within the gap.
    assert find_continuations({1: track(0, 10), 2: track(12, 20, first_box=near)}, 5.0, 0.75) == [(1, 2, 10)]
    # Chains carry on, in time order.
    tracks = {1: track(0, 10), 2: track(12, 20), 3: track(23, 30)}
    assert find_continuations(tracks, 5.0, 0.75) == [(1, 2, 10), (2, 3, 20)]
    # Too late, too far, or seen at the same time: not the same person.
    assert find_continuations({1: track(0, 10), 2: track(16, 20)}, 5.0, 0.75) == []
    assert find_continuations({1: track(0, 10), 2: track(12, 20, first_box=far)}, 5.0, 0.75) == []
    assert find_continuations({1: track(0, 10), 2: track(9, 20)}, 5.0, 0.75) == []
    # Ambiguous: two people appear where one was lost, or one appears where two were lost.
    assert find_continuations({1: track(0, 10), 2: track(11, 20), 3: track(12, 20)}, 5.0, 0.75) == []
    assert find_continuations({1: track(0, 10), 2: track(0, 9), 3: track(12, 20)}, 5.0, 0.75) == []


def check_carry_identities() -> None:
    with tempfile.TemporaryDirectory() as folder:
        db = Database(Path(folder) / "people.db")
        with db._connect() as conn:
            camera_id = db._camera_id(conn, "Camera 1")
        asha, bilal = db.add_worker("Asha", "W001"), db.add_worker("Bilal", "W002")
        session = db.create_video_session(camera_id, "clip.mp4", str(Path(folder) / "clip.mp4"))
        visible = {1: (0, 10), 2: (12, 20), 3: (23, 30), 4: (0, 30), 5: (12, 20), 6: (0, 10), 7: (12, 20), 8: (11, 25)}
        db.save_session_progress(
            session, 30, 0, 0,
            [TrackRecord(t, a, b) for t, (a, b) in visible.items()],
            [SegmentRecord(n, t, "", a, b) for n, (t, (a, b)) in enumerate(visible.items(), start=1)],
            [], [], [],
        )
        db.assign_track(session, 1, asha)

        # Asha's track 1 continues as 2 and then 3.
        made = db.carry_identities(session, [(1, 2, 10.0), (2, 3, 20.0)])
        assert [(t, w) for t, w, _ in made] == [(2, asha), (3, asha)], made
        links = {link.track_id: link for link in db.track_links(session)}
        assert links[2].source == "handover" and links[2].worker_id == asha and links[2].status == "confirmed"
        assert links[3].note == "Carried over from Person 2"
        # Running it again changes nothing.
        assert db.carry_identities(session, [(1, 2, 10.0), (2, 3, 20.0)]) == []

        # Never over an operator's choice, also not after an unassignment.
        db.unassign_track(session, 3)
        assert db.carry_identities(session, [(2, 3, 20.0)]) == []
        assert 3 not in {link.track_id for link in db.track_links(session)}

        # "Not a worker" and unidentified tracks carry nothing.
        db.assign_track(session, 4, None)
        assert db.carry_identities(session, [(4, 5, 30.0)]) == []

        # Never when the worker is in view as another person at the same time.
        db.assign_track(session, 6, bilal)
        db.assign_track(session, 8, bilal)  # Bilal is also track 8, in view during 11-25 s
        assert db.carry_identities(session, [(6, 7, 10.0)]) == []


def main() -> int:
    check_find_continuations()
    check_carry_identities()
    print("All identity carry-over checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
