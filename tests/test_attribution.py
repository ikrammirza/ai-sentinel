"""Checks for worker zone time (sentinel/monitoring/attribution.py) and intervals.merge.

Run:  python tests/test_attribution.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.intervals import merge  # noqa: E402
from sentinel.monitoring.attribution import (  # noqa: E402
    ENTRY_IDENTITY_STARTS,
    ENTRY_SEEN_INSIDE,
    ENTRY_WALKED_IN,
    EXIT_IDENTITY_ENDS,
    EXIT_LEFT,
    EXIT_LOST,
    EXIT_SESSION_ENDED,
    EXIT_STILL_INSIDE,
    EXIT_UNRECORDED,
    IDENTIFIED,
    NOT_A_WORKER,
    STATUS_INSIDE,
    STATUS_OUTSIDE,
    STATUS_SESSION_ENDED,
    STATUS_UNRECORDED,
    UNIDENTIFIED,
    attribute_visits,
    worker_activity,
    worker_zone_times,
)
from sentinel.storage.database import IdentityLink, SessionZone  # noqa: E402

A, B = 1, 2  # worker ids
NAMES = {A: ("Asha", "W001"), B: ("Bilal", "W002")}
ZONES = [
    SessionZone(10, 1, 0, "Lathe", [(0, 0), (1, 0), (1, 1)], "#FFC800", "hands_on", (A,)),
    SessionZone(11, 2, 1, "Packing", [(0, 0), (1, 0), (1, 1)], "#00C8FF", "hands_on", (B,)),
]
_link_ids = iter(range(1, 1000))


def link(track, worker, from_s=0.0, to_s=None, status="confirmed", superseded=None):
    name, code = NAMES.get(worker, (None, None))
    return IdentityLink(next(_link_ids), 1, track, worker, name, code, from_s, to_s, "manual", status,
                        "2026-01-01T00:00:00+00:00", superseded, None)


def visit(no, track, entry, exit_s, end_reason, zone=10, kind="crossed"):
    name = {10: "Lathe", 11: "Packing"}[zone]
    return {"visit_no": no, "track_id": track, "session_zone_id": zone, "zone_name": name, "entry_s": entry,
            "exit_s": exit_s, "entry_kind": kind, "end_reason": end_reason}


def run(visits, links, now_s=100.0, session_open=False):
    pieces = attribute_visits(visits, links, ZONES, now_s, session_open)
    return pieces, worker_zone_times(pieces, ZONES, session_open)


def check_merge() -> None:
    assert merge([]) == []
    assert merge([(5, 10), (0, 3), (2, 4)]) == [(0, 4), (5, 10)]
    assert merge([(0, 5), (5, 8)]) == [(0, 8)]  # touching intervals are joined
    assert merge([(3, 3), (4, 2), (0, 1)]) == [(0, 1)]  # empty intervals are dropped
    assert merge([(0, 10), (2, 3)]) == [(0, 10)]


def check_whole_track() -> None:
    pieces, times = run([visit(1, 7, 10.0, 40.0, "left")], [link(7, A)])
    assert len(pieces) == 1
    piece = pieces[0]
    assert (piece.identity, piece.worker_id, piece.start_s, piece.end_s, piece.exit_s) == (IDENTIFIED, A, 10.0, 40.0, 40.0)
    assert (piece.entry_note, piece.exit_note, piece.assigned) == (ENTRY_WALKED_IN, EXIT_LEFT, True)
    assert len(times) == 1
    row = times[0]
    assert (row.worker_name, row.worker_code, row.zone_name, row.assigned) == ("Asha", "W001", "Lathe", True)
    assert (row.visits, row.first_entry_s, row.last_exit_s, row.time_s, row.status) == (1, 10.0, 40.0, 30.0, STATUS_SESSION_ENDED)


def check_unidentified_never_attributed() -> None:
    pieces, times = run([visit(1, 8, 0.0, 20.0, "left")], [link(7, A)])  # the link is for another person
    assert [(p.identity, p.worker_id, p.assigned) for p in pieces] == [(UNIDENTIFIED, None, None)]
    assert times == []

    # Suggested, rejected and superseded links do not identify anyone.
    for other in (link(8, A, status="suggested"), link(8, A, status="rejected"),
                  link(8, A, superseded="2026-01-02T00:00:00+00:00")):
        pieces, times = run([visit(1, 8, 0.0, 20.0, "left")], [other])
        assert [p.identity for p in pieces] == [UNIDENTIFIED], other
        assert times == []


def check_not_a_worker() -> None:
    pieces, times = run([visit(1, 9, 0.0, 20.0, "left")], [link(9, None)])
    assert [(p.identity, p.worker_id, p.assigned) for p in pieces] == [(NOT_A_WORKER, None, None)]
    assert times == []


def check_mid_visit_correction() -> None:
    # Person 7 was Asha until 30 s, then the tracker swapped people and it is Bilal from 30 s on
    # (as assign_track leaves it: the earlier link cut at 30, a new one from 30).
    pieces, times = run([visit(1, 7, 10.0, 50.0, "left")], [link(7, A, 0.0, 30.0), link(7, B, 30.0)])
    assert [(p.worker_id, p.start_s, p.end_s, p.exit_s) for p in pieces] == [(A, 10.0, 30.0, 30.0), (B, 30.0, 50.0, 50.0)]
    assert [(p.entry_note, p.exit_note) for p in pieces] == [
        (ENTRY_WALKED_IN, EXIT_IDENTITY_ENDS), (ENTRY_IDENTITY_STARTS, EXIT_LEFT)
    ]
    assert [(p.worker_id, p.assigned) for p in pieces] == [(A, True), (B, False)]  # Bilal belongs to Packing
    assert {(r.worker_id, r.time_s, r.assigned) for r in times} == {(A, 20.0, True), (B, 20.0, False)}

    # Identified only from 25 s on: the first part stays unidentified.
    pieces, times = run([visit(1, 7, 10.0, 50.0, "left")], [link(7, A, 25.0)])
    assert [(p.identity, p.start_s, p.end_s) for p in pieces] == [(UNIDENTIFIED, 10.0, 25.0), (IDENTIFIED, 25.0, 50.0)]
    assert [(r.worker_id, r.first_entry_s, r.time_s) for r in times] == [(A, 25.0, 25.0)]

    # Re-assigning the same worker from a moment on does not split the visit.
    pieces, _ = run([visit(1, 7, 10.0, 50.0, "left")], [link(7, A, 0.0, 30.0), link(7, A, 30.0)])
    assert [(p.worker_id, p.start_s, p.end_s, p.exit_note) for p in pieces] == [(A, 10.0, 50.0, EXIT_LEFT)]

    # Unassigned from 40 s on: the rest is unidentified again.
    pieces, times = run([visit(1, 7, 10.0, 50.0, "left")], [link(7, A, 0.0, 40.0)])
    assert [(p.identity, p.start_s, p.end_s) for p in pieces] == [(IDENTIFIED, 10.0, 40.0), (UNIDENTIFIED, 40.0, 50.0)]
    assert [(r.time_s, r.last_exit_s) for r in times] == [(30.0, 40.0)]


def check_no_double_counting() -> None:
    # Asha was Person 7, lost, then Person 12; the visits overlap by 2 s (the lost-track timeout).
    visits = [visit(1, 7, 0.0, 32.0, "track_lost"), visit(2, 12, 30.0, 60.0, "left", kind="first_seen_inside")]
    pieces, times = run(visits, [link(7, A), link(12, A)])
    assert [(p.entry_note, p.exit_note) for p in pieces] == [(ENTRY_WALKED_IN, EXIT_LOST), (ENTRY_SEEN_INSIDE, EXIT_LEFT)]
    assert len(times) == 1
    assert (times[0].visits, times[0].time_s, times[0].first_entry_s, times[0].last_exit_s) == (2, 60.0, 0.0, 60.0)

    # Repeated, separate visits add up.
    visits = [visit(1, 7, 0.0, 10.0, "left"), visit(2, 7, 20.0, 35.0, "left")]
    _, times = run(visits, [link(7, A)])
    assert (times[0].visits, times[0].time_s, times[0].last_exit_s) == (2, 25.0, 35.0)


def check_overlapping_zones() -> None:
    # Inside two overlapping zones at once: each zone gets its own full time.
    visits = [visit(1, 7, 0.0, 30.0, "left", zone=10), visit(2, 7, 10.0, 30.0, "left", zone=11)]
    _, times = run(visits, [link(7, A)])
    assert [(r.zone_name, r.time_s, r.assigned) for r in times] == [("Lathe", 30.0, True), ("Packing", 20.0, False)]


def check_open_session() -> None:
    visits = [visit(1, 7, 10.0, None, None), visit(2, 8, 0.0, 5.0, "left", zone=11)]
    pieces, times = run(visits, [link(7, A), link(8, B)], now_s=70.0, session_open=True)
    inside = next(p for p in pieces if p.track_id == 7)
    assert (inside.end_s, inside.exit_s, inside.exit_note, inside.inside_now) == (70.0, None, EXIT_STILL_INSIDE, True)
    by_worker = {r.worker_id: r for r in times}
    assert (by_worker[A].status, by_worker[A].last_exit_s, by_worker[A].time_s) == (STATUS_INSIDE, None, 60.0)
    assert (by_worker[B].status, by_worker[B].last_exit_s) == (STATUS_OUTSIDE, 5.0)

    # The identity ended during the open visit: the worker is no longer the person inside.
    pieces, times = run([visit(1, 7, 10.0, None, None)], [link(7, A, 0.0, 40.0)], now_s=70.0, session_open=True)
    assert [(p.identity, p.exit_note) for p in pieces] == [(IDENTIFIED, EXIT_IDENTITY_ENDS), (UNIDENTIFIED, EXIT_STILL_INSIDE)]
    assert [(r.status, r.last_exit_s, r.time_s) for r in times] == [(STATUS_OUTSIDE, 40.0, 30.0)]


def check_ended_sessions() -> None:
    # Finished: open visits were closed at the end of the session.
    pieces, times = run([visit(1, 7, 10.0, 90.0, "run_ended")], [link(7, A)], now_s=90.0)
    assert (pieces[0].exit_note, pieces[0].exit_s) == (EXIT_SESSION_ENDED, 90.0)
    assert (times[0].status, times[0].time_s) == (STATUS_SESSION_ENDED, 80.0)

    # Interrupted: the visit has no exit; time counts up to what was analysed and saved.
    pieces, times = run([visit(1, 7, 10.0, None, None)], [link(7, A)], now_s=55.0, session_open=False)
    assert (pieces[0].exit_note, pieces[0].exit_s, pieces[0].end_s, pieces[0].inside_now) == (EXIT_UNRECORDED, None, 55.0, False)
    assert (times[0].status, times[0].last_exit_s, times[0].time_s) == (STATUS_UNRECORDED, None, 45.0)


def check_edges() -> None:
    # A visit that lasted no time keeps its identity and adds nothing.
    pieces, times = run([visit(1, 7, 20.0, 20.0, "run_ended")], [link(7, A)])
    assert [(p.identity, p.duration_s) for p in pieces] == [(IDENTIFIED, 0.0)]
    assert times[0].time_s == 0.0

    # A link that starts after the visit, or ended before it, does not cover it.
    pieces, _ = run([visit(1, 7, 10.0, 20.0, "left")], [link(7, A, 0.0, 10.0), link(7, B, 20.0)])
    assert [p.identity for p in pieces] == [UNIDENTIFIED]

    # Rows are ordered by worker name, then by zone order.
    visits = [visit(1, 8, 0.0, 5.0, "left", zone=11), visit(2, 7, 0.0, 5.0, "left", zone=11),
              visit(3, 7, 0.0, 5.0, "left", zone=10)]
    _, times = run(visits, [link(7, A), link(8, B)])
    assert [(r.worker_name, r.zone_name) for r in times] == [("Asha", "Lathe"), ("Asha", "Packing"), ("Bilal", "Packing")]


def check_worker_activity() -> None:
    visible = [{"track_id": 7, "start_s": 0.0, "end_s": 20.0}, {"track_id": 12, "start_s": 18.0, "end_s": 30.0},
               {"track_id": 9, "start_s": 0.0, "end_s": 30.0}]
    postures = [{"track_id": 7, "posture": "sitting", "start_s": 0.0, "end_s": 15.0},
                {"track_id": 7, "posture": "walking", "start_s": 15.0, "end_s": 20.0},
                {"track_id": 12, "posture": "walking", "start_s": 18.0, "end_s": 22.0},
                {"track_id": 12, "posture": "standing", "start_s": 22.0, "end_s": 30.0},
                {"track_id": 9, "posture": "standing", "start_s": 0.0, "end_s": 30.0}]
    # Asha is Person 7 and then Person 12 (overlapping 18-20 s); Person 9 is not identified.
    rows = worker_activity(visible, postures, [link(7, A), link(12, A)])
    assert len(rows) == 1
    row = rows[0]
    assert (row.worker_name, row.worker_code, row.track_ids, row.visible_s) == ("Asha", "W001", (7, 12), 30.0)
    assert row.posture_s == {"sitting": 15.0, "walking": 7.0, "standing": 8.0}  # walking 15-22 counted once

    # A correction from a moment on moves the time after it; "not a worker" counts for nobody.
    rows = worker_activity(visible, postures, [link(7, A, 0.0, 10.0), link(7, B, 10.0), link(9, None)])
    by_worker = {r.worker_id: r for r in rows}
    assert (by_worker[A].visible_s, by_worker[A].posture_s) == (10.0, {"sitting": 10.0})
    assert (by_worker[B].visible_s, by_worker[B].posture_s) == (10.0, {"sitting": 5.0, "walking": 5.0})
    assert worker_activity(visible, postures, []) == []


def main() -> int:
    check_merge()
    check_whole_track()
    check_unidentified_never_attributed()
    check_not_a_worker()
    check_mid_visit_correction()
    check_no_double_counting()
    check_overlapping_zones()
    check_open_session()
    check_ended_sessions()
    check_edges()
    check_worker_activity()
    print("All worker zone time checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
