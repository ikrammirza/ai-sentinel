"""Offline logic check for event_engine.py (no video, model or Streamlit needed).

Run from the project folder:  python tests/test_event_engine.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.zones.engine import (  # noqa: E402
    EVENT_ENTRY,
    EVENT_EXIT,
    EVENT_LOITERING,
    EVENT_RESTRICTED_ENTRY,
    EventEngine,
    ZoneDef,
    hex_to_bgr,
)
from sentinel import config  # noqa: E402
from sentinel.zones.geometry import ZoneConfigError, parse_polygon_text, point_in_polygon  # noqa: E402

ZONE_A = [(0.5, 0.1), (0.9, 0.1), (0.9, 0.9), (0.5, 0.9)]  # right side of a 100x100 frame
ZONE_B = [(0.05, 0.1), (0.35, 0.1), (0.35, 0.9), (0.05, 0.9)]  # left side
INSIDE = (70, 50)  # inside zone A
OUTSIDE = (20, 50)  # outside zone A (single-zone tests)
MIDDLE = (42, 50)  # outside both A and B
B_POS = (15, 50)  # inside zone B
DT = 0.1  # 10 FPS
FRAME = np.zeros((100, 100, 3), dtype=np.uint8)


def person(track_id, pos, label="PERSON"):
    x, y = pos  # (x, y) is the bottom-center of the box
    return {"label": label, "track_id": track_id, "confidence": 0.9, "bbox": (x - 5, y - 30, x + 5, y)}


def make_engine(tmp, loiter=1.95):
    zone = ZoneDef("z1", "Test Zone", ZONE_A, "#FFC800", loiter)
    return EventEngine([zone], transition_frames=3, lost_timeout_s=1.05, snapshot_dir=tmp)


def run(engine, plan, frames):
    """plan(frame_index) -> list of detections. Returns all events raised."""
    events = []
    for i in range(frames):
        events += engine.update(plan(i), i * DT, FRAME)
    return events


def check_helpers():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square)
    assert point_in_polygon((10, 5), square)  # on the edge counts as inside
    assert not point_in_polygon((12, 5), square)
    assert not point_in_polygon((-3, 5), square)
    assert hex_to_bgr("#FFC800") == (0, 200, 255)
    try:
        hex_to_bgr("yellow")
    except ZoneConfigError:
        pass
    else:
        raise AssertionError("expected ZoneConfigError for a bad colour")


def check_parsing():
    assert parse_polygon_text("0.1, 0.1\n0.9, 0.1\n0.5, 0.9") == [(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)]
    for bad in ["0.1, 0.1\n0.5", "0.1, 0.1\n0.9, 1.5\n0.5, 0.9", "a, b\n1, 1\n0, 1", "0.1, 0.1\n0.2, 0.2"]:
        try:
            parse_polygon_text(bad)
        except ZoneConfigError:
            continue
        raise AssertionError(f"expected ZoneConfigError for {bad!r}")


def check_engine_validation(tmp):
    good = ZoneDef("a", "Alpha", ZONE_A)
    duplicate_name = ZoneDef("b", "alpha", ZONE_B)  # names are compared case-insensitively
    for zones in (
        [good, duplicate_name],
        [ZoneDef("c", "  ", ZONE_B)],
        [ZoneDef("d", "Bad colour", ZONE_B, "red")],
        [ZoneDef("e", "Bad shape", [(0.1, 0.1), (0.2, 0.2)])],
        [ZoneDef("f", "Bad threshold", ZONE_B, "#FFC800", 0)],
    ):
        try:
            EventEngine(zones, snapshot_dir=tmp)
        except ZoneConfigError:
            continue
        raise AssertionError(f"expected ZoneConfigError for {zones!r}")

    # No zones at all is allowed: the engine simply never raises events.
    engine = EventEngine([], snapshot_dir=tmp)
    assert run(engine, lambda i: [person(1, INSIDE)], 10) == []
    assert engine.zone_status(1.0) == [] and engine.counts() == {EVENT_ENTRY: 0, EVENT_EXIT: 0}


def check_full_visit_cycle(tmp):
    """outside -> inside (long enough for the old loitering limit) -> outside -> inside again -> track lost."""
    def plan(i):
        if i < 5:
            return [person(1, OUTSIDE)]
        if i < 35:
            return [person(1, INSIDE)]
        if i < 45:
            return [person(1, OUTSIDE)]
        if i < 50:
            return [person(1, INSIDE)]
        return []  # nobody in view (also exercises no-person frames)

    engine = make_engine(tmp)
    events = run(engine, plan, 80)

    types = [e.event_type for e in events]
    assert types == [EVENT_ENTRY, EVENT_EXIT, EVENT_ENTRY, EVENT_EXIT], types  # no loitering event
    assert all(e.track_id == 1 and e.zone_name == "Test Zone" for e in events)
    for event, expected in zip(events, [0.5, 3.5, 4.5, 4.9]):
        assert abs(event.timestamp_s - expected) < 1e-6, (event.event_type, event.timestamp_s)
    assert all(e.snapshot_path and Path(e.snapshot_path).is_file() for e in events[:3])
    assert events[3].snapshot_path is None  # track lost: no snapshot
    assert "not observed" in events[3].description
    assert engine.counts() == {EVENT_ENTRY: 2, EVENT_EXIT: 2}
    assert engine.occupants_by_zone(8.0) == {"z1": []}


def check_edge_jitter_gives_one_entry(tmp):
    def plan(i):
        if i == 5:
            return [person(2, OUTSIDE)]  # a single-frame glitch at the edge
        return [person(2, INSIDE)] if i < 10 else []

    engine = make_engine(tmp)
    events = run(engine, plan, 30)
    assert [e.event_type for e in events] == [EVENT_ENTRY, EVENT_EXIT], [e.event_type for e in events]
    assert "first observed inside" in events[0].description
    assert abs(events[0].timestamp_s - 0.0) < 1e-6


def check_only_tracked_people_count(tmp):
    def plan(i):
        return [
            person(3, INSIDE),
            person(4, OUTSIDE),
            person(None, INSIDE),  # no confirmed ID: ignored
            person(9, INSIDE, label="CAR"),  # not a person: ignored
        ]

    engine = make_engine(tmp)
    events = run(engine, plan, 5)
    assert [(e.event_type, e.track_id) for e in events] == [(EVENT_ENTRY, 3)]
    assert [tid for tid, _ in engine.occupants_by_zone(0.4)["z1"]] == [3]


def check_empty_and_reset(tmp):
    engine = make_engine(tmp)
    assert run(engine, lambda i: [], 20) == []
    run(engine, lambda i: [person(1, INSIDE)], 5)
    assert engine.events
    engine.reset()
    assert engine.events == [] and engine.counts() == {EVENT_ENTRY: 0, EVENT_EXIT: 0}


def check_two_zones_are_independent(tmp):
    """One person walks middle -> zone A -> middle -> zone B -> leaves."""
    def plan(i):
        if i < 5:
            return [person(1, MIDDLE)]
        if i < 30:
            return [person(1, INSIDE)]
        if i < 35:
            return [person(1, MIDDLE)]
        if i < 55:
            return [person(1, B_POS)]
        return []

    zones = [
        ZoneDef("zA", "Zone A", ZONE_A, "#FFC800", 1.95),  # needs 1.95 s inside
        ZoneDef("zB", "Zone B", ZONE_B, "#00B4FF", 0.95),  # needs only 0.95 s inside
    ]
    engine = EventEngine(zones, transition_frames=3, lost_timeout_s=1.05, snapshot_dir=tmp)
    events = run(engine, plan, 80)

    summary = [(e.event_type, e.zone_name, round(e.timestamp_s, 1)) for e in events]
    assert summary == [
        (EVENT_ENTRY, "Zone A", 0.5),
        (EVENT_EXIT, "Zone A", 3.0),
        (EVENT_ENTRY, "Zone B", 3.5),
        (EVENT_EXIT, "Zone B", 5.4),
    ], summary
    assert all(e.track_id == 1 for e in events)  # the same ID in both zones
    assert engine.counts("zA") == {EVENT_ENTRY: 1, EVENT_EXIT: 1}
    assert engine.counts("zB") == {EVENT_ENTRY: 1, EVENT_EXIT: 1}
    assert engine.counts() == {EVENT_ENTRY: 2, EVENT_EXIT: 2}
    assert [s["name"] for s in engine.zone_status(8.0)] == ["Zone A", "Zone B"]


def check_zone_occupancy_is_separate(tmp):
    """Two people, one in each zone, plus a third person in neither."""
    zones = [ZoneDef("zA", "Zone A", ZONE_A), ZoneDef("zB", "Zone B", ZONE_B)]
    engine = EventEngine(zones, transition_frames=3, lost_timeout_s=1.05, snapshot_dir=tmp)
    run(engine, lambda i: [person(1, INSIDE), person(2, B_POS), person(3, MIDDLE)], 6)
    occupancy = engine.occupants_by_zone(0.5)
    assert [tid for tid, _ in occupancy["zA"]] == [1]
    assert [tid for tid, _ in occupancy["zB"]] == [2]
    assert engine.counts("zA")[EVENT_ENTRY] == 1 and engine.counts("zB")[EVENT_ENTRY] == 1


def check_overlapping_zones_both_fire(tmp):
    """A person inside two overlapping zones raises one entry per zone, with the same ID."""
    zones = [ZoneDef("zA", "Zone A", ZONE_A), ZoneDef("zC", "Zone C", ZONE_A)]
    engine = EventEngine(zones, transition_frames=3, lost_timeout_s=1.05, snapshot_dir=tmp)
    events = run(engine, lambda i: [person(5, INSIDE)], 5)
    assert sorted(e.zone_name for e in events) == ["Zone A", "Zone C"]
    assert all(e.event_type == EVENT_ENTRY and e.track_id == 5 for e in events)


def check_every_zone_type_raises_events(tmp):
    """Zone types no longer change behaviour: every zone raises entry and exit events with snapshots."""
    assert (EVENT_ENTRY, EVENT_EXIT) == ("ZONE_ENTRY", "ZONE_EXIT")
    for zone_type in config.ZONE_TYPES:
        zone = ZoneDef("z1", "Zone", ZONE_A, zone_type=zone_type)
        engine = EventEngine([zone], transition_frames=3, lost_timeout_s=1.05, snapshot_dir=tmp)
        events = run(engine, lambda i: [person(1, OUTSIDE if i < 5 or i >= 15 else INSIDE)], 25)
        assert [e.event_type for e in events] == [EVENT_ENTRY, EVENT_EXIT], (zone_type, events)
        assert all(e.snapshot_path and Path(e.snapshot_path).is_file() for e in events), zone_type
        assert not {EVENT_LOITERING, EVENT_RESTRICTED_ENTRY} & {e.event_type for e in events}


if __name__ == "__main__":
    check_helpers()
    check_parsing()
    with tempfile.TemporaryDirectory() as tmp_dir:
        check_engine_validation(tmp_dir)
        check_full_visit_cycle(tmp_dir)
        check_edge_jitter_gives_one_entry(tmp_dir)
        check_only_tracked_people_count(tmp_dir)
        check_empty_and_reset(tmp_dir)
        check_two_zones_are_independent(tmp_dir)
        check_zone_occupancy_is_separate(tmp_dir)
        check_overlapping_zones_both_fire(tmp_dir)
        check_every_zone_type_raises_events(tmp_dir)
    print("All event engine checks passed.")