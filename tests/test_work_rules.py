"""Checks for join_visits (zones/rejoin.py) and split_presence (activity/work_rules.py).

Neither is connected to a removed feature; these pin their behaviour while they wait for the
identity and engagement work. Run: python tests/test_work_rules.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.activity.motion import HIDDEN, MOVING, STILL, MotionPeriod  # noqa: E402
from sentinel.activity.work_rules import ACTIVE, IDLE, UNCLEAR, split_presence  # noqa: E402
from sentinel.zones.engine import ZoneDef  # noqa: E402
from sentinel.zones.presence import END_LEFT, END_LOST, ZoneVisitRecord  # noqa: E402
from sentinel.zones.rejoin import Presence, join_visits  # noqa: E402

BOX = (100, 100, 150, 300)  # 200 px tall: rejoin distance limit is 0.75 * 200 = 150 px


def visit(no, track, entry, exit_s, end, zone="z1", inside=False, first=BOX, last=BOX):
    return ZoneVisitRecord(no, track, zone, zone.upper(), "workstation", entry, exit_s, end, inside, first, last)


def check_join_visits() -> None:
    lost = visit(1, 1, 0.0, 5.0, END_LOST)
    near = (110, 100, 160, 300)

    # Lost, then reappears inside close by within the gap: one stay under two IDs.
    joined = join_visits([lost, visit(2, 2, 8.0, 20.0, END_LEFT, inside=True, first=near)])
    assert len(joined) == 1, joined
    stay = joined[0]
    assert (stay.visit_no, stay.track_ids, stay.entry_s, stay.exit_s, stay.end_reason) == (1, [1, 2], 0.0, 20.0, END_LEFT)
    assert stay.ids_label == "1, 2"

    # Each of these breaks one condition, so the visits stay separate.
    for name, second in {
        "gap too long": visit(2, 2, 15.5, 20.0, END_LEFT, inside=True, first=near),
        "too far away": visit(2, 2, 8.0, 20.0, END_LEFT, inside=True, first=(400, 100, 450, 300)),
        "walked in": visit(2, 2, 8.0, 20.0, END_LEFT, inside=False, first=near),
        "other zone": visit(2, 2, 8.0, 20.0, END_LEFT, zone="z2", inside=True, first=near),
    }.items():
        result = join_visits([lost, second])
        assert [p.track_ids for p in result] == [[1], [2]], (name, result)

    # A left visit is not continued.
    left = visit(1, 1, 0.0, 5.0, END_LEFT)
    assert len(join_visits([left, visit(2, 2, 8.0, 20.0, END_LEFT, inside=True, first=near)])) == 2

    # A lost visit is continued at most once.
    result = join_visits(
        [
            lost,
            visit(2, 2, 8.0, 20.0, END_LEFT, inside=True, first=near),
            visit(3, 3, 9.0, 20.0, END_LEFT, inside=True, first=near),
        ]
    )
    assert [p.track_ids for p in result] == [[1, 2], [3]], result
    assert all(isinstance(p, Presence) for p in result)


def zone(work_type: str, idle_limit: float) -> ZoneDef:
    return ZoneDef(
        "z1", "Bench", [(0, 0), (1, 0), (1, 1)], zone_type="workstation", inactive_limit_s=idle_limit, work_type=work_type
    )


def check_split_presence() -> None:
    stay = Presence(1, 1, "z1", "Bench", "workstation", 0.0, 20.0, END_LEFT, track_ids=[1])
    motion = [MotionPeriod(1, MOVING, 0.0, 5.0), MotionPeriod(1, STILL, 5.0, 12.0), MotionPeriod(1, MOVING, 12.0, 20.0)]

    parts = split_presence(zone("machine", 4.0), stay, motion, 20.0)
    assert parts == {ACTIVE: [(0.0, 5.0), (12.0, 20.0)], IDLE: [(5.0, 12.0)], UNCLEAR: []}, parts

    # Still for less than the limit, or no limit: not idle.
    assert split_presence(zone("machine", 8.0), stay, motion, 20.0)[IDLE] == []
    assert split_presence(zone("machine", 0.0), stay, motion, 20.0)[IDLE] == []

    # Computer work: sitting still is normal, the whole stay is active.
    parts = split_presence(zone("computer", 4.0), stay, motion, 20.0)
    assert parts == {ACTIVE: [(0.0, 20.0)], IDLE: [], UNCLEAR: []}, parts

    # Tools: time with the hands hidden is unclear, not active.
    tools_motion = [
        MotionPeriod(1, MOVING, 0.0, 5.0),
        MotionPeriod(1, STILL, 5.0, 12.0),
        MotionPeriod(1, HIDDEN, 12.0, 16.0),
        MotionPeriod(1, MOVING, 16.0, 20.0),
    ]
    parts = split_presence(zone("tools", 4.0), stay, tools_motion, 20.0)
    assert parts == {ACTIVE: [(0.0, 5.0), (16.0, 20.0)], IDLE: [(5.0, 12.0)], UNCLEAR: [(12.0, 16.0)]}, parts

    # A stay still in progress runs up to now.
    open_stay = Presence(1, 1, "z1", "Bench", "workstation", 0.0, None, None, track_ids=[1])
    assert split_presence(zone("computer", 0.0), open_stay, [], 7.5)[ACTIVE] == [(0.0, 7.5)]


if __name__ == "__main__":
    check_join_visits()
    check_split_presence()
    print("All work rule checks passed.")
