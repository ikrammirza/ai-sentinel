"""Work-type rules for AI Sentinel: active, idle and unclear time during a stay.

split_presence() splits a stay into active, idle and unclear periods by the zone's type of work.
It is kept as the reference for later engagement rules and is not connected to the app. "Active"
means presence and movement that fit the type of work; it is not a measure of productivity, and
it is not verified working time. All times are VIDEO seconds. No Streamlit imports.
"""

from __future__ import annotations

from sentinel.activity.motion import HIDDEN, MotionPeriod, still_runs
from sentinel.intervals import Interval, overlap, subtract
from sentinel.zones.engine import ZoneDef
from sentinel.zones.rejoin import Presence

ACTIVE = "active"
IDLE = "idle"
UNCLEAR = "unclear"  # hands not visible at a station where hand movement matters


def split_presence(
    zone: ZoneDef, presence: Presence, motion: list[MotionPeriod], now_s: float
) -> dict[str, list[Interval]]:
    """Split one stay into active, idle and unclear periods, using the rules of the work type.

    computer: being at the desk is active; sitting still is normal there.
    machine:  being at the machine is active until nothing has moved for the idle limit.
    tools:    needs visible arms; hidden arms are unclear; no movement for the limit is idle.
    """
    stay = (presence.entry_s, now_s if presence.exit_s is None else presence.exit_s)
    idle: list[Interval] = []
    if zone.work_type != "computer" and zone.inactive_limit_s > 0:
        runs = overlap([stay], still_runs(motion))
        idle = [run for run in runs if run[1] - run[0] >= zone.inactive_limit_s]
    rest = subtract(stay, idle)
    if zone.work_type != "tools":
        return {ACTIVE: rest, IDLE: idle, UNCLEAR: []}
    judged = [(p.start_s, p.end_s) for p in motion if p.state != HIDDEN]
    unclear = [piece for part in rest for piece in subtract(part, judged)]
    active = [piece for part in rest for piece in subtract(part, unclear)]
    return {ACTIVE: active, IDLE: idle, UNCLEAR: unclear}
