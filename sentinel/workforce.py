"""Joined visits and work-type rules for AI Sentinel.

join_visits() joins a visit whose track was lost with the visit that continues it. split_presence()
splits a stay into active, idle and unclear periods by type of work; it is kept as the reference for
later engagement rules and is not connected to the app. "Active" means presence and movement that
fit the type of work; it is not a measure of productivity.

All times are VIDEO seconds. No Streamlit imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sentinel import config
from sentinel.intervals import Interval, overlap, subtract
from sentinel.activity.motion import HIDDEN, MotionPeriod, still_runs
from sentinel.zones.engine import ZoneDef
from sentinel.zones.presence import END_LOST, ZoneVisitRecord

ACTIVE = "active"
IDLE = "idle"
UNCLEAR = "unclear"  # hands not visible at a station where hand movement matters


# --------------------------------------------------------------------------------------
# Presence: visits with short tracking gaps joined
# --------------------------------------------------------------------------------------
@dataclass
class Presence(ZoneVisitRecord):
    """One continuous stay in a zone, possibly tracked under several IDs. track_id is the first."""

    track_ids: list[int] = field(default_factory=list)

    @property
    def ids_label(self) -> str:
        return ", ".join(str(track_id) for track_id in self.track_ids)


def _same_place(old: ZoneVisitRecord, new: ZoneVisitRecord) -> bool:
    if old.last_box is None or new.first_box is None:
        return False
    (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = old.last_box, new.first_box
    distance = math.hypot((ax1 + ax2 - bx1 - bx2) / 2, (ay1 + ay2 - by1 - by2) / 2)
    return distance <= config.REJOIN_MAX_DISTANCE * max(ay2 - ay1, by2 - by1)


def join_visits(visits: list[ZoneVisitRecord]) -> list[Presence]:
    """Join a visit whose track was lost with one that appears inside the zone, close to the same
    place, within REJOIN_GAP_S. Each lost visit is continued at most once."""
    presences: list[Presence] = []
    last_visit: dict[int, ZoneVisitRecord] = {}  # index in presences -> its latest visit
    for visit in sorted(visits, key=lambda v: (v.entry_s, v.visit_no)):
        match = None
        if visit.appeared_inside:
            candidates = [
                index
                for index, previous in last_visit.items()
                if previous.zone_id == visit.zone_id
                and previous.end_reason == END_LOST
                and 0 <= visit.entry_s - previous.exit_s <= config.REJOIN_GAP_S
                and _same_place(previous, visit)
            ]
            match = max(candidates, key=lambda index: last_visit[index].exit_s, default=None)
        if match is None:
            presences.append(
                Presence(
                    len(presences) + 1,
                    visit.track_id,
                    visit.zone_id,
                    visit.zone_name,
                    visit.zone_type,
                    visit.entry_s,
                    visit.exit_s,
                    visit.end_reason,
                    track_ids=[visit.track_id],
                )
            )
            match = len(presences) - 1
        else:
            presence = presences[match]
            presence.exit_s, presence.end_reason = visit.exit_s, visit.end_reason
            if visit.track_id not in presence.track_ids:
                presence.track_ids.append(visit.track_id)
        last_visit[match] = visit
    return presences


# --------------------------------------------------------------------------------------
# Work status
# --------------------------------------------------------------------------------------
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
