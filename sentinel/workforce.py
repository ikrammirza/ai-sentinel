"""Shifts, joined visits and work-type rules for AI Sentinel.

join_visits() joins a visit whose track was lost with the visit that continues it. split_presence()
splits a stay into active, idle and unclear periods by type of work; it is kept as the reference for
later engagement rules and is not connected to the app. "Active" means presence and movement that
fit the type of work; it is not a measure of productivity.

All times are VIDEO seconds. A Schedule links them to clock time. No Streamlit imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date as date_type
from datetime import datetime, time, timedelta

from sentinel import config
from sentinel.intervals import Interval, overlap, subtract
from sentinel.activity.motion import HIDDEN, MotionPeriod, still_runs
from sentinel.zones.engine import ZoneDef
from sentinel.zones.presence import END_LOST, ZoneVisitRecord

ACTIVE = "active"
IDLE = "idle"
UNCLEAR = "unclear"  # hands not visible at a station where hand movement matters

WORK = "work"
BREAK = "break"
OFF = "off"  # outside every shift


# --------------------------------------------------------------------------------------
# Shifts
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Shift:
    """A daily shift. It runs past midnight when end is not later than start."""

    shift_id: int
    name: str
    start: time
    end: time
    breaks: tuple[tuple[time, time], ...] = ()

    def kind_at(self, moment: datetime) -> str:
        now = moment.time()
        if not _in_daily_range(now, self.start, self.end):
            return OFF
        return BREAK if any(_in_daily_range(now, a, b) for a, b in self.breaks) else WORK


def _in_daily_range(now: time, start: time, end: time) -> bool:
    return start <= now < end if start < end else now >= start or now < end


class Schedule:
    """Which parts of a run are working time. Without shifts, all of it is."""

    def __init__(self, shifts: list[Shift] | None = None, started_at: datetime | None = None) -> None:
        self.shifts = list(shifts or []) if started_at is not None else []
        self.started_at = started_at

    def at(self, t: float) -> tuple[str, Shift | None]:
        """(WORK, BREAK or OFF, the shift) at a video time. The first matching shift counts."""
        if not self.shifts:
            return WORK, None
        moment = self.started_at + timedelta(seconds=t)
        for shift in self.shifts:
            kind = shift.kind_at(moment)
            if kind != OFF:
                return kind, shift
        return OFF, None

    def pieces(self, start_s: float, end_s: float) -> list[tuple[float, float, str, Shift | None]]:
        """start_s..end_s cut wherever a shift or break begins or ends: (start, end, kind, shift)."""
        cuts = {start_s, end_s}
        if self.shifts:
            clock_times = {c for s in self.shifts for c in (s.start, s.end, *(x for b in s.breaks for x in b))}
            date = (self.started_at + timedelta(seconds=start_s)).date()
            last = (self.started_at + timedelta(seconds=end_s)).date()
            while date <= last:
                for clock in clock_times:
                    offset = (datetime.combine(date, clock) - self.started_at).total_seconds()
                    if start_s < offset < end_s:
                        cuts.add(offset)
                date += timedelta(days=1)
        ordered = sorted(cuts)
        return [(a, b, *self.at((a + b) / 2)) for a, b in zip(ordered, ordered[1:])]

    def intervals(self, end_s: float, kind: str = WORK) -> list[Interval]:
        """Parts of 0..end_s that are of the given kind."""
        result: list[Interval] = []
        for start, end, piece_kind, _ in self.pieces(0.0, end_s):
            if piece_kind != kind:
                continue
            if result and result[-1][1] == start:
                result[-1] = (result[-1][0], end)
            else:
                result.append((start, end))
        return result

    def shift_date(self, t: float, shift: Shift | None) -> date_type:
        """The day a shift belongs to: a night shift counts for the day on which it started."""
        moment = self.started_at + timedelta(seconds=t)
        after_midnight = shift is not None and shift.end <= shift.start and moment.time() < shift.end
        return moment.date() - timedelta(days=1) if after_midnight else moment.date()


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
