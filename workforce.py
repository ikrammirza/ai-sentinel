"""Station crews, shifts and work status for AI Sentinel.

Turns zone visits (event_engine) and body movement (activity) into the status of each
workstation: how many of the expected workers are present, active, possibly idle or away.

Cameras cannot tell who somebody is, so results belong to the STATION and its crew. They only
belong to one named worker when a single worker is expected there. "Active" means presence and
movement that fit the type of work; it is not a measure of productivity.

All times are VIDEO seconds. A Schedule links them to clock time. No Streamlit imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

import numpy as np

import config
from activity import HIDDEN, STILL, ActivityMonitor, MotionPeriod
from event_engine import (
    END_LOST,
    EVENT_INACTIVITY,
    EVENT_UNATTENDED,
    EVENT_UNDERSTAFFED,
    NO_PERSON,
    EventEngine,
    SecurityEvent,
    ZoneDef,
    ZoneVisitRecord,
    format_timestamp,
)

ACTIVE = "active"
IDLE = "idle"
UNCLEAR = "unclear"  # hands not visible at a station where hand movement matters

WORK = "work"
BREAK = "break"
OFF = "off"  # outside every shift

Interval = tuple[float, float]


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

    def intervals(self, end_s: float, kind: str = WORK) -> list[Interval]:
        """Parts of 0..end_s that are of the given kind."""
        cuts = {0.0, end_s}
        if self.shifts:
            clock_times = {c for s in self.shifts for c in (s.start, s.end, *(x for b in s.breaks for x in b))}
            for day in range((timedelta(seconds=end_s)).days + 2):
                date = self.started_at.date() + timedelta(days=day)
                for clock in clock_times:
                    offset = (datetime.combine(date, clock) - self.started_at).total_seconds()
                    if 0 < offset < end_s:
                        cuts.add(offset)
        ordered = sorted(cuts)
        result: list[Interval] = []
        for a, b in zip(ordered, ordered[1:]):
            if self.at((a + b) / 2)[0] == kind:
                if result and result[-1][1] == a:
                    result[-1] = (result[-1][0], b)
                else:
                    result.append((a, b))
        return result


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
# Interval helpers
# --------------------------------------------------------------------------------------
def _overlap(a: list[Interval], b: list[Interval]) -> list[Interval]:
    return [
        (max(s1, s2), min(e1, e2)) for s1, e1 in a for s2, e2 in b if min(e1, e2) > max(s1, s2)
    ]


def _subtract(base: Interval, holes: list[Interval]) -> list[Interval]:
    result, position = [], base[0]
    for start, end in sorted(_overlap([base], holes)):
        if start > position:
            result.append((position, start))
        position = max(position, end)
    if base[1] > position:
        result.append((position, base[1]))
    return result


def _seconds(intervals: list[Interval]) -> float:
    return sum(end - start for start, end in intervals)


def _headcount(presences: list[Presence], now_s: float) -> list[tuple[float, float, int]]:
    """(start, end, people inside) pieces that cover 0..now_s."""
    changes: dict[float, int] = {0.0: 0, now_s: 0}
    for presence in presences:
        end = now_s if presence.exit_s is None else presence.exit_s
        changes[presence.entry_s] = changes.get(presence.entry_s, 0) + 1
        changes[end] = changes.get(end, 0) - 1
    pieces, count = [], 0
    ordered = sorted(changes)
    for start, end in zip(ordered, ordered[1:]):
        count += changes[start]
        pieces.append((start, end, count))
    return pieces


# --------------------------------------------------------------------------------------
# Work status
# --------------------------------------------------------------------------------------
def still_runs(motion: list[MotionPeriod]) -> list[Interval]:
    """Periods without movement. Short gaps (hands hidden, new track ID) do not end a run;
    confirmed movement does."""
    runs: list[list[float]] = []
    open_run = False
    for period in sorted(motion, key=lambda p: p.start_s):
        if period.state == STILL:
            if open_run and period.start_s - runs[-1][1] <= config.REJOIN_GAP_S:
                runs[-1][1] = max(runs[-1][1], period.end_s)
            else:
                runs.append([period.start_s, period.end_s])
            open_run = True
        elif period.state != HIDDEN:
            open_run = False
    return [(start, end) for start, end in runs]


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
        runs = _overlap([stay], still_runs(motion))
        idle = [run for run in runs if run[1] - run[0] >= zone.inactive_limit_s]
    rest = _subtract(stay, idle)
    if zone.work_type != "tools":
        return {ACTIVE: rest, IDLE: idle, UNCLEAR: []}
    judged = [(p.start_s, p.end_s) for p in motion if p.state != HIDDEN]
    unclear = [piece for part in rest for piece in _subtract(part, judged)]
    active = [piece for part in rest for piece in _subtract(part, unclear)]
    return {ACTIVE: active, IDLE: idle, UNCLEAR: unclear}


@dataclass
class StationStatus:
    """Status of one workstation. The *_s totals are worker-seconds within working time."""

    zone: ZoneDef
    period: str  # WORK, BREAK or OFF right now
    present: int = 0
    active: int = 0
    idle: int = 0
    unclear: int = 0
    active_s: float = 0.0
    idle_s: float = 0.0
    unclear_s: float = 0.0
    away_s: float = 0.0
    break_s: float = 0.0
    expected_s: float = 0.0

    @property
    def missing(self) -> int:
        return max(0, self.zone.crew_size - self.present)

    @property
    def attendance(self) -> float | None:
        """Share of the expected worker time that was covered, 0-1."""
        return 1.0 - self.away_s / self.expected_s if self.expected_s > 0 else None

    @property
    def label(self) -> str:
        if self.period != WORK:
            return "Break" if self.period == BREAK else "Off shift"
        if self.present == 0:
            return "Empty"
        return f"{self.missing} missing" if self.missing else "Fully staffed"


class StationMonitor:
    """Work status and alerts for every workstation zone. Call update() after EventEngine.update()
    and ActivityMonitor.update(). Without an ActivityMonitor only presence is judged."""

    def __init__(
        self,
        engine: EventEngine,
        monitor: ActivityMonitor | None = None,
        schedule: Schedule | None = None,
        check_s: float = config.STATION_CHECK_S,
    ) -> None:
        self.check_s = check_s
        self.engine = engine
        self.monitor = monitor
        self.schedule = schedule or Schedule()
        self.stations = [zone for zone in engine.zones if zone.zone_type == "workstation"]
        self._alerted: set[tuple] = set()
        self._last_check = -math.inf

    def _collect(self, now_s: float) -> tuple[dict[str, list[Presence]], dict[int, list[MotionPeriod]]]:
        presences: dict[str, list[Presence]] = {zone.zone_id: [] for zone in self.stations}
        for presence in join_visits(self.engine.visits):
            # People passing through, and brief false detections, do not count. Newcomers count
            # (from their entry) once they have stayed; whoever is there at the start counts at once.
            short = presence.duration_s(now_s) < config.PASSING_BY_S and (
                presence.entry_s > 1.0 or not presence.still_inside
            )
            if presence.zone_id in presences and not short:
                presences[presence.zone_id].append(presence)
        motion: dict[int, list[MotionPeriod]] = {}
        for period in self.monitor.motion if self.monitor else []:
            motion.setdefault(period.track_id, []).append(period)
        return presences, motion

    def status(self, now_s: float) -> list[StationStatus]:
        presences, motion = self._collect(now_s)
        work = self.schedule.intervals(now_s, WORK)
        break_s = _seconds(self.schedule.intervals(now_s, BREAK))
        period = self.schedule.at(now_s)[0]
        result = []
        for zone in self.stations:
            row = StationStatus(zone, period, break_s=break_s * zone.crew_size)
            for presence in presences[zone.zone_id]:
                parts = split_presence(
                    zone, presence, [p for tid in presence.track_ids for p in motion.get(tid, [])], now_s
                )
                row.active_s += _seconds(_overlap(parts[ACTIVE], work))
                row.idle_s += _seconds(_overlap(parts[IDLE], work))
                row.unclear_s += _seconds(_overlap(parts[UNCLEAR], work))
                if presence.still_inside:
                    row.present += 1
                    latest = max(parts, key=lambda name: max((end for _, end in parts[name]), default=-1.0))
                    setattr(row, latest, getattr(row, latest) + 1)
            row.expected_s = _seconds(work) * zone.crew_size
            for start, end, count in _headcount(presences[zone.zone_id], now_s):
                missing = max(0, zone.crew_size - count)
                row.away_s += missing * _seconds(_overlap([(start, end)], work))
            result.append(row)
        return result

    def update(self, timestamp_s: float, frame_bgr: np.ndarray) -> list[SecurityEvent]:
        """Raise the alerts that became due. Checks once per check_s of video time."""
        t = float(timestamp_s)
        if not self.stations or t - self._last_check < self.check_s:
            return []
        self._last_check = t
        if self.schedule.at(t)[0] != WORK:
            return []
        work = self.schedule.intervals(t, WORK)
        # Timers restart after a break. At the very second it ends, the last interval is older.
        work_since = work[-1][0] if work and work[-1][1] == t else t
        presences, motion = self._collect(t)
        events: list[SecurityEvent] = []
        for zone in self.stations:
            events += self._check_staffing(zone, presences[zone.zone_id], work_since, t, frame_bgr)
            events += self._check_idle(zone, presences[zone.zone_id], motion, work_since, t, frame_bgr)
        return events

    def _once(self, *key) -> bool:
        """True the first time a situation is reported."""
        if key in self._alerted:
            return False
        self._alerted.add(key)
        return True

    def _check_staffing(self, zone, presences, work_since, t, frame_bgr) -> list[SecurityEvent]:
        if zone.unattended_limit_s <= 0:
            return []
        present = sum(1 for presence in presences if presence.still_inside)
        if present >= zone.crew_size:
            return []
        needed = 1 if present == 0 else zone.crew_size
        since = work_since
        for _, end, count in _headcount(presences, t):
            if count >= needed:
                since = max(since, end)
        if t - since < zone.unattended_limit_s:
            return []
        event_type = EVENT_UNATTENDED if present == 0 else EVENT_UNDERSTAFFED
        if not self._once(event_type, zone.zone_id, round(since, 1)):
            return []
        what = "has been empty" if present == 0 else f"has had fewer than {zone.crew_size} workers (now {present})"
        text = (
            f"'{zone.name}' {what} for {t - since:.0f} s (limit {zone.unattended_limit_s:g} s, "
            f"since {format_timestamp(since)})."
        )
        return [self.engine.raise_event(event_type, NO_PERSON, zone, t, text, frame_bgr)]

    def _check_idle(self, zone, presences, motion, work_since, t, frame_bgr) -> list[SecurityEvent]:
        events: list[SecurityEvent] = []
        for presence in presences:
            if not presence.still_inside:
                continue
            periods = [p for tid in presence.track_ids for p in motion.get(tid, [])]
            idle = split_presence(zone, presence, periods, t)[IDLE]
            if not idle or t - idle[-1][1] > self.check_s:
                continue
            since = max(idle[-1][0], work_since)
            if t - since >= zone.inactive_limit_s and self._once(
                EVENT_INACTIVITY, zone.zone_id, presence.visit_no, round(since, 1)
            ):
                text = (
                    f"Person ID {presence.track_ids[-1]} is possibly idle in '{zone.name}': no movement for "
                    f"{t - since:.0f} s (limit {zone.inactive_limit_s:g} s, since {format_timestamp(since)}). "
                    "Please check."
                )
                events.append(
                    self.engine.raise_event(EVENT_INACTIVITY, presence.track_ids[-1], zone, t, text, frame_bgr)
                )
        return events
