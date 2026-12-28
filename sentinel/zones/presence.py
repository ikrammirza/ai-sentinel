"""Zone presence tracking for AI Sentinel: who is inside which zone, and every confirmed visit.

Consumes tracked person detections (tracker IDs and boxes) and keeps, for every track and every
zone, an independent state: a side change is confirmed only after `transition_frames` processed
frames (filters jitter at the zone edge), and a track that disappears while inside is closed after
`lost_timeout_s`. Every confirmed stay becomes a ZoneVisitRecord.

It raises no events and takes no snapshots: update() returns one PresenceStep per person and zone
(and one per visit closed because its track was lost), in processing order, and the caller decides
what to do with them (see zones/engine.py).

All timing uses VIDEO timestamps passed in by the caller, never wall-clock time. No OpenCV,
model or Streamlit code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sentinel.zones.geometry import bottom_center, point_in_polygon

if TYPE_CHECKING:  # pragma: no cover
    from sentinel.zones.engine import ZoneDef

# Why a visit ended.
END_LEFT = "left"  # the person was seen leaving
END_LOST = "track_lost"  # the track disappeared while inside
END_RUN = "run_ended"  # still inside when the video or the run ended

# What happened in a PresenceStep.
ENTERED = "entered"
LEFT = "left"
LOST = "lost"


@dataclass
class ZoneVisitRecord:
    """One confirmed stay of one person in one zone. exit_s is None while it is in progress."""

    visit_no: int
    track_id: int
    zone_id: str
    zone_name: str
    zone_type: str
    entry_s: float
    exit_s: float | None = None
    end_reason: str | None = None
    # Used to recognise a person who was lost and comes back under a new track ID.
    appeared_inside: bool = False  # first seen inside, not seen walking in
    first_box: tuple[int, int, int, int] | None = None
    last_box: tuple[int, int, int, int] | None = None

    @property
    def still_inside(self) -> bool:
        return self.exit_s is None or self.end_reason == END_RUN

    def duration_s(self, now_s: float) -> float:
        return max(0.0, (now_s if self.exit_s is None else self.exit_s) - self.entry_s)


@dataclass
class PresenceStep:
    """The state of one person with respect to one zone after one processed frame.

    change is None (no confirmed change), ENTERED, LEFT or LOST (track gone while inside).
    at_s is when the change happened: the first frame on the new side for ENTERED and LEFT,
    the last sighting for LOST. dwell_s is the time inside for LEFT and LOST.
    """

    track_id: int
    zone: "ZoneDef"
    change: str | None
    inside: bool  # confirmed state after this step
    entry_s: float | None  # start of the current stay while inside
    record: ZoneVisitRecord | None  # the visit in progress (or the one just closed for LEFT/LOST)
    at_s: float = 0.0
    dwell_s: float = 0.0
    seen_outside: bool = False  # for ENTERED: walked in (True) or first observed inside (False)


@dataclass
class _ZoneVisit:
    """State of ONE person with respect to ONE zone."""

    candidate: bool  # latest observed side: True = inside the zone
    candidate_since: float  # video time when the candidate side was first observed
    candidate_count: int = 0  # consecutive processed frames on the candidate side
    inside: bool = False  # CONFIRMED state (changes only after transition_frames frames)
    seen_outside: bool = False
    entry_time: float | None = None
    record: ZoneVisitRecord | None = None  # the visit in progress


@dataclass
class _TrackState:
    """One tracked person (one tracker ID), with an independent visit state per zone."""

    last_seen: float
    zones: dict[str, _ZoneVisit] = field(default_factory=dict)


class ZonePresence:
    """Presence of tracked people in any number of independent, possibly overlapping zones."""

    def __init__(self, zones: list["ZoneDef"], transition_frames: int, lost_timeout_s: float) -> None:
        self.zones = list(zones)
        self.transition_frames = int(transition_frames)
        self.lost_timeout_s = float(lost_timeout_s)
        self.reset()

    def reset(self) -> None:
        self.visits: list[ZoneVisitRecord] = []  # every zone, in order of confirmation
        self._tracks: dict[int, _TrackState] = {}
        self._geometry_size: tuple[int, int] | None = None
        self._polygons: dict[str, list[tuple[float, float]]] = {}

    def finalize(self, timestamp_s: float) -> None:
        """Close the visits still in progress when a run ends."""
        for record in self.visits:
            if record.exit_s is None:
                record.exit_s = max(record.entry_s, float(timestamp_s))
                record.end_reason = END_RUN

    # ---------- queries ----------
    def inside_counts(self) -> dict[str, int]:
        """zone_id -> number of people confirmed inside."""
        counts = {zone.zone_id: 0 for zone in self.zones}
        for track in self._tracks.values():
            for zone_id, visit in track.zones.items():
                if visit.inside and zone_id in counts:
                    counts[zone_id] += 1
        return counts

    def occupants_by_zone(self, timestamp_s: float) -> dict[str, list[tuple[int, float]]]:
        """zone_id -> [(track_id, seconds inside so far)] for everyone confirmed inside."""
        result: dict[str, list[tuple[int, float]]] = {zone.zone_id: [] for zone in self.zones}
        for track_id, track in self._tracks.items():
            for zone_id, visit in track.zones.items():
                if zone_id in result and visit.inside and visit.entry_time is not None:
                    result[zone_id].append((track_id, max(0.0, timestamp_s - visit.entry_time)))
        for items in result.values():
            items.sort()
        return result

    # ---------- main entry point ----------
    def update(self, detections: list[dict], timestamp_s: float, width: int, height: int) -> list[PresenceStep]:
        """Process one frame of a width x height picture. Call once per processed frame, in order.

        Only people with a confirmed tracker ID are evaluated. Returns one step per (person, zone)
        in detection order, then one LOST step per visit closed because its track disappeared.
        """
        self._ensure_geometry(width, height)
        t = float(timestamp_s)
        steps: list[PresenceStep] = []
        seen: set[int] = set()

        for det in detections or []:
            if det.get("label") != "PERSON" or det.get("track_id") is None:
                continue
            track_id = int(det["track_id"])
            if track_id in seen:
                continue
            seen.add(track_id)

            foot = bottom_center(det["bbox"])
            track = self._tracks.get(track_id)
            if track is None:
                track = _TrackState(last_seen=t)
                self._tracks[track_id] = track
            track.last_seen = t

            # The SAME track ID is checked against EVERY zone, each with its own state.
            for zone in self.zones:
                steps.append(self._update_zone_visit(zone, track, track_id, foot, t))
                record = track.zones[zone.zone_id].record
                if record is not None:
                    record.first_box = record.first_box or det["bbox"]
                    record.last_box = det["bbox"]

        # IDs that were not seen in this frame (no people, or the track disappeared).
        for track_id in [tid for tid in self._tracks if tid not in seen]:
            track = self._tracks[track_id]
            if t - track.last_seen < self.lost_timeout_s:
                continue  # short gap: keep the visits going
            for zone in self.zones:
                visit = track.zones.get(zone.zone_id)
                if visit is not None and visit.inside and visit.entry_time is not None:
                    record = visit.record
                    self._close_visit(visit, track.last_seen, END_LOST)
                    steps.append(
                        PresenceStep(
                            track_id, zone, LOST, True, visit.entry_time, record,
                            at_s=track.last_seen, dwell_s=track.last_seen - visit.entry_time,
                        )
                    )
            del self._tracks[track_id]

        return steps

    # ---------- internals ----------
    def _open_visit(self, visit: _ZoneVisit, zone: "ZoneDef", track_id: int) -> None:
        visit.record = ZoneVisitRecord(
            visit_no=len(self.visits) + 1,
            track_id=track_id,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            zone_type=zone.zone_type,
            entry_s=visit.entry_time,
            appeared_inside=not visit.seen_outside,
        )
        self.visits.append(visit.record)

    @staticmethod
    def _close_visit(visit: _ZoneVisit, exit_s: float, reason: str) -> None:
        if visit.record is not None:
            visit.record.exit_s = exit_s
            visit.record.end_reason = reason
            visit.record = None

    def _update_zone_visit(
        self, zone: "ZoneDef", track: _TrackState, track_id: int, foot: tuple[float, float], t: float
    ) -> PresenceStep:
        """Advance one person's state for one zone."""
        inside_now = point_in_polygon(foot, self._polygons[zone.zone_id])

        visit = track.zones.get(zone.zone_id)
        if visit is None:
            visit = _ZoneVisit(candidate=inside_now, candidate_since=t)
            track.zones[zone.zone_id] = visit
        if not inside_now:
            visit.seen_outside = True

        # Debounce: a side must persist for transition_frames processed frames.
        if inside_now == visit.candidate:
            visit.candidate_count += 1
        else:
            visit.candidate = inside_now
            visit.candidate_since = t
            visit.candidate_count = 1

        if visit.candidate != visit.inside and visit.candidate_count >= self.transition_frames:
            if visit.candidate:  # outside -> inside
                visit.inside = True
                visit.entry_time = visit.candidate_since
                self._open_visit(visit, zone, track_id)
                return PresenceStep(
                    track_id, zone, ENTERED, True, visit.entry_time, visit.record,
                    at_s=visit.candidate_since, seen_outside=visit.seen_outside,
                )
            # inside -> outside
            dwell = visit.candidate_since - visit.entry_time
            record = visit.record
            visit.inside = False
            visit.entry_time = None
            self._close_visit(visit, visit.candidate_since, END_LEFT)
            return PresenceStep(
                track_id, zone, LEFT, False, None, record, at_s=visit.candidate_since, dwell_s=dwell
            )

        return PresenceStep(track_id, zone, None, visit.inside, visit.entry_time, visit.record)

    def _ensure_geometry(self, width: int, height: int) -> None:
        if self._geometry_size == (width, height):
            return
        sx, sy = max(width - 1, 1), max(height - 1, 1)
        self._polygons = {zone.zone_id: [(x * sx, y * sy) for x, y in zone.polygon_norm] for zone in self.zones}
        self._geometry_size = (width, height)
