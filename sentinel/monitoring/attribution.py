"""Worker zone time for AI Sentinel: which worker each zone visit belongs to, and for how long.

Combines a session's zone visits (by tracker ID) with the operator's identity links ("Person 7 is
Worker A from t1 to t2"). A visit is cut wherever its track's identity changes, so a correction made
from a moment on moves only the time after that moment. Time not covered by a confirmed link stays
with the tracker ID (unidentified) and is never given to a worker.

Time in a zone means presence in the zone's area. It says nothing about whether the person was
working; posture and movement are separate facts.

Pure calculations on rows already stored for one session: no Streamlit, OpenCV or database code.
All times are session seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sentinel.intervals import merge, total_seconds
from sentinel.zones.presence import END_LEFT, END_LOST, END_RUN

if TYPE_CHECKING:  # pragma: no cover
    from sentinel.storage.database import IdentityLink, SessionZone

# Who a piece of a visit belongs to.
IDENTIFIED = "identified"  # a registered worker
NOT_A_WORKER = "not_a_worker"  # the operator said this person is not a worker
UNIDENTIFIED = "unidentified"  # no confirmed identity: shown by the tracker ID only

# How a piece starts.
ENTRY_WALKED_IN = "walked_in"  # seen crossing into the zone
ENTRY_SEEN_INSIDE = "seen_inside"  # already inside when first seen: the real entry may be earlier
ENTRY_IDENTITY_STARTS = "identity_starts"  # the visit went on; the identity changed here

# How a piece ends.
EXIT_LEFT = "left"
EXIT_LOST = "lost"  # the track disappeared while inside
EXIT_SESSION_ENDED = "session_ended"  # still inside when the session ended
EXIT_IDENTITY_ENDS = "identity_ends"  # the visit went on under another identity
EXIT_STILL_INSIDE = "still_inside"  # the session is running and the person is inside now
EXIT_UNRECORDED = "unrecorded"  # the session closed without recording an exit (e.g. interrupted)

# A worker's state in a zone.
STATUS_INSIDE = "inside"
STATUS_OUTSIDE = "outside"
STATUS_SESSION_ENDED = "session_ended"
STATUS_UNRECORDED = "unrecorded"  # the session ended without recording the worker's exit

_END_EXITS = {END_LEFT: EXIT_LEFT, END_LOST: EXIT_LOST, END_RUN: EXIT_SESSION_ENDED}


@dataclass(frozen=True)
class VisitPiece:
    """The part of one zone visit that belongs to one identity."""

    visit_no: int
    track_id: int
    session_zone_id: int
    zone_name: str
    identity: str  # IDENTIFIED, NOT_A_WORKER or UNIDENTIFIED
    worker_id: int | None
    worker_name: str | None
    worker_code: str | None
    start_s: float
    end_s: float  # for an open or unrecorded piece: the time analysed so far
    exit_s: float | None  # None while still inside, or when no exit was recorded
    entry_note: str  # ENTRY_*
    exit_note: str  # EXIT_*
    assigned: bool | None  # is the worker assigned to this zone (None: not a worker)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    @property
    def inside_now(self) -> bool:
        return self.exit_note == EXIT_STILL_INSIDE


@dataclass(frozen=True)
class WorkerZoneTime:
    """One worker's presence in one zone over a session. Visits through several tracker IDs that
    overlap in time are counted once."""

    worker_id: int
    worker_name: str
    worker_code: str
    session_zone_id: int
    zone_name: str
    assigned: bool
    visits: int
    first_entry_s: float
    last_exit_s: float | None  # None while inside, or when the last exit was not recorded
    time_s: float
    status: str  # STATUS_*


def attribute_visits(
    visits: list[dict],
    links: list["IdentityLink"],
    zones: list["SessionZone"],
    now_s: float,
    session_open: bool,
) -> list[VisitPiece]:
    """Cut each visit where its track's identity changes.

    visits: rows of Database.session_facts()["visits"]. links: the session's current links
    (Database.track_links); only confirmed ones count. now_s: the session time analysed so far.
    session_open: True while the session is running or paused; a visit without an exit is then in
    progress, otherwise its exit was never recorded.
    """
    assigned = {zone.id: set(zone.worker_ids) for zone in zones}
    by_track: dict[int, list] = {}
    for link in links:
        if link.status == "confirmed" and link.superseded_at is None:
            by_track.setdefault(link.track_id, []).append(link)

    pieces: list[VisitPiece] = []
    for visit in visits:
        track_links = by_track.get(visit["track_id"], [])
        entry = float(visit["entry_s"])
        end = max(entry, float(visit["exit_s"]) if visit["exit_s"] is not None else float(now_s))
        cuts = sorted({entry, end} | {t for link in track_links for t in (link.from_s, link.to_s)
                                      if t is not None and entry < t < end})
        spans = list(zip(cuts, cuts[1:])) or [(entry, end)]

        # Consecutive spans with the same identity form one piece.
        groups: list[list] = []  # [start, end, link or None]
        for start, stop in spans:
            link = next((link for link in track_links if link.covers(start)), None)
            if groups and _same_identity(groups[-1][2], link):
                groups[-1][1] = stop
            else:
                groups.append([start, stop, link])

        if visit["exit_s"] is not None:
            last_exit_note, last_exit = _END_EXITS.get(visit["end_reason"], EXIT_LEFT), float(visit["exit_s"])
        else:
            last_exit_note, last_exit = (EXIT_STILL_INSIDE if session_open else EXIT_UNRECORDED), None
        first_entry_note = ENTRY_SEEN_INSIDE if visit["entry_kind"] == "first_seen_inside" else ENTRY_WALKED_IN

        for index, (start, stop, link) in enumerate(groups):
            last = index == len(groups) - 1
            worker_id = link.worker_id if link is not None else None
            if link is None:
                identity = UNIDENTIFIED
            else:
                identity = NOT_A_WORKER if worker_id is None else IDENTIFIED
            pieces.append(
                VisitPiece(
                    visit_no=visit["visit_no"],
                    track_id=visit["track_id"],
                    session_zone_id=visit["session_zone_id"],
                    zone_name=visit["zone_name"],
                    identity=identity,
                    worker_id=worker_id,
                    worker_name=link.worker_name if worker_id is not None else None,
                    worker_code=link.worker_code if worker_id is not None else None,
                    start_s=start,
                    end_s=stop,
                    exit_s=last_exit if last else stop,
                    entry_note=first_entry_note if index == 0 else ENTRY_IDENTITY_STARTS,
                    exit_note=last_exit_note if last else EXIT_IDENTITY_ENDS,
                    assigned=(worker_id in assigned.get(visit["session_zone_id"], set())) if worker_id is not None else None,
                )
            )
    pieces.sort(key=lambda piece: (piece.start_s, piece.visit_no))
    return pieces


def worker_zone_times(pieces: list[VisitPiece], zones: list["SessionZone"], session_open: bool) -> list[WorkerZoneTime]:
    """One row per identified worker and zone, by worker name and then zone order. Unidentified and
    "not a worker" pieces are left out."""
    groups: dict[tuple[int, int], list[VisitPiece]] = {}
    for piece in pieces:
        if piece.identity == IDENTIFIED:
            groups.setdefault((piece.worker_id, piece.session_zone_id), []).append(piece)
    order = {zone.id: zone.position for zone in zones}

    rows = []
    for (worker_id, zone_id), items in groups.items():
        latest = max(items, key=lambda piece: (piece.end_s, piece.start_s))
        if any(piece.inside_now for piece in items):
            status = STATUS_INSIDE
        elif latest.exit_note == EXIT_UNRECORDED:
            status = STATUS_UNRECORDED
        else:
            status = STATUS_OUTSIDE if session_open else STATUS_SESSION_ENDED
        rows.append(
            WorkerZoneTime(
                worker_id=worker_id,
                worker_name=items[0].worker_name or f"Worker {worker_id}",
                worker_code=items[0].worker_code or "",
                session_zone_id=zone_id,
                zone_name=items[0].zone_name,
                assigned=bool(items[0].assigned),
                visits=len(items),
                first_entry_s=min(piece.start_s for piece in items),
                last_exit_s=None if status == STATUS_INSIDE else latest.exit_s,
                time_s=total_seconds(merge([(piece.start_s, piece.end_s) for piece in items])),
                status=status,
            )
        )
    rows.sort(key=lambda row: (row.worker_name.lower(), row.worker_id, order.get(row.session_zone_id, 0)))
    return rows


@dataclass(frozen=True)
class WorkerActivity:
    """One identified worker's visible time and posture time over a session. Periods of several
    tracker IDs that overlap in time are counted once."""

    worker_id: int
    worker_name: str
    worker_code: str
    track_ids: tuple[int, ...]
    visible_s: float
    posture_s: dict[str, float]  # posture -> seconds (standing, walking, sitting, unknown)


def worker_activity(visible: list[dict], postures: list[dict], links: list["IdentityLink"]) -> list[WorkerActivity]:
    """Visible and posture time per identified worker, by worker name.

    visible: rows of Database.session_facts()["visible"]; postures: its "postures" rows. Only the part
    of a period covered by a confirmed worker link counts for that worker; the rest stays with the
    tracker ID. Posture is what the body looked like, not whether the person was working."""
    by_track: dict[int, list] = {}
    for link in links:
        if link.status == "confirmed" and link.superseded_at is None and link.worker_id is not None:
            by_track.setdefault(link.track_id, []).append(link)

    def spans(track_id: int, start: float, end: float):
        for link in by_track.get(track_id, []):
            lo, hi = max(start, link.from_s), min(end, float("inf") if link.to_s is None else link.to_s)
            if hi > lo:
                yield link, (lo, hi)

    workers: dict[int, dict] = {}

    def worker(link) -> dict:
        return workers.setdefault(link.worker_id, {"name": link.worker_name or f"Worker {link.worker_id}",
                                                   "code": link.worker_code or "", "tracks": set(),
                                                   "visible": [], "postures": {}})

    for period in visible:
        for link, span in spans(period["track_id"], period["start_s"], period["end_s"]):
            entry = worker(link)
            entry["visible"].append(span)
            entry["tracks"].add(period["track_id"])
    for period in postures:
        for link, span in spans(period["track_id"], period["start_s"], period["end_s"]):
            worker(link)["postures"].setdefault(period["posture"], []).append(span)

    rows = [
        WorkerActivity(
            worker_id=worker_id,
            worker_name=entry["name"],
            worker_code=entry["code"],
            track_ids=tuple(sorted(entry["tracks"])),
            visible_s=total_seconds(merge(entry["visible"])),
            posture_s={state: total_seconds(merge(items)) for state, items in entry["postures"].items()},
        )
        for worker_id, entry in workers.items()
    ]
    rows.sort(key=lambda row: (row.worker_name.lower(), row.worker_id))
    return rows


def _same_identity(a, b) -> bool:
    """Two links (or None, unidentified) that stand for the same identity."""
    if a is None or b is None:
        return a is None and b is None
    return a.worker_id == b.worker_id
