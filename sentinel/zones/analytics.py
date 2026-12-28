"""Zone analytics for AI Sentinel: occupancy, time per zone and movement between zones.

Pure calculations on the visit records kept by event_engine.EventEngine. No Streamlit, model
or database code. All times are VIDEO seconds.

"People" here means ByteTrack IDs. If a person is lost and gets a new ID, their time is split
over two IDs and the movement between the two is not seen.
"""

from __future__ import annotations

from dataclasses import dataclass

from sentinel.zones.engine import ZoneDef
from sentinel.zones.presence import END_RUN, ZoneVisitRecord


@dataclass(frozen=True)
class Movement:
    """One person going from one zone to a different one."""

    track_id: int
    from_zone_id: str
    to_zone_id: str
    left_s: float
    arrived_s: float

    @property
    def travel_s(self) -> float:
        return max(0.0, self.arrived_s - self.left_s)  # 0 when the zones overlap


def peak_occupancy(visits: list[ZoneVisitRecord]) -> int:
    """Highest number of people inside at the same moment (visits of ONE zone)."""
    changes: list[tuple[float, int]] = []
    for visit in visits:
        changes.append((visit.entry_s, 1))
        if visit.exit_s is not None and visit.end_reason != END_RUN:
            changes.append((visit.exit_s, -1))
    # At equal times -1 sorts first: one person replacing another is not two people.
    current = peak = 0
    for _, change in sorted(changes):
        current += change
        peak = max(peak, current)
    return peak


def summarize_zones(zones: list[ZoneDef], visits: list[ZoneVisitRecord], now_s: float) -> list[dict]:
    """One summary per zone. Visits still in progress count up to now_s."""
    by_zone: dict[str, list[ZoneVisitRecord]] = {zone.zone_id: [] for zone in zones}
    for visit in visits:
        if visit.zone_id in by_zone:
            by_zone[visit.zone_id].append(visit)

    summary = []
    for zone in zones:
        items = by_zone[zone.zone_id]
        durations = [visit.duration_s(now_s) for visit in items]
        summary.append(
            {
                "zone_id": zone.zone_id,
                "name": zone.name,
                "zone_type": zone.zone_type,
                "inside_now": sum(1 for visit in items if visit.still_inside),
                "peak": peak_occupancy(items),
                "visits": len(items),
                "people": len({visit.track_id for visit in items}),
                "total_s": sum(durations),
                "average_s": sum(durations) / len(durations) if durations else 0.0,
                "longest_s": max(durations, default=0.0),
            }
        )
    return summary


def find_movements(visits: list[ZoneVisitRecord]) -> list[Movement]:
    """Zone-to-zone movements, in order of arrival.

    The origin of a visit is the zone the same person left most recently. Zones may overlap:
    stepping into a small zone inside a larger one is not a movement, because the person has
    not left the larger zone. Leaving a zone and returning to it is not a movement either.
    """
    by_track: dict[int, list[ZoneVisitRecord]] = {}
    for visit in visits:
        by_track.setdefault(visit.track_id, []).append(visit)

    movements: list[Movement] = []
    for track_id, items in by_track.items():
        for target in items:
            target_end = float("inf") if target.still_inside else target.exit_s
            origins = [
                visit
                for visit in items
                if visit is not target
                and not visit.still_inside
                and visit.entry_s < target.entry_s
                and visit.exit_s <= target_end
            ]
            if not origins:
                continue
            origin = max(origins, key=lambda visit: (visit.exit_s, visit.entry_s))
            if origin.zone_id != target.zone_id:
                movements.append(
                    Movement(track_id, origin.zone_id, target.zone_id, origin.exit_s, target.entry_s)
                )
    movements.sort(key=lambda move: (move.arrived_s, move.track_id))
    return movements


def summarize_movements(movements: list[Movement]) -> list[dict]:
    """Count movements per (from, to) pair, most frequent first."""
    pairs: dict[tuple[str, str], list[Movement]] = {}
    for move in movements:
        pairs.setdefault((move.from_zone_id, move.to_zone_id), []).append(move)
    rows = [
        {
            "from_zone_id": origin,
            "to_zone_id": target,
            "count": len(items),
            "average_travel_s": sum(move.travel_s for move in items) / len(items),
        }
        for (origin, target), items in pairs.items()
    ]
    rows.sort(key=lambda row: -row["count"])
    return rows
