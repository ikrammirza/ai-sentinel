"""Zone analytics for AI Sentinel: occupancy and time per zone.

Pure calculations on the visit records kept by event_engine.EventEngine. No Streamlit, model
or database code. All times are VIDEO seconds.

"People" here means ByteTrack IDs. If a person is lost and gets a new ID, their time is split
over two IDs.
"""

from __future__ import annotations

from sentinel.zones.engine import ZoneDef
from sentinel.zones.presence import END_RUN, ZoneVisitRecord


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
