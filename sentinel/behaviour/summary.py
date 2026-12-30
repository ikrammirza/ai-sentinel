"""Summaries of recorded behaviour periods, for the Monitoring page. Pure functions on the plain rows of
Database.session_facts(). Not a productivity score: a count of seconds per cue.
"""

from __future__ import annotations

from sentinel.behaviour.labels import engagement


def engagement_seconds(
    behaviours: list[dict], visits: list[dict], zone_profiles: dict[int, str], now_s: float
) -> dict[int, dict[str, float]]:
    """track_id -> seconds per engagement class (see labels.engagement). Each moment of a behaviour
    period counts with the work profile of the zone the person stood in then (the earliest visit when
    zones overlap), or with no profile outside every zone.

    behaviours: rows with track_id, behaviour, start_s, end_s. visits: rows with track_id,
    session_zone_id, entry_s, exit_s (None while inside). zone_profiles: session zone id -> profile."""
    by_track: dict[int, list[dict]] = {}
    for visit in sorted(visits, key=lambda v: v["entry_s"]):
        by_track.setdefault(visit["track_id"], []).append(visit)

    result: dict[int, dict[str, float]] = {}
    for period in behaviours:
        start, end = period["start_s"], period["end_s"]
        if end <= start:
            continue
        stays = [
            (v["entry_s"], now_s if v["exit_s"] is None else v["exit_s"], zone_profiles.get(v["session_zone_id"]))
            for v in by_track.get(period["track_id"], [])
        ]
        cuts = sorted({start, end, *(t for a, b, _ in stays for t in (a, b) if start < t < end)})
        row = result.setdefault(period["track_id"], {})
        for lo, hi in zip(cuts, cuts[1:]):
            middle = (lo + hi) / 2
            profile = next((p for a, b, p in stays if a <= middle < b), None)
            kind = engagement(period["behaviour"], profile)
            row[kind] = row.get(kind, 0.0) + (hi - lo)
    return result
