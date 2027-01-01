"""Summaries of recorded object interactions, for the Monitoring page. Pure functions on the plain rows
of Database.session_facts()["interactions"]. Not a productivity score: a count of seconds per activity.
"""

from __future__ import annotations


def interaction_totals(interactions: list[dict]) -> dict[int, list[tuple[str, int, float]]]:
    """track_id -> (description, number of periods, seconds), longest first. Periods of the same
    description that overlap (two hands on two objects of the same name) count once."""
    spans: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for row in interactions:
        if row["end_s"] > row["start_s"]:
            spans.setdefault((row["track_id"], row["description"]), []).append((row["start_s"], row["end_s"]))
    result: dict[int, list[tuple[str, int, float]]] = {}
    for (track_id, description), periods in spans.items():
        result.setdefault(track_id, []).append((description, len(periods), merged_seconds(periods)))
    for rows in result.values():
        rows.sort(key=lambda r: (-r[2], r[0]))
    return result


def merged_seconds(periods: list[tuple[float, float]]) -> float:
    """Total length of the periods, counting overlaps once."""
    total, end = 0.0, float("-inf")
    for lo, hi in sorted(periods):
        if hi <= end:
            continue
        total += hi - max(lo, end)
        end = hi
    return total


def object_use(interactions: list[dict]) -> dict[int, tuple[float, set[int]]]:
    """object_no -> (seconds someone had their hands on it, sat on it or looked at it, counting
    overlaps once; the track ids who did). Objects found in the hands (no object number) are left out."""
    spans: dict[int, list[tuple[float, float]]] = {}
    people: dict[int, set[int]] = {}
    for row in interactions:
        if row.get("object_no") is None or row["end_s"] <= row["start_s"]:
            continue
        spans.setdefault(row["object_no"], []).append((row["start_s"], row["end_s"]))
        people.setdefault(row["object_no"], set()).add(row["track_id"])
    return {no: (merged_seconds(periods), people[no]) for no, periods in spans.items()}
