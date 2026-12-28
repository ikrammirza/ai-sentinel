"""Joining visits across a lost track for AI Sentinel.

join_visits() joins a visit whose track was lost with a visit that appears inside the same zone,
close to the same place, within REJOIN_GAP_S. It links track IDs only; it never names a person.
All times are VIDEO seconds. No Streamlit imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sentinel import config
from sentinel.zones.presence import END_LOST, ZoneVisitRecord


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
