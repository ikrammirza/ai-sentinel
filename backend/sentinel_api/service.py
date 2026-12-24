"""Event storage and per-person reports."""

from collections import defaultdict
from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from . import settings
from .dwell import Sample, appearances, merge_intervals, zone_visits
from .models import Event, Person, Track, Zone
from .schemas import Appearance, EventIn, IngestResult, PersonTimeline, ZoneTime, ZoneVisit


def store_events(session: Session, events: list[EventIn]) -> IngestResult:
    """Save a batch. The newest person_id given for a track wins; null never clears it."""
    people: dict[tuple[str, int], str | None] = {}
    for event in sorted(events, key=lambda e: e.time):
        key = (event.camera_id, event.track_id)
        people[key] = event.person_id or people.get(key)

    # Sorted, so two cameras posting at the same time lock rows in the same order.
    if person_ids := sorted({p for p in people.values() if p}):
        session.execute(
            insert(Person).on_conflict_do_nothing(), [{"id": p} for p in person_ids]
        )

    track_pks = {}
    for (camera_id, track_id), person_id in sorted(people.items(), key=lambda kv: kv[0]):
        new = insert(Track).values(camera_id=camera_id, track_id=track_id, person_id=person_id)
        track_pks[camera_id, track_id] = session.scalar(
            new.on_conflict_do_update(
                index_elements=["camera_id", "track_id"],
                set_={"person_id": func.coalesce(new.excluded.person_id, Track.person_id)},
            ).returning(Track.id)
        )

    rows = [
        {
            "track_pk": track_pks[e.camera_id, e.track_id],
            "time": e.time,
            "foot_x": e.foot.x,
            "foot_y": e.foot.y,
            "bbox": e.bbox,
            "snapshot": e.snapshot,
        }
        for e in events
    ]
    saved = session.scalars(
        insert(Event).on_conflict_do_nothing().returning(Event.id), rows
    ).all()
    return IngestResult(accepted=len(saved), duplicates=len(events) - len(saved))


def build_timelines(session: Session, person_id: str | None = None) -> list[PersonTimeline]:
    """Timelines for everyone, or for one person, ordered by first sighting.

    Computed from the stored events on every call, so late matches and edited zones are
    always reflected. That is fast enough for demo-length videos.
    """
    query = (
        select(Track.person_id, Track.camera_id, Track.id, Event.time, Event.foot_x, Event.foot_y)
        .join(Event, Event.track_pk == Track.id)
        .where(Track.person_id.is_not(None))
        .order_by(Event.time)
    )
    if person_id is not None:
        query = query.where(Track.person_id == person_id)

    # person -> camera -> track -> samples
    people = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for person, camera, track, time, x, y in session.execute(query):
        people[person][camera][track].append(Sample(time, x, y))

    zones = defaultdict(list)
    for zone in session.scalars(select(Zone).order_by(Zone.id)):
        zones[zone.camera_id].append(zone)

    timelines = [_timeline(person, cameras, zones) for person, cameras in people.items()]
    return sorted(timelines, key=lambda t: t.first_seen)


def _timeline(person_id, cameras, zones) -> PersonTimeline:
    gap = timedelta(seconds=settings.LOST_TRACK_TIMEOUT_S)
    seen: list[Appearance] = []
    visits: list[ZoneVisit] = []
    zone_times: list[ZoneTime] = []

    for camera_id, tracks in cameras.items():
        spans = merge_intervals([i for s in tracks.values() for i in appearances(s, gap)], gap)
        seen += [
            Appearance(camera_id=camera_id, start=i.start, end=i.end, seconds=i.seconds)
            for i in spans
        ]
        for zone in zones[camera_id]:
            found = merge_intervals(
                [
                    i
                    for samples in tracks.values()
                    for i in zone_visits(samples, zone.polygon, settings.CONFIRM_SAMPLES, gap)
                ],
                gap,
            )
            if not found:
                continue
            about = {
                "camera_id": camera_id,
                "zone_id": zone.id,
                "zone_name": zone.name,
                "restricted": zone.restricted,
            }
            visits += [
                ZoneVisit(
                    **about,
                    start=i.start,
                    end=i.end,
                    seconds=i.seconds,
                    exit_observed=i.exit_observed,
                )
                for i in found
            ]
            zone_times.append(
                ZoneTime(**about, visits=len(found), seconds=sum(i.seconds for i in found))
            )

    seen.sort(key=lambda a: a.start)
    visits.sort(key=lambda v: v.start)
    return PersonTimeline(
        person_id=person_id,
        first_seen=seen[0].start,
        last_seen=max(a.end for a in seen),
        zone_times=zone_times,
        appearances=seen,
        zone_visits=visits,
    )
