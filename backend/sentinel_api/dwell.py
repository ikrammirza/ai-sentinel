"""Turns foot positions into appearances and zone visits. Pure functions, no database."""

from dataclasses import dataclass
from datetime import datetime, timedelta

from .geometry import Point, point_in_polygon


@dataclass(frozen=True)
class Sample:
    time: datetime
    x: float
    y: float


@dataclass(frozen=True)
class Interval:
    start: datetime
    end: datetime
    # False when the track was lost or the data ended before the person was seen leaving.
    exit_observed: bool = False

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


def appearances(samples: list[Sample], gap: timedelta) -> list[Interval]:
    """Periods in which one track was visible. Samples must be in time order."""
    found: list[Interval] = []
    for sample in samples:
        if found and sample.time - found[-1].end <= gap:
            found[-1] = Interval(found[-1].start, sample.time)
        else:
            found.append(Interval(sample.time, sample.time))
    return found


def zone_visits(
    samples: list[Sample], polygon: list[Point], confirm: int, gap: timedelta
) -> list[Interval]:
    """Visits of one track to one zone. Samples must be in time order.

    Entering or leaving counts only after `confirm` samples in a row on the new side, and
    is then dated to the first of them. This ignores jitter at the zone edge.
    """
    visits: list[Interval] = []
    entered: datetime | None = None  # start of the confirmed visit
    side = False  # latest observed side, True = inside
    side_since: datetime | None = None
    side_count = 0
    previous: datetime | None = None

    def close_lost_visit() -> None:
        if entered is not None:
            # If they had already stepped out, that is the better exit time.
            visits.append(Interval(entered, previous if side else side_since, not side))

    for sample in samples:
        if previous is not None and sample.time - previous > gap:
            close_lost_visit()
            entered, side_count = None, 0

        now_inside = point_in_polygon(sample.x, sample.y, polygon)
        if side_count == 0 or now_inside != side:
            side, side_since, side_count = now_inside, sample.time, 0
        side_count += 1

        if side_count >= confirm:
            if side and entered is None:
                entered = side_since
            elif not side and entered is not None:
                visits.append(Interval(entered, side_since, True))
                entered = None
        previous = sample.time

    close_lost_visit()
    return visits


def merge_intervals(intervals: list[Interval], gap: timedelta) -> list[Interval]:
    """Join intervals of the same person that came from different tracks.

    Overlaps are joined so time is not counted twice. A short gap is joined only if the
    exit was not observed, which is what a tracker ID switch looks like.
    """
    merged: list[Interval] = []
    for item in sorted(intervals, key=lambda i: i.start):
        last = merged[-1] if merged else None
        if last and item.start <= last.end + (timedelta(0) if last.exit_observed else gap):
            latest = item if item.end >= last.end else last
            merged[-1] = Interval(last.start, latest.end, latest.exit_observed)
        else:
            merged.append(item)
    return merged
