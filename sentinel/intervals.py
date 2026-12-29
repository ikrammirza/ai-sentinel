"""Time-interval arithmetic used for every duration in AI Sentinel.

An interval is a (start, end) pair of seconds with start < end. Lists of intervals do not need
to be sorted or disjoint unless a function says so. No dependencies outside the standard library.
"""

from __future__ import annotations

Interval = tuple[float, float]


def overlap(a: list[Interval], b: list[Interval]) -> list[Interval]:
    """Every non-empty intersection of an interval in a with an interval in b."""
    return [
        (max(s1, s2), min(e1, e2)) for s1, e1 in a for s2, e2 in b if min(e1, e2) > max(s1, s2)
    ]


def subtract(base: Interval, holes: list[Interval]) -> list[Interval]:
    """The parts of base not covered by any hole, in time order."""
    result, position = [], base[0]
    for start, end in sorted(overlap([base], holes)):
        if start > position:
            result.append((position, start))
        position = max(position, end)
    if base[1] > position:
        result.append((position, base[1]))
    return result


def merge(intervals: list[Interval]) -> list[Interval]:
    """The union: overlapping or touching intervals joined into one, in time order. Empty
    intervals (end not after start) are dropped."""
    result: list[Interval] = []
    for start, end in sorted(interval for interval in intervals if interval[1] > interval[0]):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def total_seconds(intervals: list[Interval]) -> float:
    """Sum of the lengths. Overlapping intervals are counted twice; merge them first if needed."""
    return sum(end - start for start, end in intervals)
