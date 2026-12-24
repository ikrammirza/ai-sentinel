"""Polygon helpers in normalized (0-1) coordinates.

event_engine.py has a similar test, but it works in pixels and imports OpenCV, which the
API does not otherwise need.
"""

Point = tuple[float, float]


def point_in_polygon(x: float, y: float, polygon: list[Point]) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _edges_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    return (
        _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0
    )


def polygon_problem(polygon: list[Point]) -> str | None:
    """Return why the polygon is unusable, or None if it is fine."""
    if len(polygon) < 3:
        return "a polygon needs at least 3 points"
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    for i, first in enumerate(edges):
        if any(_edges_cross(*first, *second) for second in edges[i + 1:]):
            return "polygon edges must not cross"
    area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in edges) / 2
    if abs(area) < 1e-4:
        return "the polygon has almost no area"
    return None
