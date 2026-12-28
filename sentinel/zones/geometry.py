"""Zone geometry for AI Sentinel: polygon validation and parsing, scaling, and point-in-polygon.

Polygons are lists of NORMALIZED (x, y) corners: x 0 = left edge, 1 = right edge; y 0 = top edge,
1 = bottom edge. Only NumPy is needed; no OpenCV, model or Streamlit code.
"""

from __future__ import annotations

import math
import re

import numpy as np


class ZoneConfigError(ValueError):
    """Raised when a zone polygon, colour or event setting is invalid."""


def polygon_to_text(points: list[tuple[float, float]]) -> str:
    return "\n".join(f"{x:.3f}, {y:.3f}" for x, y in points)


def validate_polygon(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Check a normalized polygon and return it as a list of (x, y) float tuples."""
    if points is None or len(points) < 3:
        raise ZoneConfigError("The zone polygon needs at least 3 points.")
    cleaned: list[tuple[float, float]] = []
    for x, y in points:
        x, y = float(x), float(y)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ZoneConfigError(
                f"Polygon coordinates must be between 0 and 1 (got x={x}, y={y})."
            )
        cleaned.append((x, y))

    area = 0.0  # shoelace formula
    for i in range(len(cleaned)):
        x1, y1 = cleaned[i]
        x2, y2 = cleaned[(i + 1) % len(cleaned)]
        area += x1 * y2 - x2 * y1
    if abs(area) / 2.0 < 1e-4:
        raise ZoneConfigError("The zone polygon has (almost) no area. Check the points.")
    return cleaned


def parse_polygon_text(text: str) -> list[tuple[float, float]]:
    """Parse lines of 'x, y' (normalized 0-1) into a validated polygon.

    Blank lines and lines starting with '#' are ignored.
    """
    points: list[tuple[float, float]] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[,\s;]+", line) if p]
        if len(parts) != 2:
            raise ZoneConfigError(f"Line {line_no}: expected 'x, y' but found '{line}'.")
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            raise ZoneConfigError(f"Line {line_no}: '{line}' contains a non-numeric value.") from None
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ZoneConfigError(
                f"Line {line_no}: x and y must be between 0 and 1 (got {x}, {y})."
            )
        points.append((x, y))
    return validate_polygon(points)


def polygon_to_pixels(polygon_norm: list[tuple[float, float]], width: int, height: int) -> np.ndarray:
    """Convert a normalized polygon to integer pixel coordinates (N x 2, int32)."""
    sx, sy = max(width - 1, 1), max(height - 1, 1)
    return np.array(
        [[int(round(x * sx)), int(round(y * sy))] for x, y in polygon_norm], dtype=np.int32
    )


def bottom_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    """Ground-contact estimate for a person: bottom-center of the bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, float(y2))


def _distance_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_sq))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def point_in_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
    edge_tolerance: float = 1.0,
) -> bool:
    """Ray-casting point-in-polygon test. Points on (or within edge_tolerance pixels of)
    an edge count as inside."""
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if _distance_to_segment(x, y, xi, yi, xj, yj) <= edge_tolerance:
            return True
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside
