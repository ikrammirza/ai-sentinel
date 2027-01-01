"""Work regions for AI Sentinel: the machine panel, bench or keyboard of a station, inside a zone.

A zone is the floor area where a worker stands (judged by the feet). A work region marks where the
hands or the eyes are when that work is done, so it is drawn on the panel, the bench top or the
keyboard in the picture and may lie outside the zone's floor polygon. Polygons are normalized (x, y)
corners, like zones. No Streamlit imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from sentinel.zones.engine import _ascii, hex_to_bgr
from sentinel.zones.geometry import point_in_polygon, polygon_to_pixels


@dataclass(frozen=True)
class WorkRegion:
    region_id: str
    zone_id: str  # the zone it belongs to ('' when it belongs to none, e.g. in a ground-truth video)
    name: str
    kind: str  # a key of config.WORK_REGION_KINDS
    polygon_norm: tuple[tuple[float, float], ...]
    color_hex: str = "#FFFFFF"  # drawn in its zone's colour
    work_profile: str | None = None  # its zone's work profile, if known
    touch: bool = True  # False: only watched (a monitor found automatically), so a wrist in it is no contact


@dataclass
class RegionGeometry:
    """The regions in pixels for one picture size (computed once per size)."""

    regions: list[WorkRegion]
    width: int = 0
    height: int = 0
    pixels: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    centroids: dict[str, np.ndarray] = field(default_factory=dict)
    watch_only: set[str] = field(default_factory=set)

    def ensure(self, width: int, height: int) -> None:
        if (width, height) == (self.width, self.height):
            return
        self.width, self.height = width, height
        self.pixels, self.centroids = {}, {}
        self.watch_only = {region.region_id for region in self.regions if not region.touch}
        for region in self.regions:
            pts = polygon_to_pixels(list(region.polygon_norm), width, height).astype(float)
            self.pixels[region.region_id] = [tuple(p) for p in pts]
            self.centroids[region.region_id] = pts.mean(axis=0)

    def containing(self, point: np.ndarray) -> list[str]:
        """Ids of the regions that contain this pixel point (watch-only regions left out: a hand in front
        of a monitor is not on it)."""
        x, y = float(point[0]), float(point[1])
        return [rid for rid, poly in self.pixels.items()
                if rid not in self.watch_only and point_in_polygon((x, y), poly)]


def draw_regions(frame_bgr: np.ndarray, regions: list[WorkRegion]) -> np.ndarray:
    """Outline each work region (in place) with a thin dashed line and a small name tag."""
    height, width = frame_bgr.shape[:2]
    thickness = max(1, round(width / 960))
    scale = max(0.35, width / 2400)
    for region in regions:
        pts = polygon_to_pixels(list(region.polygon_norm), width, height)
        color = hex_to_bgr(region.color_hex)
        _dashed_polygon(frame_bgr, pts, color, thickness)
        x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
        text = _ascii(region.name)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        y = max(th + base + 2, y)
        cv2.rectangle(frame_bgr, (x, y - th - base - 2), (x + tw + 4, y), color, cv2.FILLED)
        cv2.putText(frame_bgr, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return frame_bgr


def _dashed_polygon(frame: np.ndarray, pts: np.ndarray, color, thickness: int, dash: int = 10) -> None:
    for i in range(len(pts)):
        a, b = pts[i].astype(float), pts[(i + 1) % len(pts)].astype(float)
        length = float(np.hypot(*(b - a)))
        steps = max(1, int(length // dash))
        for s in range(0, steps, 2):
            p = a + (b - a) * (s / steps)
            q = a + (b - a) * (min(s + 1, steps) / steps)
            cv2.line(frame, tuple(int(v) for v in p), tuple(int(v) for v in q), color, thickness, cv2.LINE_AA)
