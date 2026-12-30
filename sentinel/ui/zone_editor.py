"""Click-to-draw zone editor helpers, shared by the main page and the Zones page.

A zone here is a dict with at least "id", "name", "color" (#RRGGBB) and "points" (normalized
(x, y) tuples, 0..1 from the top-left corner).
"""

from __future__ import annotations

import cv2

from sentinel.behaviour.regions import WorkRegion, draw_regions
from sentinel.zones.engine import draw_zone_overlay, hex_to_bgr
from sentinel.zones.geometry import ZoneConfigError, polygon_to_pixels, validate_polygon


def draw_zone_editor(frame_bgr, zones: list[dict], selected_id):
    """Draw ALL zones in their colours; the selected zone is emphasised and shows numbered corners."""
    height, width = frame_bgr.shape[:2]
    ordered = [z for z in zones if z["id"] != selected_id] + [z for z in zones if z["id"] == selected_id]
    for zone in ordered:
        if not zone["points"]:
            continue
        color = hex_to_bgr(zone["color"])
        is_selected = zone["id"] == selected_id
        pixels = polygon_to_pixels(zone["points"], width, height)

        if len(pixels) >= 3:
            draw_zone_overlay(
                frame_bgr, pixels, zone["name"].strip() or "Unnamed zone",
                color_bgr=color, inside_count=None, emphasis=is_selected,
            )
        elif len(pixels) == 2:
            cv2.polylines(frame_bgr, [pixels.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)

        if is_selected:
            for number, (x, y) in enumerate(pixels, start=1):
                center = (int(x), int(y))
                cv2.circle(frame_bgr, center, 6, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
                cv2.circle(frame_bgr, center, 6, color, 2, cv2.LINE_AA)
                cv2.putText(
                    frame_bgr, str(number), (center[0] + 9, center[1] - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
                )
    return frame_bgr


def draw_region_editor(frame_bgr, regions: list[dict], selected_id, show_corners: bool):
    """Draw work regions (dicts like zones, plus the colour of their zone) as dashed outlines with a
    name tag. The selected region is drawn last, thicker, with numbered corners when show_corners."""
    height, width = frame_bgr.shape[:2]
    for region in [r for r in regions if r["id"] != selected_id] + [r for r in regions if r["id"] == selected_id]:
        points = region["points"]
        if not points:
            continue
        color = hex_to_bgr(region["color"])
        if len(points) >= 3:
            draw_regions(frame_bgr, [WorkRegion(str(region["id"]), "", region["name"].strip() or "Unnamed region",
                                                "", tuple(points), region["color"])])
        pixels = polygon_to_pixels(points, width, height)
        if region["id"] == selected_id:
            if len(pixels) >= 2:
                cv2.polylines(frame_bgr, [pixels.reshape(-1, 1, 2)], len(pixels) >= 3, color, 2, cv2.LINE_AA)
            if show_corners:
                for number, (x, y) in enumerate(pixels, start=1):
                    center = (int(x), int(y))
                    cv2.rectangle(frame_bgr, (center[0] - 5, center[1] - 5), (center[0] + 5, center[1] + 5),
                                  (255, 255, 255), cv2.FILLED)
                    cv2.rectangle(frame_bgr, (center[0] - 5, center[1] - 5), (center[0] + 5, center[1] + 5), color, 2)
                    cv2.putText(frame_bgr, str(number), (center[0] + 8, center[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return frame_bgr


def zone_polygon_problem(zone: dict) -> str | None:
    try:
        validate_polygon(zone["points"])
        return None
    except ZoneConfigError as exc:
        return str(exc)


def check_zones(zones: list[dict]) -> list[str]:
    """Return readable problems that must be fixed before analysis can start."""
    problems: list[str] = []
    seen_names: set[str] = set()
    for zone in zones:
        name = zone["name"].strip()
        label = name or "(unnamed zone)"
        if not name:
            problems.append("A zone has no name.")
        elif name.lower() in seen_names:
            problems.append(f"The zone name '{name}' is used more than once.")
        seen_names.add(name.lower())
        polygon_problem = zone_polygon_problem(zone)
        if polygon_problem:
            problems.append(f"{label}: {polygon_problem}")
    return problems


def click_id(click: dict) -> tuple:
    """The click component keeps returning its last click on later reruns, so each click is
    identified by its time stamp and position and is only used once."""
    return (click.get("unix_time"), click.get("x"), click.get("y"))


def click_point(click: dict, canvas_w: int, canvas_h: int) -> tuple[float, float]:
    """The clicked position as a normalized (x, y) corner, rounded to 3 decimals."""
    shown_w = click.get("width") or canvas_w
    shown_h = click.get("height") or canvas_h
    norm_x = min(max(click["x"] / max(shown_w - 1, 1), 0.0), 1.0)
    norm_y = min(max(click["y"] / max(shown_h - 1, 1), 0.0), 1.0)
    return (round(norm_x, 3), round(norm_y, 3))
