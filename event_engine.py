"""Event intelligence engine for AI Sentinel (Phase 4).

Consumes tracked person detections (ByteTrack IDs and boxes from tracker.py) and raises
restricted-area entry/exit and loitering events. It contains no detector or tracker.

All timing uses VIDEO timestamps passed in by the caller (frame_index / fps), never the
wall-clock processing time. No Streamlit imports.
"""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config

EVENT_ENTRY = "RESTRICTED_AREA_ENTRY"
EVENT_EXIT = "RESTRICTED_AREA_EXIT"
EVENT_LOITERING = "LOITERING"
EVENT_TYPES = (EVENT_ENTRY, EVENT_EXIT, EVENT_LOITERING)

ZONE_COLOR_BGR = (0, 200, 255)  # amber
ZONE_ALERT_COLOR_BGR = (60, 60, 255)  # red, used while someone is inside


class ZoneConfigError(ValueError):
    """Raised when the zone polygon or an event setting is invalid."""


# --------------------------------------------------------------------------------------
# Formatting and polygon helpers
# --------------------------------------------------------------------------------------
def format_timestamp(seconds: float) -> str:
    """Format video seconds as MM:SS.t (or HH:MM:SS.t for videos over an hour)."""
    tenths = int(round(max(0.0, float(seconds)) * 10))
    whole, tenth = divmod(tenths, 10)
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{tenth}"
    return f"{minutes:02d}:{secs:02d}.{tenth}"


def _ascii(text: str) -> str:
    """OpenCV's built-in fonts can only draw ASCII."""
    return str(text).encode("ascii", "replace").decode("ascii")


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


def draw_zone_overlay(
    frame_bgr: np.ndarray,
    polygon_px: np.ndarray,
    zone_name: str,
    occupied: bool = False,
    inside_count: int = 0,
) -> np.ndarray:
    """Draw the translucent restricted-zone polygon and its label on the frame (in place)."""
    height, width = frame_bgr.shape[:2]
    color = ZONE_ALERT_COLOR_BGR if occupied else ZONE_COLOR_BGR
    pts = np.asarray(polygon_px, dtype=np.int32).reshape(-1, 1, 2)

    # Blend the fill only inside the polygon's bounding box (cheaper than the full frame).
    x, y, w, h = cv2.boundingRect(pts)
    roi = frame_bgr[y : y + h, x : x + w]
    if roi.size:
        overlay = roi.copy()
        cv2.fillPoly(overlay, [pts - np.array([x, y], dtype=np.int32)], color)
        frame_bgr[y : y + h, x : x + w] = cv2.addWeighted(overlay, 0.25, roi, 0.75, 0)

    cv2.polylines(frame_bgr, [pts], True, color, max(2, round(width / 480)), cv2.LINE_AA)

    text = f"{_ascii(zone_name)} | {inside_count} inside"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, width / 1600)
    thickness = max(1, round(width / 640))
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 4
    box_h = text_h + baseline + 2 * pad

    corners = pts.reshape(-1, 2)
    anchor_x, anchor_y = min(((int(px), int(py)) for px, py in corners), key=lambda p: (p[1], p[0]))
    top = anchor_y - box_h
    if top < 0:
        top = anchor_y
    left = max(0, min(anchor_x, width - text_w - 2 * pad - 1))
    cv2.rectangle(frame_bgr, (left, top), (left + text_w + 2 * pad, top + box_h), color, cv2.FILLED)
    cv2.putText(
        frame_bgr,
        text,
        (left + pad, top + box_h - baseline - pad),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )
    return frame_bgr


# --------------------------------------------------------------------------------------
# Event record and per-track state
# --------------------------------------------------------------------------------------
@dataclass
class SecurityEvent:
    event_id: str
    event_type: str
    track_id: int
    zone_name: str
    timestamp_s: float  # video time in seconds
    description: str
    snapshot_path: str | None = None

    @property
    def timestamp_label(self) -> str:
        return format_timestamp(self.timestamp_s)

    def as_row(self) -> dict:
        return {
            "Event ID": self.event_id,
            "Video time": self.timestamp_label,
            "Event": self.event_type,
            "Track ID": self.track_id,
            "Zone": self.zone_name,
            "Description": self.description,
            "Snapshot": Path(self.snapshot_path).name if self.snapshot_path else "—",
        }


@dataclass
class _TrackState:
    candidate: bool  # latest observed side: True = inside the zone
    candidate_since: float  # video time when the candidate side was first observed
    candidate_count: int = 0  # consecutive processed frames on the candidate side
    inside: bool = False  # CONFIRMED state (changes only after TRANSITION_FRAMES frames)
    last_seen: float = 0.0
    seen_outside: bool = False
    entry_time: float | None = None
    loiter_fired: bool = False


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
class EventEngine:
    """Raises RESTRICTED_AREA_ENTRY / RESTRICTED_AREA_EXIT / LOITERING events for people
    tracked by ByteTrack, using one restricted zone polygon."""

    def __init__(
        self,
        zone_name: str,
        polygon_norm: list[tuple[float, float]],
        loiter_threshold_s: float = config.LOITERING_THRESHOLD_S,
        transition_frames: int = config.TRANSITION_FRAMES,
        lost_timeout_s: float = config.LOST_TRACK_TIMEOUT_S,
        snapshot_dir: str | Path = config.ALERT_DIR,
    ) -> None:
        self.zone_name = (zone_name or "").strip() or "Restricted Zone"
        self.polygon_norm = validate_polygon(list(polygon_norm))
        if loiter_threshold_s <= 0:
            raise ZoneConfigError("The loitering threshold must be greater than 0 seconds.")
        if transition_frames < 1:
            raise ZoneConfigError("transition_frames must be at least 1.")
        if lost_timeout_s < 0:
            raise ZoneConfigError("lost_timeout_s cannot be negative.")
        self.loiter_threshold_s = float(loiter_threshold_s)
        self.transition_frames = int(transition_frames)
        self.lost_timeout_s = float(lost_timeout_s)
        self.snapshot_dir = Path(snapshot_dir)
        self.reset()

    def reset(self) -> None:
        """Forget all tracks and events (a new snapshot folder is used for the next run)."""
        self.events: list[SecurityEvent] = []
        self._tracks: dict[int, _TrackState] = {}
        self._counts: dict[str, int] = {event_type: 0 for event_type in EVENT_TYPES}
        self._event_counter = 0
        self._geometry_size: tuple[int, int] | None = None
        self._poly_float: list[tuple[float, float]] = []
        self._poly_px = np.zeros((0, 2), dtype=np.int32)
        self.snapshot_errors = 0
        self.last_error = ""
        # Wall-clock time is used ONLY to name the snapshot folder, never for event logic.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = self.snapshot_dir / f"run_{stamp}_{uuid.uuid4().hex[:4]}"

    # ---------- queries ----------
    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def occupants(self, timestamp_s: float) -> list[tuple[int, float]]:
        """(track_id, seconds inside so far) for everyone currently confirmed inside."""
        return sorted(
            (tid, max(0.0, timestamp_s - state.entry_time))
            for tid, state in self._tracks.items()
            if state.inside and state.entry_time is not None
        )

    # ---------- drawing ----------
    def draw_zone(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw the zone on the frame (in place). The colour and the 'N inside' label
        reflect the state after the previous processed frame."""
        height, width = frame_bgr.shape[:2]
        self._ensure_geometry(width, height)
        inside_count = sum(1 for state in self._tracks.values() if state.inside)
        return draw_zone_overlay(
            frame_bgr, self._poly_px, self.zone_name, inside_count > 0, inside_count
        )

    # ---------- main entry point ----------
    def update(
        self,
        detections: list[dict],
        timestamp_s: float,
        frame_bgr: np.ndarray,
    ) -> list[SecurityEvent]:
        """Process one frame. Call once per processed frame, in video order.

        detections: dicts from tracker.track_objects() (label, track_id, bbox).
        timestamp_s: video time of this frame in seconds (frame_index / fps).
        frame_bgr: the annotated frame, used for the zone geometry and event snapshots.
        Returns the events raised by this frame (usually an empty list).
        """
        new_events: list[SecurityEvent] = []
        if frame_bgr is None or frame_bgr.size == 0:
            return new_events

        height, width = frame_bgr.shape[:2]
        self._ensure_geometry(width, height)
        t = float(timestamp_s)
        zone = self.zone_name
        seen: set[int] = set()

        for det in detections or []:
            if det.get("label") != "PERSON" or det.get("track_id") is None:
                continue  # only people with a confirmed ByteTrack ID are evaluated
            track_id = int(det["track_id"])
            if track_id in seen:
                continue
            seen.add(track_id)

            inside_now = point_in_polygon(bottom_center(det["bbox"]), self._poly_float)

            state = self._tracks.get(track_id)
            if state is None:
                state = _TrackState(candidate=inside_now, candidate_since=t)
                self._tracks[track_id] = state
            state.last_seen = t
            if not inside_now:
                state.seen_outside = True

            # Debounce: a side must persist for transition_frames processed frames.
            if inside_now == state.candidate:
                state.candidate_count += 1
            else:
                state.candidate = inside_now
                state.candidate_since = t
                state.candidate_count = 1

            if state.candidate != state.inside and state.candidate_count >= self.transition_frames:
                if state.candidate:  # outside -> inside
                    state.inside = True
                    state.entry_time = state.candidate_since
                    state.loiter_fired = False
                    how = "entered" if state.seen_outside else "was first observed inside"
                    new_events.append(
                        self._make_event(
                            EVENT_ENTRY,
                            track_id,
                            state.candidate_since,
                            f"Person ID {track_id} {how} '{zone}'.",
                            frame_bgr,
                        )
                    )
                else:  # inside -> outside
                    dwell = state.candidate_since - (state.entry_time or state.candidate_since)
                    state.inside = False
                    state.entry_time = None
                    state.loiter_fired = False  # the loitering timer restarts on the next entry
                    new_events.append(
                        self._make_event(
                            EVENT_EXIT,
                            track_id,
                            state.candidate_since,
                            f"Person ID {track_id} left '{zone}' after {dwell:.1f} s inside.",
                            frame_bgr,
                        )
                    )

            # Loitering: continuous time inside since the confirmed entry (one event per visit).
            if (
                state.inside
                and not state.loiter_fired
                and state.entry_time is not None
                and (t - state.entry_time) >= self.loiter_threshold_s
            ):
                state.loiter_fired = True
                new_events.append(
                    self._make_event(
                        EVENT_LOITERING,
                        track_id,
                        t,
                        f"Person ID {track_id} has stayed in '{zone}' for {t - state.entry_time:.1f} s "
                        f"(threshold {self.loiter_threshold_s:g} s, entered at "
                        f"{format_timestamp(state.entry_time)}).",
                        frame_bgr,
                    )
                )

        # IDs that were not seen in this frame (no people, or the track disappeared).
        for track_id in [tid for tid in self._tracks if tid not in seen]:
            state = self._tracks[track_id]
            if t - state.last_seen < self.lost_timeout_s:
                continue  # short gap: keep the visit going
            if state.inside and state.entry_time is not None:
                dwell = state.last_seen - state.entry_time
                new_events.append(
                    self._make_event(
                        EVENT_EXIT,
                        track_id,
                        state.last_seen,
                        f"Track ID {track_id} was lost while inside '{zone}' (last seen at "
                        f"{format_timestamp(state.last_seen)}). The exit itself was not observed. "
                        f"Time inside before the track was lost: {dwell:.1f} s.",
                        None,  # the person is no longer in the frame, so no snapshot
                    )
                )
            del self._tracks[track_id]

        return new_events

    # ---------- internals ----------
    def _ensure_geometry(self, width: int, height: int) -> None:
        if self._geometry_size == (width, height):
            return
        sx, sy = max(width - 1, 1), max(height - 1, 1)
        self._poly_float = [(x * sx, y * sy) for x, y in self.polygon_norm]
        self._poly_px = polygon_to_pixels(self.polygon_norm, width, height)
        self._geometry_size = (width, height)

    def _make_event(
        self,
        event_type: str,
        track_id: int,
        timestamp_s: float,
        description: str,
        frame_bgr: np.ndarray | None,
    ) -> SecurityEvent:
        self._event_counter += 1
        event = SecurityEvent(
            event_id=f"EV-{self._event_counter:04d}",
            event_type=event_type,
            track_id=track_id,
            zone_name=self.zone_name,
            timestamp_s=timestamp_s,
            description=description,
        )
        if frame_bgr is not None:
            path = self._save_snapshot(frame_bgr, event)
            event.snapshot_path = str(path) if path else None
        self._counts[event_type] += 1
        self.events.append(event)
        return event

    def _save_snapshot(self, frame_bgr: np.ndarray, event: SecurityEvent) -> Path | None:
        """Save the annotated frame with an event header. Never raises."""
        try:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            height, width = frame_bgr.shape[:2]
            if width > config.SNAPSHOT_MAX_WIDTH:
                scale = config.SNAPSHOT_MAX_WIDTH / width
                image = cv2.resize(
                    frame_bgr,
                    (config.SNAPSHOT_MAX_WIDTH, int(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                image = frame_bgr.copy()

            img_h, img_w = image.shape[:2]
            header = (
                f"{event.event_type} | ID {event.track_id} | {_ascii(event.zone_name)} | "
                f"video {event.timestamp_label}"
            )
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = max(0.5, img_w / 1600)
            thickness = max(1, round(img_w / 800))
            (text_w, text_h), baseline = cv2.getTextSize(header, font, scale, thickness)
            bar_h = text_h + baseline + 12
            cv2.rectangle(image, (0, 0), (img_w, bar_h), (25, 25, 25), cv2.FILLED)
            cv2.putText(image, header, (8, text_h + 6), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

            name = (
                f"{event.event_id}_{event.event_type}_id{event.track_id}"
                f"_t{event.timestamp_s:.1f}s.jpg"
            )
            path = self._run_dir / name
            ok = cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, config.SNAPSHOT_JPEG_QUALITY])
            if not ok:
                raise OSError("OpenCV could not write the image file")
            return path
        except (OSError, cv2.error) as exc:
            self.snapshot_errors += 1
            self.last_error = f"Could not save the snapshot for {event.event_id}: {exc}"
            return None