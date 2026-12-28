"""Event intelligence engine for AI Sentinel (multiple zones, alerting and non-alerting).

Consumes tracked person detections (ByteTrack IDs and boxes from tracker.py) and raises
entry/exit and loitering events for ANY number of independently configured zones. It contains
no detector or tracker: one tracker feeds all zones, so a person keeps the same ID everywhere.

A visit record is kept for EVERY zone (see zone_analytics.py). Security events are raised only
for the zone types in config.ALERT_ZONE_TYPES.

All timing uses VIDEO timestamps passed in by the caller (frame_index / fps), never the
wall-clock processing time. No Streamlit imports.
"""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from sentinel import config

EVENT_ENTRY = "RESTRICTED_AREA_ENTRY"
EVENT_EXIT = "RESTRICTED_AREA_EXIT"
EVENT_LOITERING = "LOITERING"
EVENT_TYPES = (EVENT_ENTRY, EVENT_EXIT, EVENT_LOITERING)
# Workstation rules. They appear in counts() only once they have occurred.
EVENT_INACTIVITY = "INACTIVITY"
EVENT_UNATTENDED = "WORKSTATION_UNATTENDED"
EVENT_UNDERSTAFFED = "WORKSTATION_UNDERSTAFFED"
NO_PERSON = 0  # track_id of events that are not about a person (ByteTrack IDs start at 1)

# Why a visit ended.
END_LEFT = "left"  # the person was seen leaving
END_LOST = "track_lost"  # the track disappeared while inside
END_RUN = "run_ended"  # still inside when the video or the run ended

ZONE_COLOR_BGR = (0, 200, 255)  # default amber (#FFC800)

_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


class ZoneConfigError(ValueError):
    """Raised when a zone polygon, colour or event setting is invalid."""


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


def _slug(text: str) -> str:
    """Short file-name-safe version of a zone name."""
    return re.sub(r"[^A-Za-z0-9]+", "-", _ascii(text)).strip("-")[:24] or "zone"


def hex_to_bgr(color_hex: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' to an OpenCV (B, G, R) tuple."""
    if not isinstance(color_hex, str) or not _HEX_COLOR.match(color_hex):
        raise ZoneConfigError(f"Invalid colour '{color_hex}'. Use a hex value like #FFC800.")
    red, green, blue = (int(color_hex[i : i + 2], 16) for i in (1, 3, 5))
    return (blue, green, red)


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
    color_bgr: tuple[int, int, int] = ZONE_COLOR_BGR,
    inside_count: int | None = 0,
    emphasis: bool = False,
) -> np.ndarray:
    """Draw a translucent zone polygon and its label on the frame (in place).

    emphasis=True gives a stronger fill and outline (used for occupied or selected zones).
    inside_count=None omits the 'N inside' part of the label (used in the zone editor).
    """
    height, width = frame_bgr.shape[:2]
    pts = np.asarray(polygon_px, dtype=np.int32).reshape(-1, 1, 2)
    alpha = 0.45 if emphasis else 0.25

    # Blend the fill only inside the polygon's bounding box (cheaper than the full frame).
    x, y, w, h = cv2.boundingRect(pts)
    roi = frame_bgr[y : y + h, x : x + w]
    if roi.size:
        overlay = roi.copy()
        cv2.fillPoly(overlay, [pts - np.array([x, y], dtype=np.int32)], color_bgr)
        frame_bgr[y : y + h, x : x + w] = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)

    thickness = max(2, round(width / 480)) + (2 if emphasis else 0)
    cv2.polylines(frame_bgr, [pts], True, color_bgr, thickness, cv2.LINE_AA)

    text = _ascii(zone_name)
    if inside_count is not None:
        text = f"{text} | {inside_count} inside"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, width / 1600)
    text_thickness = max(1, round(width / 640))
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, text_thickness)
    pad = 4
    box_h = text_h + baseline + 2 * pad

    corners = pts.reshape(-1, 2)
    anchor_x, anchor_y = min(((int(px), int(py)) for px, py in corners), key=lambda p: (p[1], p[0]))
    top = anchor_y - box_h
    if top < 0:
        top = anchor_y
    left = max(0, min(anchor_x, width - text_w - 2 * pad - 1))
    cv2.rectangle(frame_bgr, (left, top), (left + text_w + 2 * pad, top + box_h), color_bgr, cv2.FILLED)
    cv2.putText(
        frame_bgr,
        text,
        (left + pad, top + box_h - baseline - pad),
        font,
        scale,
        (0, 0, 0),
        text_thickness,
        cv2.LINE_AA,
    )
    return frame_bgr


# --------------------------------------------------------------------------------------
# Zone definition, event record and per-track state
# --------------------------------------------------------------------------------------
@dataclass
class ZoneDef:
    """One zone. polygon_norm uses normalized (0-1) coordinates."""

    zone_id: str
    name: str
    polygon_norm: list[tuple[float, float]]
    color_hex: str = "#FFC800"
    loiter_threshold_s: float = config.LOITERING_THRESHOLD_S
    zone_type: str = "restricted"
    # Workstation settings, used by workforce.StationMonitor. A limit of 0 turns the rule off.
    inactive_limit_s: float = 0.0
    unattended_limit_s: float = 0.0
    work_type: str = config.DEFAULT_WORK_TYPE
    crew_size: int = 1  # workers expected at the same time

    @classmethod
    def from_settings(cls, zone_id: str, zone: dict) -> "ZoneDef":
        """Build a zone from its saved settings (see Database.load_zones)."""
        station = zone["type"] == "workstation"
        return cls(
            zone_id=zone_id,
            name=zone["name"].strip(),
            polygon_norm=list(zone["points"]),
            color_hex=zone["color"],
            loiter_threshold_s=float(zone["loiter_s"]),
            zone_type=zone["type"],
            inactive_limit_s=zone["inactive_s"] if station else 0.0,
            unattended_limit_s=zone["unattended_s"] if station else 0.0,
            work_type=zone["work_type"],
            crew_size=zone["crew_size"],
        )

    @property
    def raises_alerts(self) -> bool:
        return self.zone_type in config.ALERT_ZONE_TYPES

    @property
    def color_bgr(self) -> tuple[int, int, int]:
        return hex_to_bgr(self.color_hex)


@dataclass
class SecurityEvent:
    event_id: str
    event_type: str
    track_id: int
    zone_name: str
    timestamp_s: float  # video time in seconds
    description: str
    snapshot_path: str | None = None
    zone_id: str = ""

    @property
    def timestamp_label(self) -> str:
        return format_timestamp(self.timestamp_s)

    @property
    def track_label(self) -> str:
        return "—" if self.track_id == NO_PERSON else str(self.track_id)

    def as_row(self) -> dict:
        return {
            "Event ID": self.event_id,
            "Video time": self.timestamp_label,
            "Event": self.event_type,
            "Track ID": self.track_label,
            "Zone": self.zone_name,
            "Description": self.description,
            "Snapshot": Path(self.snapshot_path).name if self.snapshot_path else "—",
        }


@dataclass
class ZoneVisitRecord:
    """One confirmed stay of one person in one zone. exit_s is None while it is in progress."""

    visit_no: int
    track_id: int
    zone_id: str
    zone_name: str
    zone_type: str
    entry_s: float
    exit_s: float | None = None
    end_reason: str | None = None
    # Used to recognise a person who was lost and comes back under a new track ID.
    appeared_inside: bool = False  # first seen inside, not seen walking in
    first_box: tuple[int, int, int, int] | None = None
    last_box: tuple[int, int, int, int] | None = None

    @property
    def still_inside(self) -> bool:
        return self.exit_s is None or self.end_reason == END_RUN

    def duration_s(self, now_s: float) -> float:
        return max(0.0, (now_s if self.exit_s is None else self.exit_s) - self.entry_s)


@dataclass
class _ZoneVisit:
    """State of ONE person with respect to ONE zone."""

    candidate: bool  # latest observed side: True = inside the zone
    candidate_since: float  # video time when the candidate side was first observed
    candidate_count: int = 0  # consecutive processed frames on the candidate side
    inside: bool = False  # CONFIRMED state (changes only after TRANSITION_FRAMES frames)
    seen_outside: bool = False
    entry_time: float | None = None
    loiter_fired: bool = False
    record: ZoneVisitRecord | None = None  # the visit in progress


@dataclass
class _TrackState:
    """One tracked person (one ByteTrack ID), with an independent visit state per zone."""

    last_seen: float
    zones: dict[str, _ZoneVisit] = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
class EventEngine:
    """Raises RESTRICTED_AREA_ENTRY / RESTRICTED_AREA_EXIT / LOITERING events for people tracked
    by ByteTrack, for any number of zones. Zones are independent: each has its own polygon,
    loitering threshold, occupancy, durations and event counts. Zones may overlap."""

    def __init__(
        self,
        zones: list[ZoneDef],
        transition_frames: int = config.TRANSITION_FRAMES,
        lost_timeout_s: float = config.LOST_TRACK_TIMEOUT_S,
        snapshot_dir: str | Path = config.ALERT_DIR,
    ) -> None:
        if transition_frames < 1:
            raise ZoneConfigError("transition_frames must be at least 1.")
        if lost_timeout_s < 0:
            raise ZoneConfigError("lost_timeout_s cannot be negative.")

        cleaned: list[ZoneDef] = []
        seen_ids: set[str] = set()
        seen_names: set[str] = set()
        for zone in zones or []:
            name = (zone.name or "").strip()
            if not name:
                raise ZoneConfigError("Every zone needs a name.")
            if name.lower() in seen_names:
                raise ZoneConfigError(f"The zone name '{name}' is used more than once.")
            if zone.zone_id in seen_ids:
                raise ZoneConfigError(f"Duplicate zone id '{zone.zone_id}'.")
            if zone.loiter_threshold_s <= 0:
                raise ZoneConfigError(
                    f"Zone '{name}': the loitering threshold must be greater than 0 seconds."
                )
            if min(zone.inactive_limit_s, zone.unattended_limit_s) < 0:
                raise ZoneConfigError(f"Zone '{name}': rule limits cannot be negative.")
            if zone.work_type not in config.WORK_TYPE_IDLE_S:
                raise ZoneConfigError(f"Zone '{name}': unknown work type '{zone.work_type}'.")
            if zone.crew_size < 1:
                raise ZoneConfigError(f"Zone '{name}': at least 1 worker must be expected.")
            if zone.zone_type not in config.ZONE_TYPES:
                raise ZoneConfigError(f"Zone '{name}': unknown zone type '{zone.zone_type}'.")
            hex_to_bgr(zone.color_hex)  # validates the colour
            try:
                polygon = validate_polygon(list(zone.polygon_norm))
            except ZoneConfigError as exc:
                raise ZoneConfigError(f"Zone '{name}': {exc}") from None
            seen_ids.add(zone.zone_id)
            seen_names.add(name.lower())
            cleaned.append(
                ZoneDef(
                    zone.zone_id,
                    name,
                    polygon,
                    zone.color_hex,
                    float(zone.loiter_threshold_s),
                    zone.zone_type,
                    float(zone.inactive_limit_s),
                    float(zone.unattended_limit_s),
                    zone.work_type,
                    int(zone.crew_size),
                )
            )

        self.zones = cleaned
        self.transition_frames = int(transition_frames)
        self.lost_timeout_s = float(lost_timeout_s)
        self.snapshot_dir = Path(snapshot_dir)
        self.reset()

    def reset(self) -> None:
        """Forget all tracks and events (a new snapshot folder is used for the next run)."""
        self.events: list[SecurityEvent] = []
        self.visits: list[ZoneVisitRecord] = []  # every zone, in order of confirmation
        self._tracks: dict[int, _TrackState] = {}
        self._counts: dict[str, dict[str, int]] = {
            zone.zone_id: {event_type: 0 for event_type in EVENT_TYPES} for zone in self.zones
        }
        self._event_counter = 0
        self._geometry_size: tuple[int, int] | None = None
        self._geom: dict[str, tuple[list[tuple[float, float]], np.ndarray]] = {}
        self.snapshot_errors = 0
        self.last_error = ""
        # Wall-clock time is used ONLY to name the snapshot folder, never for event logic.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = self.snapshot_dir / f"run_{stamp}_{uuid.uuid4().hex[:4]}"

    def finalize(self, timestamp_s: float) -> None:
        """Close the visits still in progress when a run ends. Raises no events."""
        for record in self.visits:
            if record.exit_s is None:
                record.exit_s = max(record.entry_s, float(timestamp_s))
                record.end_reason = END_RUN

    # ---------- queries ----------
    def counts(self, zone_id: str | None = None) -> dict[str, int]:
        """Event counts for one zone, or summed over all zones when zone_id is None."""
        if zone_id is not None:
            return dict(self._counts.get(zone_id, {event_type: 0 for event_type in EVENT_TYPES}))
        total = {event_type: 0 for event_type in EVENT_TYPES}
        for per_zone in self._counts.values():
            for event_type, value in per_zone.items():
                total[event_type] = total.get(event_type, 0) + value
        return total

    def occupants_by_zone(self, timestamp_s: float) -> dict[str, list[tuple[int, float]]]:
        """zone_id -> [(track_id, seconds inside so far)] for everyone confirmed inside."""
        result: dict[str, list[tuple[int, float]]] = {zone.zone_id: [] for zone in self.zones}
        for track_id, track in self._tracks.items():
            for zone_id, visit in track.zones.items():
                if zone_id in result and visit.inside and visit.entry_time is not None:
                    result[zone_id].append((track_id, max(0.0, timestamp_s - visit.entry_time)))
        for items in result.values():
            items.sort()
        return result

    def zone_status(self, timestamp_s: float) -> list[dict]:
        """One summary dict per zone (for dashboards): occupants and event counts."""
        occupants = self.occupants_by_zone(timestamp_s)
        entries = {zone.zone_id: 0 for zone in self.zones}
        exits = dict(entries)
        for record in self.visits:
            entries[record.zone_id] += 1
            exits[record.zone_id] += not record.still_inside
        status = []
        for zone in self.zones:
            counts = self._counts[zone.zone_id]
            status.append(
                {
                    "zone_id": zone.zone_id,
                    "name": zone.name,
                    "color_hex": zone.color_hex,
                    "zone_type": zone.zone_type,
                    "raises_alerts": zone.raises_alerts,
                    "threshold_s": zone.loiter_threshold_s,
                    "occupants": occupants[zone.zone_id],
                    "entries": entries[zone.zone_id],
                    "exits": exits[zone.zone_id],
                    "loitering": counts[EVENT_LOITERING],
                }
            )
        return status

    # ---------- drawing ----------
    def draw_zones(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Draw every zone on the frame (in place). Occupied zones get a stronger fill and the
        'N inside' label; both reflect the state after the previous processed frame."""
        height, width = frame_bgr.shape[:2]
        self._ensure_geometry(width, height)
        inside_counts = {zone.zone_id: 0 for zone in self.zones}
        for track in self._tracks.values():
            for zone_id, visit in track.zones.items():
                if visit.inside and zone_id in inside_counts:
                    inside_counts[zone_id] += 1
        for zone in self.zones:
            count = inside_counts[zone.zone_id]
            draw_zone_overlay(
                frame_bgr,
                self._geom[zone.zone_id][1],
                zone.name,
                zone.color_bgr,
                count,
                emphasis=count > 0,
            )
        return frame_bgr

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
        seen: set[int] = set()

        for det in detections or []:
            if det.get("label") != "PERSON" or det.get("track_id") is None:
                continue  # only people with a confirmed ByteTrack ID are evaluated
            track_id = int(det["track_id"])
            if track_id in seen:
                continue
            seen.add(track_id)

            foot = bottom_center(det["bbox"])
            track = self._tracks.get(track_id)
            if track is None:
                track = _TrackState(last_seen=t)
                self._tracks[track_id] = track
            track.last_seen = t

            # The SAME track ID is checked against EVERY zone, each with its own state.
            for zone in self.zones:
                new_events.extend(self._update_zone_visit(zone, track, track_id, foot, t, frame_bgr))
                record = track.zones[zone.zone_id].record
                if record is not None:
                    record.first_box = record.first_box or det["bbox"]
                    record.last_box = det["bbox"]

        # IDs that were not seen in this frame (no people, or the track disappeared).
        for track_id in [tid for tid in self._tracks if tid not in seen]:
            track = self._tracks[track_id]
            if t - track.last_seen < self.lost_timeout_s:
                continue  # short gap: keep the visits going
            for zone in self.zones:
                visit = track.zones.get(zone.zone_id)
                if visit is not None and visit.inside and visit.entry_time is not None:
                    self._close_visit(visit, track.last_seen, END_LOST)
                    if not zone.raises_alerts:
                        continue
                    dwell = track.last_seen - visit.entry_time
                    new_events.append(
                        self._make_event(
                            EVENT_EXIT,
                            track_id,
                            zone,
                            track.last_seen,
                            f"Track ID {track_id} was lost while inside '{zone.name}' (last seen at "
                            f"{format_timestamp(track.last_seen)}). The exit itself was not observed. "
                            f"Time inside before the track was lost: {dwell:.1f} s.",
                            None,  # the person is no longer in the frame, so no snapshot
                        )
                    )
            del self._tracks[track_id]

        return new_events

    def raise_event(
        self,
        event_type: str,
        track_id: int,
        zone: ZoneDef,
        timestamp_s: float,
        description: str,
        frame_bgr: np.ndarray | None,
    ) -> SecurityEvent:
        """Record an event found by another module (snapshot, counts and history included)."""
        return self._make_event(event_type, track_id, zone, timestamp_s, description, frame_bgr)

    # ---------- internals ----------
    def _open_visit(self, visit: _ZoneVisit, zone: ZoneDef, track_id: int) -> None:
        visit.record = ZoneVisitRecord(
            visit_no=len(self.visits) + 1,
            track_id=track_id,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            zone_type=zone.zone_type,
            entry_s=visit.entry_time,
            appeared_inside=not visit.seen_outside,
        )
        self.visits.append(visit.record)

    @staticmethod
    def _close_visit(visit: _ZoneVisit, exit_s: float, reason: str) -> None:
        if visit.record is not None:
            visit.record.exit_s = exit_s
            visit.record.end_reason = reason
            visit.record = None

    def _update_zone_visit(
        self,
        zone: ZoneDef,
        track: _TrackState,
        track_id: int,
        foot: tuple[float, float],
        t: float,
        frame_bgr: np.ndarray,
    ) -> list[SecurityEvent]:
        """Advance one person's state for one zone and return any events it raises."""
        events: list[SecurityEvent] = []
        inside_now = point_in_polygon(foot, self._geom[zone.zone_id][0])

        visit = track.zones.get(zone.zone_id)
        if visit is None:
            visit = _ZoneVisit(candidate=inside_now, candidate_since=t)
            track.zones[zone.zone_id] = visit
        if not inside_now:
            visit.seen_outside = True

        # Debounce: a side must persist for transition_frames processed frames.
        if inside_now == visit.candidate:
            visit.candidate_count += 1
        else:
            visit.candidate = inside_now
            visit.candidate_since = t
            visit.candidate_count = 1

        if visit.candidate != visit.inside and visit.candidate_count >= self.transition_frames:
            if visit.candidate:  # outside -> inside
                visit.inside = True
                visit.entry_time = visit.candidate_since
                visit.loiter_fired = False
                self._open_visit(visit, zone, track_id)
                if zone.raises_alerts:
                    how = "entered" if visit.seen_outside else "was first observed inside"
                    events.append(
                        self._make_event(
                            EVENT_ENTRY,
                            track_id,
                            zone,
                            visit.candidate_since,
                            f"Person ID {track_id} {how} '{zone.name}'.",
                            frame_bgr,
                        )
                    )
            else:  # inside -> outside
                dwell = visit.candidate_since - visit.entry_time
                visit.inside = False
                visit.entry_time = None
                visit.loiter_fired = False  # the loitering timer restarts on the next entry
                self._close_visit(visit, visit.candidate_since, END_LEFT)
                if zone.raises_alerts:
                    events.append(
                        self._make_event(
                            EVENT_EXIT,
                            track_id,
                            zone,
                            visit.candidate_since,
                            f"Person ID {track_id} left '{zone.name}' after {dwell:.1f} s inside.",
                            frame_bgr,
                        )
                    )

        # Loitering: continuous time inside since the confirmed entry (one event per visit),
        # measured against THIS zone's own threshold.
        if (
            zone.raises_alerts
            and visit.inside
            and not visit.loiter_fired
            and visit.entry_time is not None
            and (t - visit.entry_time) >= zone.loiter_threshold_s
        ):
            visit.loiter_fired = True
            events.append(
                self._make_event(
                    EVENT_LOITERING,
                    track_id,
                    zone,
                    t,
                    f"Person ID {track_id} has stayed in '{zone.name}' for {t - visit.entry_time:.1f} s "
                    f"(threshold {zone.loiter_threshold_s:g} s, entered at "
                    f"{format_timestamp(visit.entry_time)}).",
                    frame_bgr,
                )
            )
        return events

    def _ensure_geometry(self, width: int, height: int) -> None:
        if self._geometry_size == (width, height):
            return
        sx, sy = max(width - 1, 1), max(height - 1, 1)
        self._geom = {
            zone.zone_id: (
                [(x * sx, y * sy) for x, y in zone.polygon_norm],
                polygon_to_pixels(zone.polygon_norm, width, height),
            )
            for zone in self.zones
        }
        self._geometry_size = (width, height)

    def _make_event(
        self,
        event_type: str,
        track_id: int,
        zone: ZoneDef,
        timestamp_s: float,
        description: str,
        frame_bgr: np.ndarray | None,
    ) -> SecurityEvent:
        self._event_counter += 1
        event = SecurityEvent(
            event_id=f"EV-{self._event_counter:04d}",
            event_type=event_type,
            track_id=track_id,
            zone_name=zone.name,
            timestamp_s=timestamp_s,
            description=description,
            zone_id=zone.zone_id,
        )
        if frame_bgr is not None:
            path = self._save_snapshot(frame_bgr, event)
            event.snapshot_path = str(path) if path else None
        counts = self._counts[zone.zone_id]
        counts[event_type] = counts.get(event_type, 0) + 1
        self.events.append(event)
        return event

    def _save_snapshot(self, frame_bgr: np.ndarray, event: SecurityEvent) -> Path | None:
        """Save the annotated frame (all zones drawn) with an event header. Never raises."""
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
                f"{event.event_type} | "
                + ("" if event.track_id == NO_PERSON else f"ID {event.track_id} | ")
                + f"{_ascii(event.zone_name)} | video {event.timestamp_label}"
            )
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = max(0.5, img_w / 1600)
            thickness = max(1, round(img_w / 800))
            (text_w, text_h), baseline = cv2.getTextSize(header, font, scale, thickness)
            bar_h = text_h + baseline + 12
            cv2.rectangle(image, (0, 0), (img_w, bar_h), (25, 25, 25), cv2.FILLED)
            cv2.putText(image, header, (8, text_h + 6), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

            name = (
                f"{event.event_id}_{event.event_type}_{_slug(event.zone_name)}"
                f"_id{event.track_id}_t{event.timestamp_s:.1f}s.jpg"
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