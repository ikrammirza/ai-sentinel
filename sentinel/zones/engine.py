"""Event intelligence engine for AI Sentinel (multiple zones, alerting and non-alerting).

Consumes tracked person detections (ByteTrack IDs and boxes from tracker.py) and raises
entry/exit and loitering events for ANY number of independently configured zones. It contains
no detector or tracker: one tracker feeds all zones, so a person keeps the same ID everywhere.

Who is inside which zone, and the visit record of EVERY zone, are kept by zones/presence.py;
polygon maths is in zones/geometry.py. This module turns presence changes into events (raised
only for the zone types in config.ALERT_ZONE_TYPES), takes snapshots and draws the zones.

All timing uses VIDEO timestamps passed in by the caller (frame_index / fps), never the
wall-clock processing time. No Streamlit imports.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from sentinel import config
from sentinel.zones.geometry import (  # re-exported: older imports from this module keep working
    ZoneConfigError,
    bottom_center,
    parse_polygon_text,
    point_in_polygon,
    polygon_to_pixels,
    polygon_to_text,
    validate_polygon,
)
from sentinel.zones.presence import (  # END_* and ZoneVisitRecord are re-exported for older imports
    END_LEFT,
    END_LOST,
    END_RUN,
    ENTERED,
    LEFT,
    LOST,
    ZonePresence,
    ZoneVisitRecord,
)

EVENT_ENTRY = "RESTRICTED_AREA_ENTRY"
EVENT_EXIT = "RESTRICTED_AREA_EXIT"
EVENT_LOITERING = "LOITERING"
EVENT_TYPES = (EVENT_ENTRY, EVENT_EXIT, EVENT_LOITERING)
# Legacy event types of the removed workstation rules. Nothing raises them any more; they are kept
# so that events already saved under these names can still be labelled.
EVENT_INACTIVITY = "INACTIVITY"
EVENT_UNATTENDED = "WORKSTATION_UNATTENDED"
EVENT_UNDERSTAFFED = "WORKSTATION_UNDERSTAFFED"
NO_PERSON = 0  # track_id of events that are not about a person (ByteTrack IDs start at 1)

ZONE_COLOR_BGR = (0, 200, 255)  # default amber (#FFC800)

_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


# --------------------------------------------------------------------------------------
# Formatting and drawing helpers (polygon geometry is in zones/geometry.py)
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
    # Former workstation settings. No rule uses them any more; they are kept so saved zones load
    # and save unchanged. work_type is still read by activity/work_rules.split_presence().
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
        self.presence = ZonePresence(self.zones, self.transition_frames, self.lost_timeout_s)
        self._loitered: set[int] = set()  # visit numbers that already raised LOITERING
        self._counts: dict[str, dict[str, int]] = {
            zone.zone_id: {event_type: 0 for event_type in EVENT_TYPES} for zone in self.zones
        }
        self._event_counter = 0
        self._geometry_size: tuple[int, int] | None = None
        self._pixels: dict[str, np.ndarray] = {}
        self.snapshot_errors = 0
        self.last_error = ""
        # Wall-clock time is used ONLY to name the snapshot folder, never for event logic.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = self.snapshot_dir / f"run_{stamp}_{uuid.uuid4().hex[:4]}"

    @property
    def visits(self) -> list[ZoneVisitRecord]:
        """Every confirmed visit of every zone, in order of confirmation (kept by ZonePresence)."""
        return self.presence.visits

    def finalize(self, timestamp_s: float) -> None:
        """Close the visits still in progress when a run ends. Raises no events."""
        self.presence.finalize(timestamp_s)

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
        return self.presence.occupants_by_zone(timestamp_s)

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
        inside_counts = self.presence.inside_counts()
        for zone in self.zones:
            count = inside_counts[zone.zone_id]
            draw_zone_overlay(
                frame_bgr,
                self._pixels[zone.zone_id],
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
        t = float(timestamp_s)
        # Steps come in processing order, so events keep the order (and IDs) of a single pass.
        for step in self.presence.update(detections, t, width, height):
            zone, track_id = step.zone, step.track_id
            if not zone.raises_alerts:
                continue
            if step.change == ENTERED:
                how = "entered" if step.seen_outside else "was first observed inside"
                new_events.append(
                    self._make_event(
                        EVENT_ENTRY, track_id, zone, step.at_s,
                        f"Person ID {track_id} {how} '{zone.name}'.", frame_bgr,
                    )
                )
            elif step.change == LEFT:
                new_events.append(
                    self._make_event(
                        EVENT_EXIT, track_id, zone, step.at_s,
                        f"Person ID {track_id} left '{zone.name}' after {step.dwell_s:.1f} s inside.", frame_bgr,
                    )
                )
            elif step.change == LOST:
                new_events.append(
                    self._make_event(
                        EVENT_EXIT,
                        track_id,
                        zone,
                        step.at_s,
                        f"Track ID {track_id} was lost while inside '{zone.name}' (last seen at "
                        f"{format_timestamp(step.at_s)}). The exit itself was not observed. "
                        f"Time inside before the track was lost: {step.dwell_s:.1f} s.",
                        None,  # the person is no longer in the frame, so no snapshot
                    )
                )
                continue  # a lost track raises no loitering event

            # Loitering: continuous time inside since the confirmed entry (one event per visit),
            # measured against THIS zone's own threshold.
            if (
                step.inside
                and step.entry_s is not None
                and step.record is not None
                and step.record.visit_no not in self._loitered
                and (t - step.entry_s) >= zone.loiter_threshold_s
            ):
                self._loitered.add(step.record.visit_no)
                new_events.append(
                    self._make_event(
                        EVENT_LOITERING,
                        track_id,
                        zone,
                        t,
                        f"Person ID {track_id} has stayed in '{zone.name}' for {t - step.entry_s:.1f} s "
                        f"(threshold {zone.loiter_threshold_s:g} s, entered at "
                        f"{format_timestamp(step.entry_s)}).",
                        frame_bgr,
                    )
                )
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
    def _ensure_geometry(self, width: int, height: int) -> None:
        """Pixel corners of every zone for drawing (presence keeps its own float corners)."""
        if self._geometry_size == (width, height):
            return
        self._pixels = {zone.zone_id: polygon_to_pixels(zone.polygon_norm, width, height) for zone in self.zones}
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