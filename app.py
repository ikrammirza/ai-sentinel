"""AI Sentinel: Streamlit interface.

Video ingestion, a click-to-draw editor for typed zones saved per camera, live tracking with
zone alerts, zone analytics, activity analysis and the work status of each station's crew.
Workers, shifts and crews are managed in pages/1_Workers_and_Shifts.py.
"""

from __future__ import annotations

import html
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, time as clock_time
from pathlib import Path

import altair as alt
import cv2
import pandas as pd
import streamlit as st
from PIL import Image

try:
    from streamlit_image_coordinates import streamlit_image_coordinates

    HAS_CLICK_CANVAS = True
except ImportError:  # optional: the text-based polygon editor still works without it
    streamlit_image_coordinates = None
    HAS_CLICK_CANVAS = False

from sentinel import config
from sentinel.activity.monitor import ActivityMonitor, summarize_people, summarize_zone_activity
from sentinel.activity.posture import ACTIVITIES, SITTING, STANDING, UNKNOWN, WALKING
from sentinel.storage.database import RUN_ERROR, RUN_FINISHED, RUN_RUNNING, RUN_STOPPED, Database
from sentinel.vision.detector import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    MODEL_NAME,
    POSE_MODEL_NAME,
    DetectorError,
    load_model,
    summarize_detections,
)
from sentinel.zones.presence import END_LEFT, END_LOST, END_RUN
from sentinel.zones.engine import (
    EVENT_ENTRY,
    EVENT_EXIT,
    EVENT_INACTIVITY,
    EVENT_LOITERING,
    EVENT_UNATTENDED,
    EVENT_UNDERSTAFFED,
    EventEngine,
    ZoneDef,
    draw_zone_overlay,
    format_timestamp,
    hex_to_bgr,
)
from sentinel.zones.geometry import (
    ZoneConfigError,
    parse_polygon_text,
    polygon_to_pixels,
    polygon_to_text,
    validate_polygon,
)
from sentinel.monitoring.pipeline import process_video
from sentinel.ui.theme import CUSTOM_CSS
from sentinel.vision.video import (
    SUPPORTED_EXTENSIONS,
    VideoProcessingError,
    extract_first_frame,
    get_video_metadata,
    save_uploaded_video,
    validate_video,
)
from sentinel.workforce import Schedule, StationMonitor, join_visits
from sentinel.zones.analytics import find_movements, summarize_movements, summarize_zones

BASE_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BASE_DIR / "videos"
OUTPUTS_DIR = BASE_DIR / "outputs"
VIDEOS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
config.ALERT_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_MAX_WIDTH = 960  # annotated frames are downscaled to this width for the browser
ZONE_CANVAS_WIDTH = 640  # width (px) of the clickable zone editor image
ANALYTICS_REFRESH_S = 1.0  # how often the zone analytics tables are redrawn during a run
TIMELINE_MAX_PEOPLE = 20  # people shown in the activity timeline (longest tracked first)
DB_SAVE_INTERVAL_S = 5.0  # how often results are saved during a run

st.set_page_config(page_title="AI Sentinel", page_icon="🛡️", layout="wide")

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

STATUS_LABELS = {
    "standby": "● STANDBY: no video loaded",
    "ready": "● VIDEO READY: analysis idle",
    "processing": "● ANALYSING: YOLOv8n + ByteTrack + zone events on CPU",
    "error": "● ERROR: video rejected",
}

EVENT_ICONS = {
    EVENT_ENTRY: "🚨",
    EVENT_LOITERING: "⏱️",
    EVENT_EXIT: "🚪",
    EVENT_INACTIVITY: "💤",
    EVENT_UNATTENDED: "🪑",
    EVENT_UNDERSTAFFED: "👥",
}

# Checked for colour-blind separation and contrast on the app's dark background.
ACTIVITY_COLORS = {STANDING: "#3987e5", WALKING: "#d95926", SITTING: "#199e70", UNKNOWN: "#6b7280"}


def render_status(state: str) -> None:
    st.markdown(
        f'<div style="text-align:right"><span class="status-pill status-{state}">'
        f"{STATUS_LABELS[state]}</span></div>",
        unsafe_allow_html=True,
    )


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    minutes, secs = divmod(seconds, 60)
    return f"{seconds:.2f} s ({int(minutes)}m {secs:04.1f}s)" if minutes else f"{seconds:.2f} s"


# ---------- Detection / tracking / event state ----------
def new_stats() -> dict:
    return {
        "processed": 0,
        "progress": 0.0,
        "infer_ms": 0.0,
        "infer_total_ms": 0.0,
        "fps": 0.0,
        "tracked_now": 0,
        "total_now": 0,
        "active_ids": [],
        "unique_ids": set(),
        "peak_tracked": 0,
        "id_log": {},  # person id -> {"first": frame, "last": frame, "frames": n}
        "by_category_now": {},
        "detections_now": [],
        "cumulative": {},
        "last_frame": None,
        "video_time_s": 0.0,
        "zone_status": [],  # one dict per zone: occupants and event counts
        "event_counts": {},  # totals over all zones
        "activities_now": {},  # track id -> (activity, seconds without movement)
        "db_error": "",
    }


def reset_detection() -> None:
    st.session_state.det_state = "idle"  # idle | running | stopped | finished | error
    st.session_state.det_stats = None
    st.session_state.det_error = ""
    st.session_state.det_engine = None  # event-engine state is discarded with the run
    st.session_state.det_monitor = None
    st.session_state.det_stations = None


def start_detection() -> None:
    st.session_state.det_stats = new_stats()
    st.session_state.det_error = ""
    st.session_state.det_engine = None  # a fresh engine is created when the run starts
    st.session_state.det_monitor = None
    st.session_state.det_stations = None
    st.session_state.det_state = "running"


def stop_detection() -> None:
    if st.session_state.det_state == "running":
        st.session_state.det_state = "stopped"


if "det_state" not in st.session_state:
    reset_detection()
    st.session_state.det_video = None


# ---------- Zone state ----------
# st.session_state.zones is the single source of truth: a list of dicts
#   {"id", "name", "type", "points" (normalized (x, y) tuples), "color" (#RRGGBB), "loiter_s",
#    "inactive_s", "unattended_s", "work_type", "crew_size"}. The last four are for workstations.
# Widgets for the SELECTED zone are keyed by its id and write back into that zone's dict only,
# so editing one zone never touches the others.
def _new_zone_id() -> str:
    st.session_state.zone_seq += 1
    return f"z{st.session_state.zone_seq}"


def _next_zone_name() -> str:
    names = {z["name"].strip().lower() for z in st.session_state.zones}
    number = len(st.session_state.zones) + 1
    while f"zone {number}" in names:
        number += 1
    return f"Zone {number}"


def _next_zone_color() -> str:
    used = {z["color"].lower() for z in st.session_state.zones}
    for color in config.ZONE_PALETTE_HEX:
        if color.lower() not in used:
            return color
    return config.ZONE_PALETTE_HEX[len(st.session_state.zones) % len(config.ZONE_PALETTE_HEX)]


def _make_zone(
    name=None,
    points=None,
    color=None,
    loiter_s=None,
    zone_type=None,
    inactive_s=config.WORK_TYPE_IDLE_S[config.DEFAULT_WORK_TYPE],
    unattended_s=config.STATION_AWAY_S,
    work_type=config.DEFAULT_WORK_TYPE,
    crew_size=1,
) -> dict:
    return {
        "id": _new_zone_id(),
        "name": name or _next_zone_name(),
        "type": zone_type if zone_type in config.ZONE_TYPES else config.DEFAULT_ZONE_TYPE,
        "points": [tuple(p) for p in (points or [])],
        "color": color or _next_zone_color(),
        "loiter_s": float(loiter_s if loiter_s is not None else config.LOITERING_THRESHOLD_S),
        "inactive_s": float(inactive_s),
        "unattended_s": float(unattended_s),
        "work_type": work_type if work_type in config.WORK_TYPE_IDLE_S else config.DEFAULT_WORK_TYPE,
        "crew_size": int(crew_size),
    }


def _selected_zone() -> dict | None:
    zone_id = st.session_state.get("selected_zone_id")
    return next((z for z in st.session_state.zones if z["id"] == zone_id), None)


def zones_load_defaults() -> None:
    _set_zones(
        [
            _make_zone(
                name=spec["name"],
                points=spec["polygon"],
                color=config.ZONE_PALETTE_HEX[index % len(config.ZONE_PALETTE_HEX)],
                loiter_s=spec.get("loiter_threshold_s"),
                zone_type=spec.get("type", "restricted"),
            )
            for index, spec in enumerate(config.DEFAULT_ZONES)
        ]
    )


@st.cache_resource
def get_db() -> Database:
    return Database(config.DB_PATH)


def _load_saved_zones(camera: str) -> bool:
    """Replace the zones on screen with the camera's saved ones. False if it has none."""
    saved = get_db().load_zones(camera)
    if saved:
        _set_zones(
            [
                _make_zone(zone_type=z["type"], **{key: value for key, value in z.items() if key != "type"})
                for z in saved
            ]
        )
    return bool(saved)


def camera_load_zones() -> None:
    camera = st.session_state.get("camera_input", "").strip()
    try:
        if _load_saved_zones(camera):
            st.session_state.zone_notice = ("success", f"Loaded the zones saved for '{camera}'.")
        else:
            st.session_state.zone_notice = ("warning", f"No zones are saved for '{camera}'.")
    except sqlite3.Error as exc:
        st.session_state.zone_notice = ("error", f"Could not load the zones: {exc}")


def camera_save_zones() -> None:
    camera = st.session_state.camera_name.strip()
    try:
        get_db().save_zones(camera, st.session_state.zones)
        st.session_state.zone_notice = ("success", f"Saved the zones for '{camera}'.")
    except (sqlite3.Error, ValueError) as exc:
        st.session_state.zone_notice = ("error", f"Could not save the zones: {exc}")


def _set_zones(zones: list[dict]) -> None:
    st.session_state.zones = zones
    st.session_state.selected_zone_id = zones[0]["id"] if zones else None
    st.session_state.zone_text_dirty = {z["id"] for z in zones}


def work_type_changed(zone_id: str) -> None:
    """Give the zone the idle limit that suits its new type of work."""
    zone = next(z for z in st.session_state.zones if z["id"] == zone_id)
    zone["work_type"] = st.session_state[f"zone_work_{zone_id}"]
    zone["inactive_s"] = config.WORK_TYPE_IDLE_S[zone["work_type"]]
    st.session_state.pop(f"zone_inactive_{zone_id}", None)  # redraw the box with the new value


@dataclass(frozen=True)
class CameraClip:
    """A clip recorded on the Cameras page, usable like an uploaded file."""

    camera: str
    path: Path

    @property
    def name(self) -> str:
        return f"{self.camera}.mp4"

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


def camera_clips() -> list[CameraClip]:
    try:
        cameras = get_db().load_cameras()
    except sqlite3.Error:
        return []
    clips = [CameraClip(camera.name, config.CLIP_DIR / f"{camera.camera_id}.mp4") for camera in cameras]
    return [clip for clip in clips if clip.path.is_file()]


def clip_chosen() -> None:
    """Work on the zones of the camera the clip came from."""
    clip = st.session_state.camera_clip
    if clip is None:
        return
    st.session_state.camera_name = clip.camera
    st.session_state.pop("camera_input", None)  # redraw the name box with the new value
    try:
        if not _load_saved_zones(clip.camera):
            _set_zones([])  # another camera's zones would not fit this view
    except sqlite3.Error as exc:
        st.session_state.zone_notice = ("error", f"Could not load the zones: {exc}")


def zone_add() -> None:
    zone = _make_zone()
    st.session_state.zones.append(zone)
    st.session_state.selected_zone_id = zone["id"]
    st.session_state.zone_text_dirty.add(zone["id"])


def zone_delete() -> None:
    zones = st.session_state.zones
    zone_id = st.session_state.get("selected_zone_id")
    index = next((i for i, z in enumerate(zones) if z["id"] == zone_id), None)
    if index is None:
        return
    del zones[index]
    st.session_state.selected_zone_id = zones[min(index, len(zones) - 1)]["id"] if zones else None


def zone_undo() -> None:
    zone = _selected_zone()
    if zone and zone["points"]:
        zone["points"] = zone["points"][:-1]
        st.session_state.zone_text_dirty.add(zone["id"])


def zone_clear() -> None:
    zone = _selected_zone()
    if zone:
        zone["points"] = []
        st.session_state.zone_text_dirty.add(zone["id"])


if "zones" not in st.session_state:
    st.session_state.zone_seq = 0
    st.session_state.zone_last_click = None
    st.session_state.zone_notice = None
    st.session_state.camera_name = config.DEFAULT_CAMERA
    try:
        has_saved_zones = _load_saved_zones(config.DEFAULT_CAMERA)
    except sqlite3.Error as exc:
        has_saved_zones = False
        st.session_state.zone_notice = ("error", f"Could not load saved zones: {exc}")
    if not has_saved_zones:
        zones_load_defaults()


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


@st.cache_resource(show_spinner="Loading YOLOv8n (the first run downloads the weights)...")
def get_model():
    """Load YOLO once per server process; never called inside the frame loop's body."""
    return load_model(MODEL_NAME)


@st.cache_resource(show_spinner="Loading the pose model (the first run downloads the weights)...")
def get_pose_model():
    return load_model(POSE_MODEL_NAME)


def to_display_rgb(frame_bgr):
    """Downscale for the browser (if needed) and convert BGR -> RGB."""
    height, width = frame_bgr.shape[:2]
    if width > DISPLAY_MAX_WIDTH:
        scale = DISPLAY_MAX_WIDTH / width
        frame_bgr = cv2.resize(
            frame_bgr, (DISPLAY_MAX_WIDTH, int(height * scale)), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def draw_zone_editor(frame_bgr, zones: list[dict], selected_id: str | None):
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


def record_frame(stats, detections, infer_ms, frame_idx, total_frames, elapsed_s, display_rgb):
    """Update the running statistics with one processed frame (no per-frame history kept)."""
    summary = summarize_detections(detections)
    stats["processed"] += 1
    stats["infer_ms"] = infer_ms
    stats["infer_total_ms"] += infer_ms
    stats["fps"] = stats["processed"] / elapsed_s if elapsed_s > 0 else 0.0
    stats["progress"] = min(1.0, (frame_idx + 1) / total_frames) if total_frames > 0 else 0.0
    stats["tracked_now"] = summary["tracked_people"]
    stats["total_now"] = summary["total"]
    stats["active_ids"] = summary["active_ids"]
    stats["by_category_now"] = summary["by_category"]
    stats["detections_now"] = [
        (d["label"], d["confidence"], d.get("track_id")) for d in detections
    ]
    stats["peak_tracked"] = max(stats["peak_tracked"], summary["tracked_people"])
    for label, count in summary["by_category"].items():
        stats["cumulative"][label] = stats["cumulative"].get(label, 0) + count
    for person_id in summary["active_ids"]:
        stats["unique_ids"].add(person_id)
        entry = stats["id_log"].setdefault(
            person_id, {"first": frame_idx, "last": frame_idx, "frames": 0}
        )
        entry["last"] = frame_idx
        entry["frames"] += 1
    stats["last_frame"] = display_rgb


def format_zone_lines(zone_status: list[dict]) -> str:
    """HTML lines (one per zone) with the zone colour, occupants and event counts."""
    lines = []
    for zone in zone_status:
        inside = ", ".join(f"#{pid} ({secs:.1f} s)" for pid, secs in zone["occupants"]) or "nobody"
        loitering = (
            f' · loitering {zone["loitering"]} (limit {zone["threshold_s"]:g} s)'
            if zone["raises_alerts"]
            else ""
        )
        lines.append(
            f'<span style="color:{zone["color_hex"]}; font-size:1.2em">●</span> '
            f'<b>{html.escape(zone["name"])}</b> ({zone["zone_type"]}): '
            f'{len(zone["occupants"])} inside: {inside} · '
            f'entries {zone["entries"]} · exits {zone["exits"]}{loitering}'
        )
    return "<br>".join(lines)


def render_live_stats(ui: dict, stats: dict) -> None:
    zone_status = stats.get("zone_status", [])
    event_counts = stats.get("event_counts", {})
    people_in_zones = len({pid for zone in zone_status for pid, _ in zone["occupants"]})

    ui["tracked"].metric("Tracked people", stats["tracked_now"])
    ui["total"].metric("Total detections", stats["total_now"])
    ui["unique"].metric("Unique IDs seen", len(stats["unique_ids"]))
    ui["infer"].metric("Inference time", f"{stats['infer_ms']:.0f} ms")
    ui["fps"].metric("Processing FPS", f"{stats['fps']:.1f}")
    ui["frames"].metric("Processed frames", f"{stats['processed']:,}")

    ui["inzone"].metric("People in zones", people_in_zones)
    ui["entries"].metric("Restricted/hazard entries", event_counts.get(EVENT_ENTRY, 0))
    ui["loiter"].metric("Loitering alerts", event_counts.get(EVENT_LOITERING, 0))
    ui["vtime"].metric("Video time", format_timestamp(stats.get("video_time_s", 0.0)))

    avg_ms = stats["infer_total_ms"] / stats["processed"] if stats["processed"] else 0.0
    activities = stats["activities_now"]
    active = (
        ", ".join(
            f"#{pid} {activities[pid][0]}" if pid in activities else f"#{pid}" for pid in stats["active_ids"]
        )
        or "none"
    )
    if stats["by_category_now"]:
        categories = " · ".join(
            f"{label} ×{count}" for label, count in sorted(stats["by_category_now"].items())
        )
    else:
        categories = "none"
    ui["summary"].markdown(
        f"**Active person IDs:** {active}  \n"
        f"**Categories in frame:** {categories}  \n"
        f"**Average inference + tracking:** {avg_ms:.0f} ms · "
        f"**Peak tracked people in a frame:** {stats['peak_tracked']}"
    )

    if zone_status:
        ui["zones"].markdown(
            "**Zone occupancy**<br>" + format_zone_lines(zone_status), unsafe_allow_html=True
        )
    else:
        ui["zones"].caption("Per-zone occupancy appears here during analysis.")

    if stats["detections_now"]:
        ordered = sorted(
            stats["detections_now"],
            key=lambda d: (d[0] != "PERSON", d[2] if d[2] is not None else 10**9),
        )
        rows = [
            {
                "Track ID": str(track_id) if track_id is not None else "—",
                "Class": label,
                "Confidence": f"{conf * 100:.1f}%",
            }
            for label, conf, track_id in ordered[:12]
        ]
        ui["table"].dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        ui["table"].caption("No detections in this frame.")


def render_zone_analytics(container, engine, now_s: float, allow_download: bool = False) -> None:
    """Show occupancy and time per zone, and movements between zones."""
    with container.container():
        st.markdown("#### Zone analytics")
        if engine is None or not engine.zones:
            st.caption("Occupancy, time per zone and movements appear here during analysis.")
            return

        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Zone": row["name"],
                        "Type": row["zone_type"].capitalize(),
                        "Inside now": row["inside_now"],
                        "Peak inside": row["peak"],
                        "Visits": row["visits"],
                        "Track IDs": row["people"],
                        "Total time": format_timestamp(row["total_s"]),
                        "Average visit": format_timestamp(row["average_s"]),
                        "Longest visit": format_timestamp(row["longest_s"]),
                    }
                    for row in summarize_zones(engine.zones, engine.visits, now_s)
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

        names = {zone.zone_id: zone.name for zone in engine.zones}
        movements = find_movements(engine.visits)
        st.markdown("**Movement between zones**")
        if movements:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "From": names[row["from_zone_id"]],
                            "To": names[row["to_zone_id"]],
                            "Times": row["count"],
                            "Average travel (s)": round(row["average_travel_s"], 1),
                        }
                        for row in summarize_movements(movements)
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("Nobody has moved from one zone to another yet.")

        if not allow_download or not engine.visits:
            return
        end_labels = {
            END_LEFT: "Left the zone",
            END_LOST: "Tracking lost inside",
            END_RUN: "Still inside at end",
        }
        presences = join_visits(engine.visits)
        with st.expander(f"Entry and exit log ({len(presences)} visits)"):
            log = pd.DataFrame(
                [
                    {
                        "Track ID": visit.ids_label,
                        "Zone": visit.zone_name,
                        "Type": visit.zone_type.capitalize(),
                        "Entered": format_timestamp(visit.entry_s),
                        "Left": format_timestamp(visit.exit_s) if visit.exit_s is not None else "—",
                        "Duration (s)": round(visit.duration_s(now_s), 1),
                        "Ended": end_labels.get(visit.end_reason, "In progress"),
                    }
                    for visit in presences
                ]
            )
            st.dataframe(log, hide_index=True, use_container_width=True)
            st.download_button(
                "Download visit log (CSV)",
                log.to_csv(index=False).encode("utf-8"),
                file_name="ai_sentinel_visits.csv",
                mime="text/csv",
            )
        st.caption(
            "Times are per track ID, not per named person. If tracking loses someone, they may get "
            "a new ID and their time is split between the two."
        )


def load_crews(camera: str, shift) -> dict[str, list[str]]:
    """Lower-case zone name -> names of the workers assigned to it in this shift."""
    crews: dict[str, list[str]] = {}
    if shift is None:
        return crews
    try:
        for row in get_db().load_assignments(shift.shift_id):
            if row["camera"].lower() == camera.strip().lower():
                crews.setdefault(row["zone"].lower(), []).append(row["worker"])
    except sqlite3.Error:
        pass  # the names are extra information; the station figures do not depend on them
    return crews


def render_stations(container, stations: StationMonitor | None, crews: dict, now_s: float) -> None:
    """Work status and worker time for every workstation."""
    with container.container():
        st.markdown("#### Workstations")
        if stations is None:
            st.caption("Crew status appears here during analysis.")
            return
        if not stations.stations:
            st.caption("No workstation zones. Set a zone's type to Workstation to follow its crew.")
            return
        rows = stations.status(now_s)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Station": row.zone.name,
                        "Work": row.zone.work_type.capitalize(),
                        "Status": row.label,
                        "Present": f"{row.present} of {row.zone.crew_size}",
                        "Active now": row.active,
                        "Possibly idle now": row.idle,
                        "Can't tell now": row.unclear,
                        "Attendance": f"{row.attendance:.0%}" if row.attendance is not None else "—",
                        "Active": format_timestamp(row.active_s),
                        "Possibly idle": format_timestamp(row.idle_s),
                        "Can't tell": format_timestamp(row.unclear_s),
                        "Away": format_timestamp(row.away_s),
                        "Break": format_timestamp(row.break_s),
                        "Crew": ", ".join(crews.get(row.zone.name.lower(), [])) or "—",
                    }
                    for row in rows
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Times are worker time: two people present for 5 minutes count as 10. The camera counts people but "
            "does not know who they are, so figures belong to the whole crew. 'Possibly idle' means no "
            "movement was seen for the station's limit; check before acting on it."
        )


def activity_timeline(segments: list) -> alt.LayerChart:
    """One row per person; coloured bars show what they were doing over the video."""
    tracked: dict[int, float] = {}
    for segment in segments:
        tracked[segment.track_id] = tracked.get(segment.track_id, 0.0) + segment.duration_s
    shown = sorted(sorted(tracked, key=tracked.get, reverse=True)[:TIMELINE_MAX_PEOPLE])
    end = max((segment.end_s for segment in segments), default=0.0)
    data = pd.DataFrame(
        [
            {
                "Person": f"ID {s.track_id}",
                "Activity": s.activity.capitalize(),
                "start": s.start_s,
                "end": s.end_s,
                "From": format_timestamp(s.start_s),
                "To": format_timestamp(s.end_s),
                "Seconds": round(s.duration_s, 1),
                "No movement (s)": round(s.inactive_s, 1),
                "Label": s.activity.capitalize() if s.duration_s >= 0.12 * end else "",
            }
            for s in segments
            if s.track_id in shown and s.duration_s > 0
        ],
        columns=["Person", "Activity", "start", "end", "From", "To", "Seconds", "No movement (s)", "Label"],
    )
    base = alt.Chart(data).encode(
        y=alt.Y(
            "Person:N",
            sort=[f"ID {track_id}" for track_id in shown],
            title=None,
            axis=alt.Axis(ticks=False, domain=False),
        )
    )
    bars = base.mark_bar(size=20, cornerRadius=3, stroke="#0a1128", strokeWidth=2).encode(
        x=alt.X("start:Q", title="Video time (seconds)", scale=alt.Scale(domain=[0, max(end, 0.1)])),
        x2="end:Q",
        color=alt.Color(
            "Activity:N",
            scale=alt.Scale(
                domain=[a.capitalize() for a in ACTIVITIES], range=[ACTIVITY_COLORS[a] for a in ACTIVITIES]
            ),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=["Person", "Activity", "From", "To", "Seconds", "No movement (s)"],
    )
    labels = base.mark_text(align="left", dx=8, color="#ffffff").encode(x="start:Q", text="Label:N")
    return (
        (bars + labels)
        .properties(height=alt.Step(32), background="#0a1128")
        .configure_axis(labelColor="#dbe4ff", titleColor="#8fa3d6", gridColor="#1b274d")
        .configure_legend(labelColor="#dbe4ff")
        .configure_view(stroke=None)
    )


def render_activity(container, engine, monitor, now_s: float, run_ended: bool = False) -> None:
    """Show time per activity for people and zones, and the timeline after the run."""
    with container.container():
        st.markdown("#### Activity")
        if engine is None:
            st.caption("Standing, walking, sitting and inactivity appear here during analysis.")
            return
        if monitor is None:
            st.caption("Activity analysis was off for this run.")
            return
        if not monitor.segments:
            st.caption("No tracked people yet.")
            return

        if run_ended:
            st.markdown("**Timeline**")
            st.altair_chart(activity_timeline(monitor.segments), use_container_width=True, theme=None)
            people_count = len({segment.track_id for segment in monitor.segments})
            if people_count > TIMELINE_MAX_PEOPLE:
                st.caption(f"Showing the {TIMELINE_MAX_PEOPLE} longest-tracked of {people_count} track IDs.")

        def columns(row: dict) -> dict:
            return {f"{activity.capitalize()} (s)": round(row[activity], 1) for activity in ACTIVITIES}

        st.markdown("**Time per person**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Track ID": row["track_id"], **columns(row), "No movement (s)": round(row["inactive"], 1)}
                    for row in summarize_people(monitor.segments)
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        by_zone = summarize_zone_activity(monitor.segments, engine.visits, now_s)
        if by_zone:
            st.markdown("**Time per zone**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Zone": zone.name, **columns(by_zone[zone.zone_id])}
                        for zone in engine.zones
                        if zone.zone_id in by_zone
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        if not run_ended:
            return
        with st.expander(f"Activity log ({len(monitor.segments)} entries)"):
            log = pd.DataFrame(
                [
                    {
                        "Track ID": s.track_id,
                        "Activity": s.activity.capitalize(),
                        "From": format_timestamp(s.start_s),
                        "To": format_timestamp(s.end_s),
                        "Duration (s)": round(s.duration_s, 1),
                        "No movement (s)": round(s.inactive_s, 1),
                    }
                    for s in monitor.segments
                ]
            )
            st.dataframe(log, hide_index=True, use_container_width=True)
            st.download_button(
                "Download activity log (CSV)",
                log.to_csv(index=False).encode("utf-8"),
                file_name="ai_sentinel_activity.csv",
                mime="text/csv",
            )
        st.caption(
            "Activity is estimated from body position and can be wrong. 'Unknown' means the legs were not "
            "visible enough. Use a fixed camera: a moving camera can look like walking."
        )


def render_event_panel(container, engine, allow_download: bool = False) -> None:
    """Show the latest alerts (with snapshots) and the full event history."""
    with container.container():
        st.markdown("#### Security alerts & zone history")
        if engine is None or not engine.events:
            st.caption(
                "No security events yet. Events appear here when a tracked person enters "
                "a restricted or hazard zone, or when a workstation rule is broken."
            )
            if engine is not None and engine.last_error:
                st.warning(engine.last_error)
            return

        latest = engine.events[-4:][::-1]
        columns = st.columns(4)
        for column, event in zip(columns, latest):
            with column:
                icon = EVENT_ICONS.get(event.event_type, "•")
                st.markdown(
                    f"**{icon} {event.event_type}**  \n"
                    f"Zone **{event.zone_name}**  \n"
                    f"Track ID **{event.track_label}** · video time **{event.timestamp_label}**"
                )
                if event.snapshot_path and Path(event.snapshot_path).is_file():
                    st.image(event.snapshot_path, use_container_width=True)
                else:
                    st.caption("No snapshot available for this event.")
                st.caption(event.description)

        if engine.last_error:
            st.warning(engine.last_error)

        with st.expander(f"Event history ({len(engine.events)} events)", expanded=True):
            history = pd.DataFrame([event.as_row() for event in reversed(engine.events)])
            st.dataframe(history, hide_index=True, use_container_width=True)
            if allow_download:
                st.download_button(
                    "Download event history (CSV)",
                    history.to_csv(index=False).encode("utf-8"),
                    file_name="ai_sentinel_events.csv",
                    mime="text/csv",
                )


# ---------- Header ----------
title_col, status_col = st.columns([3, 2])
with title_col:
    st.title("🛡️ AI Sentinel")
    st.markdown(
        '<p class="sentinel-subtitle">Intelligent CCTV Surveillance & Activity Monitoring</p>',
        unsafe_allow_html=True,
    )
status_slot = status_col.container()

st.divider()

# ---------- Upload ----------
st.subheader("Video Upload")
uploaded = st.file_uploader(
    "Upload CCTV footage",
    type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
    help="Supported formats: MP4, AVI, MOV",
)
clips = camera_clips()
if uploaded is None and clips:
    uploaded = st.selectbox(
        "Or use a clip from a camera",
        options=[None, *clips],
        format_func=lambda clip: "Choose a camera" if clip is None else clip.camera,
        key="camera_clip",
        on_change=clip_chosen,
        help="Record clips on the Cameras page. Draw the zones here and save them; live monitoring uses "
        "them within a few seconds.",
    )

if uploaded is None:
    reset_detection()
    st.session_state.det_video = None
    with status_slot:
        render_status("standby")
    st.info("Upload an MP4, AVI or MOV file to begin.")
    st.stop()

data = uploaded.getvalue()

if len(data) == 0:
    with status_slot:
        render_status("error")
    st.error("The uploaded file is empty (0 bytes). Please upload a valid video.")
    st.stop()

try:
    video_path = save_uploaded_video(uploaded.name, data, VIDEOS_DIR)
except (VideoProcessingError, OSError) as exc:
    with status_slot:
        render_status("error")
    st.error(f"Could not save the uploaded file: {exc}")
    st.stop()

is_valid, message = validate_video(video_path)
if not is_valid:
    video_path.unlink(missing_ok=True)  # do not keep rejected files
    with status_slot:
        render_status("error")
    st.error(f"Invalid video: {message}")
    st.stop()

try:
    metadata = get_video_metadata(video_path)
    first_frame = extract_first_frame(video_path)
except VideoProcessingError as exc:
    with status_slot:
        render_status("error")
    st.error(f"Could not process the video: {exc}")
    st.stop()

# A different video was loaded: discard any previous run (including event-engine state).
# The configured zones are kept (they are normalized, so they apply to any resolution).
if st.session_state.det_video != str(video_path):
    reset_detection()
    st.session_state.det_video = str(video_path)

det_state = st.session_state.det_state

with status_slot:
    render_status("processing" if det_state == "running" else "ready")
st.success(f"Loaded **{uploaded.name}** successfully.")

# ---------- Preview ----------
st.subheader("Video Preview")
left, right = st.columns(2)
with left:
    st.markdown("**Uploaded video**")
    st.video(data)
    st.caption(
        "Playback depends on your browser's codec support. AVI and some MOV files may not "
        "play here even though OpenCV can read them."
    )
with right:
    st.markdown("**First frame (extracted with OpenCV)**")
    st.image(first_frame, channels="RGB", use_container_width=True)

# ---------- Metadata ----------
st.subheader("Video Information")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Resolution", f"{metadata['width']} × {metadata['height']}")
m2.metric("FPS", f"{metadata['fps']:.2f}" if metadata["fps"] else "N/A")
m3.metric("Frame Count", f"{metadata['frame_count']:,}")
m4.metric("Duration", format_duration(metadata["duration_seconds"]))
if not metadata["fps"]:
    st.caption(
        f"This video does not report its FPS, so event timestamps assume {config.FALLBACK_FPS:g} FPS."
    )

with st.expander("File details"):
    details = pd.DataFrame(
        {
            "Property": ["File name", "Size (MB)", "Saved to"],
            "Value": [
                uploaded.name,
                f"{len(data) / (1024 * 1024):.2f}",
                str(video_path.relative_to(BASE_DIR)),
            ],
        }
    )
    st.dataframe(details, hide_index=True, use_container_width=True)

# ---------- Settings (sidebar) ----------
is_running = det_state == "running"
with st.sidebar:
    st.header("Detection & Tracking Settings")
    conf_threshold = st.slider(
        "Confidence threshold",
        0.10,
        0.90,
        DEFAULT_CONFIDENCE,
        0.05,
        disabled=is_running,
        help="Boxes below this confidence are hidden and not counted. The tracker still "
        "sees lower-confidence boxes internally, which helps it keep IDs through partial occlusion.",
    )
    frame_step = st.slider(
        "Process every Nth frame",
        1,
        10,
        1,
        disabled=is_running,
        help="1 = every frame (best for tracking). Skipping frames is faster on CPU, but people "
        "move farther between processed frames, so IDs are more likely to switch.",
    )
    imgsz = st.select_slider(
        "Inference size (px)",
        options=[320, 416, 480, 640],
        value=DEFAULT_IMGSZ,
        disabled=is_running,
        help="Smaller is faster on CPU but may miss small or distant objects.",
    )
    analyse_activity = st.checkbox(
        "Analyse activity",
        value=True,
        disabled=is_running,
        help="Recognises standing, walking, sitting and inactivity. Uses a pose model that detects "
        "people only, so vehicles and bags are not reported.",
    )
    people_only = st.checkbox(
        "Track people only",
        value=False,
        disabled=is_running or analyse_activity,
        help="Off: all 9 supported classes are detected, and IDs are shown for people. "
        "On: only people are detected and tracked (faster, and person IDs are never skipped "
        "because of vehicles or bags).",
    )

    st.divider()
    st.header("Shift")
    try:
        shifts = get_db().load_shifts()
    except sqlite3.Error as exc:
        shifts = []
        st.warning(f"Could not load the shifts: {exc}")
    use_shifts = st.checkbox(
        "Apply shift and break times",
        value=False,
        disabled=is_running or not shifts,
        help="Breaks and off-shift time are not counted as away and raise no alerts. Add shifts on the "
        "'Workers and Shifts' page.",
    )
    recorded_at = None
    if use_shifts and shifts:
        date_col, time_col = st.columns(2)
        recorded_at = datetime.combine(
            date_col.date_input("Recorded on", key="recorded_date", disabled=is_running),
            time_col.time_input(
                "Start time", value=clock_time(9, 0), step=60, key="recorded_time", disabled=is_running
            ),
        )
    schedule = Schedule(shifts, recorded_at)

    st.divider()
    st.header("Camera & Zones")
    st.session_state.camera_name = st.text_input(
        "Camera name",
        value=st.session_state.camera_name,
        key="camera_input",
        disabled=is_running,
        help="Zones are saved per camera, and each run is stored under this name.",
    )
    camera_ok = bool(st.session_state.camera_name.strip())
    if not camera_ok:
        st.warning("Enter a camera name.")
    st.button(
        "Load saved zones",
        on_click=camera_load_zones,
        disabled=is_running or not camera_ok,
        use_container_width=True,
        help="Replaces the zones on screen with the ones saved for this camera.",
    )
    if st.session_state.zone_notice:
        level, text = st.session_state.zone_notice
        getattr(st, level)(text)
        st.session_state.zone_notice = None
    try:
        saved_cameras = get_db().cameras_with_zones()
    except sqlite3.Error:
        saved_cameras = []
    if saved_cameras:
        st.caption("Cameras with saved zones: " + ", ".join(saved_cameras))

    zones = st.session_state.zones
    zone_ids = [z["id"] for z in zones]
    zone_labels = {z["id"]: (z["name"].strip() or "Unnamed zone") for z in zones}

    if zone_ids:
        if st.session_state.get("selected_zone_id") not in zone_ids:
            st.session_state.selected_zone_id = zone_ids[0]
        st.selectbox(
            "Zone to edit",
            options=zone_ids,
            format_func=lambda zone_id: zone_labels.get(zone_id, zone_id),
            key="selected_zone_id",
            disabled=is_running,
        )
    else:
        st.session_state.selected_zone_id = None

    add_col, delete_col = st.columns(2)
    add_col.button("➕ Add zone", on_click=zone_add, disabled=is_running, use_container_width=True)
    delete_col.button(
        "🗑 Delete zone",
        on_click=zone_delete,
        disabled=is_running or not zone_ids,
        use_container_width=True,
    )

    selected_zone = _selected_zone()
    if selected_zone is None:
        st.info("No zones yet. Click 'Add zone', then click corners on the video frame to draw it.")
    else:
        zone_id = selected_zone["id"]

        name_input = st.text_input(
            "Zone name",
            value=selected_zone["name"],
            key=f"zone_name_{zone_id}",
            disabled=is_running,
            help="Must be unique. Use plain English letters and digits: OpenCV cannot draw "
            "other scripts on the video.",
        )
        if name_input != selected_zone["name"]:
            selected_zone["name"] = name_input
            st.rerun()  # refresh the zone selector labels

        selected_zone["type"] = st.selectbox(
            "Zone type",
            options=config.ZONE_TYPES,
            index=config.ZONE_TYPES.index(selected_zone["type"]),
            format_func=str.capitalize,
            key=f"zone_type_{zone_id}",
            disabled=is_running,
            help="All zones measure occupancy, time and movement. Only restricted and hazard "
            "zones raise alerts.",
        )
        raises_alerts = selected_zone["type"] in config.ALERT_ZONE_TYPES

        selected_zone["color"] = st.color_picker(
            "Zone colour",
            value=selected_zone["color"],
            key=f"zone_color_{zone_id}",
            disabled=is_running,
        )
        selected_zone["loiter_s"] = float(
            st.number_input(
                "Loitering threshold (seconds)",
                min_value=1.0,
                max_value=3600.0,
                value=float(selected_zone["loiter_s"]),
                step=1.0,
                key=f"zone_loiter_{zone_id}",
                disabled=is_running or not raises_alerts,
                help="Continuous video time inside THIS zone before one LOITERING alert is raised.",
            )
        )

        if selected_zone["type"] == "workstation":
            work_types = list(config.WORK_TYPE_IDLE_S)
            st.selectbox(
                "Type of work",
                options=work_types,
                index=work_types.index(selected_zone["work_type"]),
                format_func={"computer": "Computer / design", "machine": "Machine", "tools": "Tools"}.get,
                key=f"zone_work_{zone_id}",
                on_change=work_type_changed,
                args=(zone_id,),
                disabled=is_running,
                help="Computer: being at the desk is active. Machine: being at the machine is active until "
                "nothing moves for the idle limit. Tools: hands must be visible and moving.",
            )
            selected_zone["crew_size"] = int(
                st.number_input(
                    "Workers expected",
                    min_value=1,
                    max_value=100,
                    value=selected_zone["crew_size"],
                    key=f"zone_crew_{zone_id}",
                    disabled=is_running,
                    help="How many should be here at the same time. Use a lower number if the camera cannot "
                    "see all of them at once.",
                )
            )
            selected_zone["unattended_s"] = 60.0 * float(
                st.number_input(
                    "Alert when workers are away for (minutes, 0 = off)",
                    min_value=0.0,
                    max_value=600.0,
                    value=selected_zone["unattended_s"] / 60.0,
                    step=0.5,
                    key=f"zone_unattended_{zone_id}",
                    disabled=is_running,
                )
            )
            if selected_zone["work_type"] == "computer":
                st.caption("No idle limit for computer work: sitting still is normal there.")
            else:
                selected_zone["inactive_s"] = 60.0 * float(
                    st.number_input(
                        "Possibly idle after no movement for (minutes, 0 = off)",
                        min_value=0.0,
                        max_value=600.0,
                        value=selected_zone["inactive_s"] / 60.0,
                        step=0.5,
                        key=f"zone_inactive_{zone_id}",
                        disabled=is_running or not analyse_activity,
                        help="Judged only while an arm is visible. Needs 'Analyse activity'.",
                    )
                )

        # Keep the polygon text box in sync with the clicked corners. This must happen BEFORE the
        # text_area below is created (Streamlit forbids changing a widget's value afterwards).
        text_key = f"zone_text_{zone_id}"
        if (
            zone_id in st.session_state.zone_text_dirty
            or text_key not in st.session_state
            or st.session_state.get("zone_text_owner") != zone_id
        ):
            st.session_state[text_key] = polygon_to_text(selected_zone["points"])
            st.session_state.zone_text_owner = zone_id
            st.session_state.zone_text_dirty.discard(zone_id)

        with st.expander("Polygon coordinates (advanced)"):
            polygon_text = st.text_area(
                "Corners (normalized x, y per line)",
                key=text_key,
                height=150,
                disabled=is_running,
                help="Click corners on the 'Zone Editor' image, or type them here: one corner per line "
                "as 'x, y' with values from 0 to 1. x: 0 = left edge, 1 = right edge. "
                "y: 0 = TOP edge, 1 = BOTTOM edge. At least 3 points, in order around the shape, "
                "edges must not cross. Press Ctrl+Enter (or click outside the box) to apply.",
            )
        try:
            selected_zone["points"] = list(parse_polygon_text(polygon_text))  # typed edits apply here
        except ZoneConfigError as exc:
            st.warning(f"Selected zone: {exc}")

    if zones:
        st.caption("All zones")
        st.dataframe(
            pd.DataFrame(
                {
                    "Zone": [zone_labels[z["id"]] for z in zones],
                    "Type": [z["type"].capitalize() for z in zones],
                    "Corners": [len(z["points"]) for z in zones],
                    "Loiter (s)": [
                        f"{z['loiter_s']:g}" if z["type"] in config.ALERT_ZONE_TYPES else "—" for z in zones
                    ],
                    "Status": ["OK" if zone_polygon_problem(z) is None else "Incomplete" for z in zones],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    # Drawn after the zone widgets, so it always saves the edits that are on screen.
    if st.button(
        "Save zones for this camera",
        disabled=is_running or not camera_ok or bool(check_zones(zones)),
        use_container_width=True,
        help="Replaces the zones previously saved for this camera.",
    ):
        camera_save_zones()
        st.rerun()  # show the result and refresh the list of saved cameras

    st.caption(
        "Settings are locked while processing. Press Stop to change them.\n\n"
        f"Model: {POSE_MODEL_NAME if analyse_activity else MODEL_NAME} (COCO, CPU) · Tracker: ByteTrack"
    )

# ---------- Zone editor / preview ----------
zone_problems = check_zones(st.session_state.zones)
zones_ok = not zone_problems
selected_zone = _selected_zone()

st.divider()
st.subheader("Zone Editor")
zone_left, zone_right = st.columns([2, 1])

frame_h, frame_w = first_frame.shape[:2]
canvas_w = min(ZONE_CANVAS_WIDTH, frame_w)
canvas_h = max(1, round(frame_h * canvas_w / frame_w))
canvas_bgr = cv2.cvtColor(
    cv2.resize(first_frame, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR
)
draw_zone_editor(
    canvas_bgr, st.session_state.zones, selected_zone["id"] if selected_zone else None
)
canvas_image = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
points_count = len(selected_zone["points"]) if selected_zone else 0

with zone_left:
    can_click = HAS_CLICK_CANVAS and not is_running
    if can_click:
        click = streamlit_image_coordinates(canvas_image, width=canvas_w, key="zone_canvas")
        if selected_zone is None:
            st.caption("Add a zone in the sidebar, then click here to place its corners.")
        else:
            st.caption(
                f"Editing **{selected_zone['name'].strip() or 'Unnamed zone'}**: {points_count} corner(s) placed. "
                f"Click the image to add corner {points_count + 1}. Place corners in order around the "
                "shape (at least 3). All zones are shown; the selected one has numbered corners."
            )

        # The component keeps returning its last click on later reruns, so each click is
        # identified by its time stamp and position and is only added once.
        if click is not None and selected_zone is not None:
            click_id = (click.get("unix_time"), click.get("x"), click.get("y"))
            if click_id != st.session_state.zone_last_click:
                st.session_state.zone_last_click = click_id
                shown_w = click.get("width") or canvas_w
                shown_h = click.get("height") or canvas_h
                norm_x = min(max(click["x"] / max(shown_w - 1, 1), 0.0), 1.0)
                norm_y = min(max(click["y"] / max(shown_h - 1, 1), 0.0), 1.0)
                selected_zone["points"] = [*selected_zone["points"], (round(norm_x, 3), round(norm_y, 3))]
                st.session_state.zone_text_dirty.add(selected_zone["id"])
                st.rerun()  # redraw the polygon and refresh the sidebar text box
    else:
        st.image(canvas_image, use_container_width=True)
        if not HAS_CLICK_CANVAS:
            st.info(
                "Click-to-draw needs the 'streamlit-image-coordinates' package "
                "(pip install streamlit-image-coordinates). You can still edit each zone's "
                "polygon as text in the sidebar."
            )
        else:
            st.caption("The zone editor is locked while processing. Press Stop to edit it.")

    if zone_problems:
        st.warning(
            "Fix these zone issues before starting:\n" + "\n".join(f"- {p}" for p in zone_problems)
        )
    elif not st.session_state.zones:
        st.info("No zones configured: tracking will run without zone events.")
    colors = [z["color"].lower() for z in st.session_state.zones]
    if len(set(colors)) < len(colors):
        st.caption("Two zones share the same colour. Pick different colours so they are easy to tell apart.")

with zone_right:
    st.markdown("**Zone editor**")
    if selected_zone is not None:
        st.markdown(
            f'Editing: <span style="color:{selected_zone["color"]}; font-size:1.2em">●</span> '
            f'<b>{html.escape(selected_zone["name"].strip() or "Unnamed zone")}</b>',
            unsafe_allow_html=True,
        )
    st.caption(
        "Pick the zone to edit in the sidebar, then click its corners on the image. A person is "
        "'inside' a zone when the bottom-center of their box is inside that zone's polygon."
    )
    st.button(
        "↩ Undo last point",
        on_click=zone_undo,
        disabled=is_running or points_count == 0,
        use_container_width=True,
    )
    st.button(
        "✖ Clear points of this zone",
        on_click=zone_clear,
        disabled=is_running or points_count == 0,
        use_container_width=True,
    )
    st.button(
        "⟲ Reset all zones to defaults",
        on_click=zones_load_defaults,
        disabled=is_running,
        use_container_width=True,
    )
    if st.session_state.zones:
        st.markdown(
            "<br>".join(
                f'<span style="color:{z["color"]}; font-size:1.2em">●</span> '
                f'{html.escape(z["name"].strip() or "Unnamed zone")}'
                for z in st.session_state.zones
            ),
            unsafe_allow_html=True,
        )
    if selected_zone is not None and zone_polygon_problem(selected_zone) is None:
        zone_px = polygon_to_pixels(selected_zone["points"], frame_w, frame_h)
        st.dataframe(
            pd.DataFrame(
                {
                    "Point": list(range(1, len(zone_px) + 1)),
                    f"x px (of {frame_w})": zone_px[:, 0].tolist(),
                    f"y px (of {frame_h})": zone_px[:, 1].tolist(),
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

# ---------- Detection, tracking & events ----------
st.divider()
st.subheader("Detection, Tracking & Event Monitoring")

b_start, b_stop, b_reset, _ = st.columns([1, 1, 1, 3])
b_start.button(
    "▶ Start tracking",
    on_click=start_detection,
    disabled=is_running or not zones_ok or not camera_ok,
    type="primary",
    use_container_width=True,
)
b_stop.button("■ Stop", on_click=stop_detection, disabled=not is_running, use_container_width=True)
b_reset.button("↺ Reset", on_click=reset_detection, use_container_width=True)

stats = st.session_state.det_stats

if det_state == "finished":
    st.success(f"Processing complete: {stats['processed']:,} frames analysed.")
elif det_state == "stopped":
    st.warning(f"Processing stopped after {stats['processed']:,} analysed frames.")
elif det_state == "error":
    st.error(st.session_state.det_error)

progress_value = stats["progress"] if stats else 0.0
progress_bar = st.progress(progress_value, text=f"Progress: {progress_value * 100:.0f}%")

frame_ph = st.empty()
metric_cols = st.columns(6)
event_cols = st.columns(4)
ui = {
    "tracked": metric_cols[0].empty(),
    "total": metric_cols[1].empty(),
    "unique": metric_cols[2].empty(),
    "infer": metric_cols[3].empty(),
    "fps": metric_cols[4].empty(),
    "frames": metric_cols[5].empty(),
    "inzone": event_cols[0].empty(),
    "entries": event_cols[1].empty(),
    "loiter": event_cols[2].empty(),
    "vtime": event_cols[3].empty(),
    "summary": st.empty(),
    "zones": st.empty(),
    "stations": st.empty(),
    "alerts": st.empty(),
    "analytics": st.empty(),
    "activity": st.empty(),
    "table": st.empty(),
}

if det_state != "running":
    if stats and stats["last_frame"] is not None:
        frame_ph.image(stats["last_frame"], channels="RGB", output_format="JPEG", use_container_width=True)
    else:
        frame_ph.info("Press **Start tracking** to analyse the video.")
    render_live_stats(ui, stats or new_stats())

    engine = st.session_state.get("det_engine")
    if stats:
        now_s = stats["video_time_s"]
        station_monitor = st.session_state.get("det_stations")
        shift_now = station_monitor.schedule.at(now_s)[1] if station_monitor else None
        render_stations(
            ui["stations"], station_monitor, load_crews(st.session_state.camera_name, shift_now), now_s
        )
    run_ended = det_state in ("finished", "stopped", "error")
    render_event_panel(ui["alerts"], engine, allow_download=run_ended)
    render_zone_analytics(
        ui["analytics"], engine, stats["video_time_s"] if stats else 0.0, allow_download=run_ended
    )
    render_activity(
        ui["activity"],
        engine,
        st.session_state.get("det_monitor"),
        stats["video_time_s"] if stats else 0.0,
        run_ended=run_ended,
    )
    if stats and stats["db_error"]:
        st.warning(f"The results of this run were not fully saved: {stats['db_error']}")

    if stats and stats["processed"] > 0 and det_state in ("finished", "stopped", "error"):
        with st.expander("Run summary", expanded=True):
            if engine is not None:
                st.markdown("**Zones**")
                zone_summary = engine.zone_status(stats.get("video_time_s", 0.0))
                if zone_summary:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Zone": zone["name"],
                                    "Type": zone["zone_type"].capitalize(),
                                    "Entries": zone["entries"],
                                    "Exits": zone["exits"],
                                    "Loitering alerts": zone["loitering"],
                                    "Loiter limit (s)": f"{zone['threshold_s']:g}"
                                    if zone["raises_alerts"]
                                    else "—",
                                    "Still inside at end": ", ".join(f"#{pid}" for pid, _ in zone["occupants"])
                                    or "—",
                                }
                                for zone in zone_summary
                            ]
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
                    st.caption(
                        "'Still inside at end' lists people whose exit was not observed before the "
                        "video or processing ended."
                    )
                else:
                    st.write("No zones were configured for this run.")

            st.markdown("**Person track log**")
            if stats["id_log"]:
                log_rows = [
                    {
                        "Person ID": pid,
                        "First seen (frame)": entry["first"] + 1,
                        "Last seen (frame)": entry["last"] + 1,
                        "Frames tracked": entry["frames"],
                    }
                    for pid, entry in sorted(stats["id_log"].items())
                ]
                st.dataframe(pd.DataFrame(log_rows), hide_index=True, use_container_width=True)
            else:
                st.write("No tracked people in this run.")
            st.caption(
                "These are IDs assigned by the tracker, not a verified count of distinct people: "
                "if a person is lost for too long, or two people cross paths, a new ID may be "
                "created or IDs may swap. A person who left and came back may have a new ID."
            )

            st.markdown("**Detections by category**")
            summary_rows = [
                {"Category": label, "Detections": count}
                for label, count in sorted(stats["cumulative"].items(), key=lambda kv: -kv[1])
            ]
            if summary_rows:
                st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
            else:
                st.write("No objects of the supported classes were detected.")
            st.caption(
                "Counts are detections summed across the processed frames, not unique objects."
            )

else:
    # ----- Processing loop (state == "running") -----
    try:
        model = get_pose_model() if analyse_activity else get_model()
    except DetectorError as exc:
        st.session_state.det_state = "error"
        st.session_state.det_error = f"Could not load the YOLO model: {exc}"
        st.rerun()

    if not zones_ok:  # cannot normally happen: Start is disabled while zones have problems
        st.session_state.det_state = "error"
        st.session_state.det_error = "The zone configuration is invalid: " + "; ".join(zone_problems)
        st.rerun()

    try:
        zone_defs = [
            ZoneDef.from_settings(z["id"], z)
            for z in st.session_state.zones
        ]
        engine = EventEngine(
            zone_defs,
            transition_frames=config.TRANSITION_FRAMES,
            lost_timeout_s=config.LOST_TRACK_TIMEOUT_S,
            snapshot_dir=config.ALERT_DIR,
        )
    except ZoneConfigError as exc:
        st.session_state.det_state = "error"
        st.session_state.det_error = f"Invalid zone configuration: {exc}"
        st.rerun()
    st.session_state.det_engine = engine  # fresh engine: no state carried over from earlier runs
    monitor = ActivityMonitor() if analyse_activity else None
    stations = StationMonitor(engine, monitor, schedule)
    st.session_state.det_monitor = monitor
    st.session_state.det_stations = stations
    crews = load_crews(st.session_state.camera_name, schedule.at(0.0)[1])
    render_stations(ui["stations"], stations, crews, 0.0)
    render_event_panel(ui["alerts"], engine)
    render_zone_analytics(ui["analytics"], engine, 0.0)
    render_activity(ui["activity"], engine, monitor, 0.0)

    stats = st.session_state.det_stats
    total_frames = metadata["frame_count"]
    video_fps = metadata["fps"] or config.FALLBACK_FPS
    error_message = None

    run_id = None
    try:
        run_id = get_db().start_run(st.session_state.camera_name, uploaded.name, schedule.started_at)
    except sqlite3.Error as exc:
        stats["db_error"] = str(exc)  # analysis still works without the database

    def save_results(status: str) -> None:
        # Uses only local objects: it also runs while Streamlit is interrupting the script.
        if run_id is None:
            return
        try:
            get_db().save_run(
                run_id,
                status,
                stats["video_time_s"],
                engine.visits,
                engine.events,
                monitor.segments if monitor else None,
                stations.status(stats["video_time_s"]),
            )
            stats["db_error"] = ""
        except sqlite3.Error as exc:
            stats["db_error"] = str(exc)

    run_status = RUN_STOPPED  # kept when Streamlit interrupts the loop (Stop / Reset)
    start_time = last_analytics = last_save = time.perf_counter()
    frames = process_video(
        video_path, model, engine, video_fps, conf_threshold, imgsz, people_only, frame_step, monitor, stations
    )
    try:
        with closing(frames):
            for result in frames:
                now = time.perf_counter()
                display_rgb = to_display_rgb(result.annotated_bgr)
                record_frame(
                    stats,
                    result.detections,
                    result.infer_ms,
                    result.frame_idx,
                    total_frames,
                    now - start_time,
                    display_rgb,
                )
                stats["video_time_s"] = result.timestamp_s
                stats["zone_status"] = engine.zone_status(result.timestamp_s)
                stats["event_counts"] = engine.counts()
                stats["activities_now"] = monitor.current() if monitor else {}

                if now - last_save >= DB_SAVE_INTERVAL_S:
                    save_results(RUN_RUNNING)
                    last_save = now

                frame_ph.image(display_rgb, channels="RGB", output_format="JPEG", use_container_width=True)
                progress_bar.progress(
                    stats["progress"], text=f"Frame {result.frame_idx + 1:,} of {total_frames:,}"
                )
                render_live_stats(ui, stats)
                if result.new_events:
                    render_event_panel(ui["alerts"], engine)
                if now - last_analytics >= ANALYTICS_REFRESH_S:
                    render_stations(ui["stations"], stations, crews, result.timestamp_s)
                    render_zone_analytics(ui["analytics"], engine, result.timestamp_s)
                    render_activity(ui["activity"], engine, monitor, result.timestamp_s)
                    last_analytics = now
        run_status = RUN_FINISHED
    except (DetectorError, VideoProcessingError, ZoneConfigError, cv2.error) as exc:
        # DetectorError also covers TrackingError.
        error_message = str(exc)
        run_status = RUN_ERROR
    finally:
        engine.finalize(stats["video_time_s"])
        save_results(run_status)

    if error_message:
        st.session_state.det_state = "error"
        st.session_state.det_error = f"Processing failed: {error_message}"
    else:
        stats["progress"] = 1.0
        st.session_state.det_state = "finished"
    st.rerun()  # redraw with the final state so the buttons reset correctly