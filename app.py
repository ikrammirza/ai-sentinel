"""AI Sentinel: Phase 4.1 Streamlit interface.

Video ingestion + YOLOv8n detection + ByteTrack tracking + restricted-zone event engine,
with a click-to-draw zone editor on the first-frame preview.
"""

from __future__ import annotations

import time
from pathlib import Path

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

import config
from detector import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    MODEL_NAME,
    DetectorError,
    draw_detections,
    load_model,
    summarize_detections,
)
from event_engine import (
    EVENT_ENTRY,
    EVENT_EXIT,
    EVENT_LOITERING,
    ZONE_COLOR_BGR,
    EventEngine,
    ZoneConfigError,
    draw_zone_overlay,
    format_timestamp,
    parse_polygon_text,
    polygon_to_pixels,
    polygon_to_text,
)
from tracker import reset_tracking, track_objects
from video_processor import (
    SUPPORTED_EXTENSIONS,
    VideoProcessingError,
    extract_first_frame,
    get_video_metadata,
    save_uploaded_video,
    validate_video,
)

BASE_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BASE_DIR / "videos"
OUTPUTS_DIR = BASE_DIR / "outputs"
VIDEOS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
config.ALERT_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_MAX_WIDTH = 960  # annotated frames are downscaled to this width for the browser
ZONE_CANVAS_WIDTH = 640  # width (px) of the clickable zone editor image

st.set_page_config(page_title="AI Sentinel", page_icon="🛡️", layout="wide")

CUSTOM_CSS = """
<style>
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #0a1128; }
[data-testid="stSidebar"] { background-color: #0d1633; }
html, body, [class*="css"], .stMarkdown, p, label, span { color: #dbe4ff; }
h1, h2, h3, h4 { color: #ffffff !important; }
[data-testid="stMetric"] {
    background: #121c3d; border: 1px solid #22305f;
    border-radius: 10px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #8fa3d6 !important; }
[data-testid="stMetricValue"] { color: #ffffff; }
[data-testid="stFileUploader"] section { background: #121c3d; border: 1px dashed #3a4d8f; }
.stButton > button, .stDownloadButton > button {
    background: #121c3d; color: #ffffff; border: 1px solid #3a4d8f; border-radius: 8px;
}
.stButton > button p, .stDownloadButton > button p { color: inherit !important; }
.stButton > button:hover:not(:disabled) { border-color: #5bc0ff; color: #5bc0ff; }
.stButton > button:disabled { opacity: 0.4; }
.stButton > button[kind="primary"] { background: #1f6feb; border-color: #1f6feb; }
.sentinel-subtitle { color: #8fa3d6; margin-top: -10px; }
.status-pill {
    display: inline-block; padding: 6px 16px; border-radius: 999px;
    font-weight: 600; font-size: 0.85rem; border: 1px solid;
}
.status-standby    { color: #ffc857; border-color: #ffc857; background: rgba(255,200,87,0.10); }
.status-ready      { color: #3ddc97; border-color: #3ddc97; background: rgba(61,220,151,0.10); }
.status-processing { color: #5bc0ff; border-color: #5bc0ff; background: rgba(91,192,255,0.10); }
.status-error      { color: #ff5c7a; border-color: #ff5c7a; background: rgba(255,92,122,0.10); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

STATUS_LABELS = {
    "standby": "● STANDBY: no video loaded",
    "ready": "● VIDEO READY: analysis idle",
    "processing": "● ANALYSING: YOLOv8n + ByteTrack + zone events on CPU",
    "error": "● ERROR: video rejected",
}

EVENT_ICONS = {EVENT_ENTRY: "🚨", EVENT_LOITERING: "⏱️", EVENT_EXIT: "🚪"}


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
        "occupants": [],  # [(track_id, seconds inside)]
        "event_counts": {},
    }


def reset_detection() -> None:
    st.session_state.det_state = "idle"  # idle | running | stopped | finished | error
    st.session_state.det_stats = None
    st.session_state.det_error = ""
    st.session_state.det_engine = None  # event-engine state is discarded with the run


def start_detection() -> None:
    st.session_state.det_stats = new_stats()
    st.session_state.det_error = ""
    st.session_state.det_engine = None  # a fresh engine is created when the run starts
    st.session_state.det_state = "running"


def stop_detection() -> None:
    if st.session_state.det_state == "running":
        st.session_state.det_state = "stopped"


if "det_state" not in st.session_state:
    reset_detection()
    st.session_state.det_video = None


# ---------- Zone editor state ----------
# zone_points (normalized (x, y) tuples) is the single source of truth for the polygon being
# drawn. The sidebar text box mirrors it, and typing valid text in the box updates it.
def zone_undo() -> None:
    points = st.session_state.zone_points
    st.session_state.zone_points = points[:-1]
    st.session_state.zone_polygon_text = polygon_to_text(st.session_state.zone_points)


def zone_clear() -> None:
    st.session_state.zone_points = []
    st.session_state.zone_polygon_text = ""


def zone_use_default() -> None:
    st.session_state.zone_points = [tuple(p) for p in config.ZONE_POLYGON_NORMALIZED]
    st.session_state.zone_polygon_text = polygon_to_text(st.session_state.zone_points)


if "zone_points" not in st.session_state:
    st.session_state.zone_points = [tuple(p) for p in config.ZONE_POLYGON_NORMALIZED]
    st.session_state.zone_polygon_text = polygon_to_text(st.session_state.zone_points)
    st.session_state.zone_last_click = None


@st.cache_resource(show_spinner="Loading YOLOv8n (the first run downloads the weights)...")
def get_model():
    """Load YOLO once per server process; never called inside the frame loop's body."""
    return load_model(MODEL_NAME)


def to_display_rgb(frame_bgr):
    """Downscale for the browser (if needed) and convert BGR -> RGB."""
    height, width = frame_bgr.shape[:2]
    if width > DISPLAY_MAX_WIDTH:
        scale = DISPLAY_MAX_WIDTH / width
        frame_bgr = cv2.resize(
            frame_bgr, (DISPLAY_MAX_WIDTH, int(height * scale)), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def draw_zone_editor(frame_bgr, points_norm, zone_name: str):
    """Draw the zone being edited: filled polygon (3+ points) or an open line, plus numbered corners."""
    if not points_norm:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    pixels = polygon_to_pixels(points_norm, width, height)

    if len(pixels) >= 3:
        draw_zone_overlay(frame_bgr, pixels, zone_name)
    elif len(pixels) == 2:
        cv2.polylines(frame_bgr, [pixels.reshape(-1, 1, 2)], False, ZONE_COLOR_BGR, 2, cv2.LINE_AA)

    for number, (x, y) in enumerate(pixels, start=1):
        center = (int(x), int(y))
        cv2.circle(frame_bgr, center, 6, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame_bgr, center, 6, ZONE_COLOR_BGR, 2, cv2.LINE_AA)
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


def render_live_stats(ui: dict, stats: dict) -> None:
    occupants = stats.get("occupants", [])
    event_counts = stats.get("event_counts", {})

    ui["tracked"].metric("Tracked people", stats["tracked_now"])
    ui["total"].metric("Total detections", stats["total_now"])
    ui["unique"].metric("Unique IDs seen", len(stats["unique_ids"]))
    ui["infer"].metric("Inference time", f"{stats['infer_ms']:.0f} ms")
    ui["fps"].metric("Processing FPS", f"{stats['fps']:.1f}")
    ui["frames"].metric("Processed frames", f"{stats['processed']:,}")

    ui["inzone"].metric("In restricted zone", len(occupants))
    ui["entries"].metric("Zone entries", event_counts.get(EVENT_ENTRY, 0))
    ui["loiter"].metric("Loitering alerts", event_counts.get(EVENT_LOITERING, 0))
    ui["vtime"].metric("Video time", format_timestamp(stats.get("video_time_s", 0.0)))

    avg_ms = stats["infer_total_ms"] / stats["processed"] if stats["processed"] else 0.0
    active = ", ".join(f"#{pid}" for pid in stats["active_ids"]) or "none"
    inside = ", ".join(f"#{pid} ({secs:.1f} s)" for pid, secs in occupants) or "nobody"
    if stats["by_category_now"]:
        categories = " · ".join(
            f"{label} ×{count}" for label, count in sorted(stats["by_category_now"].items())
        )
    else:
        categories = "none"
    ui["summary"].markdown(
        f"**Active person IDs:** {active}  \n"
        f"**Inside restricted zone:** {inside}  \n"
        f"**Categories in frame:** {categories}  \n"
        f"**Average inference + tracking:** {avg_ms:.0f} ms · "
        f"**Peak tracked people in a frame:** {stats['peak_tracked']}"
    )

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


def render_event_panel(container, engine, allow_download: bool = False) -> None:
    """Show the latest alerts (with snapshots) and the full event history."""
    with container.container():
        st.markdown("#### Security alerts & zone history")
        if engine is None or not engine.events:
            st.caption(
                "No security events yet. Events appear here when a tracked person enters "
                "the restricted zone."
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
                    f"Track ID **{event.track_id}** · video time **{event.timestamp_label}**"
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
    people_only = st.checkbox(
        "Track people only",
        value=False,
        disabled=is_running,
        help="Off: all 9 supported classes are detected, and IDs are shown for people. "
        "On: only people are detected and tracked (faster, and person IDs are never skipped "
        "because of vehicles or bags).",
    )

    st.divider()
    st.header("Restricted Zone")
    zone_name = st.text_input(
        "Zone name",
        value=config.ZONE_NAME,
        disabled=is_running,
        help="Use plain English letters and digits: OpenCV cannot draw other scripts on the video.",
    )
    loiter_threshold_s = st.number_input(
        "Loitering threshold (seconds)",
        min_value=1.0,
        max_value=3600.0,
        value=float(config.LOITERING_THRESHOLD_S),
        step=1.0,
        disabled=is_running,
        help="Continuous video time inside the zone before one LOITERING alert is raised.",
    )

    # Keep the text box in sync with the clicked corners. This must happen BEFORE the
    # text_area below is created (Streamlit forbids changing a widget's value afterwards).
    if st.session_state.pop("zone_text_dirty", False) or "zone_polygon_text" not in st.session_state:
        st.session_state.zone_polygon_text = polygon_to_text(st.session_state.zone_points)

    polygon_text = st.text_area(
        "Zone polygon (normalized x, y per line)",
        key="zone_polygon_text",
        height=150,
        disabled=is_running,
        help="Click corners on the 'Restricted Zone Preview' image, or type them here: one corner "
        "per line as 'x, y' with values from 0 to 1. x: 0 = left edge, 1 = right edge. "
        "y: 0 = TOP edge, 1 = BOTTOM edge. At least 3 points, in order around the shape, "
        "edges must not cross. Press Ctrl+Enter (or click outside the box) to apply.",
    )
    try:
        zone_polygon = parse_polygon_text(polygon_text)
        zone_valid = True
        st.session_state.zone_points = list(zone_polygon)  # typed edits update the click editor
    except ZoneConfigError as exc:
        zone_polygon = None
        zone_valid = False
        st.error(f"Zone polygon: {exc}")

    st.caption(
        "Settings are locked while processing. Press Stop to change them.\n\n"
        f"Model: {MODEL_NAME} (COCO, CPU) · Tracker: ByteTrack"
    )

# ---------- Restricted zone editor / preview ----------
st.divider()
st.subheader("Restricted Zone Preview")
zone_left, zone_right = st.columns([2, 1])

frame_h, frame_w = first_frame.shape[:2]
canvas_w = min(ZONE_CANVAS_WIDTH, frame_w)
canvas_h = max(1, round(frame_h * canvas_w / frame_w))
canvas_bgr = cv2.cvtColor(
    cv2.resize(first_frame, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR
)
draw_zone_editor(canvas_bgr, st.session_state.zone_points, zone_name.strip() or "Restricted Zone")
canvas_image = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
points_count = len(st.session_state.zone_points)

with zone_left:
    if HAS_CLICK_CANVAS and not is_running:
        click = streamlit_image_coordinates(canvas_image, width=canvas_w, key="zone_canvas")
        st.caption(
            f"{points_count} corner(s) placed. Click the image to add corner {points_count + 1}. "
            "Place corners in order around the shape (at least 3)."
        )

        # The component keeps returning its last click on later reruns, so each click is
        # identified by its time stamp and position and is only added once.
        if click is not None:
            click_id = (click.get("unix_time"), click.get("x"), click.get("y"))
            if click_id != st.session_state.zone_last_click:
                st.session_state.zone_last_click = click_id
                shown_w = click.get("width") or canvas_w
                shown_h = click.get("height") or canvas_h
                norm_x = min(max(click["x"] / max(shown_w - 1, 1), 0.0), 1.0)
                norm_y = min(max(click["y"] / max(shown_h - 1, 1), 0.0), 1.0)
                st.session_state.zone_points = [
                    *st.session_state.zone_points,
                    (round(norm_x, 3), round(norm_y, 3)),
                ]
                st.session_state.zone_text_dirty = True
                st.rerun()  # redraw the polygon and refresh the sidebar text box
    else:
        st.image(canvas_image, use_container_width=True)
        if not HAS_CLICK_CANVAS:
            st.info(
                "Click-to-draw needs the 'streamlit-image-coordinates' package "
                "(pip install streamlit-image-coordinates). You can still edit the polygon "
                "as text in the sidebar."
            )
        else:
            st.caption("The zone editor is locked while processing. Press Stop to edit it.")

    if not zone_valid:
        st.warning("The zone is not valid yet. Add at least 3 corners (details are in the sidebar).")

with zone_right:
    st.markdown("**Draw the restricted zone**")
    st.caption(
        "Click corners on the image, in order around the shape. Use the buttons to fix mistakes, "
        "or fine-tune the numbers in the sidebar. A person is 'inside' when the bottom-center of "
        "their box is inside the polygon."
    )
    st.button(
        "↩ Undo last point",
        on_click=zone_undo,
        disabled=is_running or points_count == 0,
        use_container_width=True,
    )
    st.button(
        "✖ Clear all points",
        on_click=zone_clear,
        disabled=is_running or points_count == 0,
        use_container_width=True,
    )
    st.button(
        "⟲ Reset to default zone",
        on_click=zone_use_default,
        disabled=is_running,
        use_container_width=True,
    )
    st.markdown(
        "**Events raised for people inside this zone**\n"
        "- `RESTRICTED_AREA_ENTRY`: once per visit\n"
        "- `RESTRICTED_AREA_EXIT`: when the visit ends\n"
        "- `LOITERING`: once per visit, after the threshold"
    )
    if zone_valid:
        zone_px = polygon_to_pixels(zone_polygon, frame_w, frame_h)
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
    disabled=is_running or not zone_valid,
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
    "alerts": st.empty(),
    "table": st.empty(),
}

if det_state != "running":
    if stats and stats["last_frame"] is not None:
        frame_ph.image(stats["last_frame"], channels="RGB", output_format="JPEG", use_container_width=True)
    else:
        frame_ph.info("Press **Start tracking** to analyse the video.")
    render_live_stats(ui, stats or new_stats())

    engine = st.session_state.get("det_engine")
    render_event_panel(
        ui["alerts"], engine, allow_download=det_state in ("finished", "stopped", "error")
    )

    if stats and stats["processed"] > 0 and det_state in ("finished", "stopped", "error"):
        with st.expander("Run summary", expanded=True):
            if engine is not None:
                st.markdown("**Restricted zone**")
                counts = engine.counts()
                st.write(
                    f"Zone '{engine.zone_name}': {counts[EVENT_ENTRY]} entries, "
                    f"{counts[EVENT_EXIT]} exits, {counts[EVENT_LOITERING]} loitering alerts."
                )
                still_inside = engine.occupants(stats.get("video_time_s", 0.0))
                if still_inside:
                    st.write(
                        "Still inside when processing ended (no exit was observed): "
                        + ", ".join(f"#{pid}" for pid, _ in still_inside)
                    )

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
        model = get_model()
    except DetectorError as exc:
        st.session_state.det_state = "error"
        st.session_state.det_error = f"Could not load the YOLO model: {exc}"
        st.rerun()

    if not zone_valid:  # cannot normally happen: Start is disabled for an invalid zone
        st.session_state.det_state = "error"
        st.session_state.det_error = "The restricted zone polygon is invalid."
        st.rerun()

    reset_tracking(model)  # every run starts with a clean tracker (IDs restart at 1)

    try:
        engine = EventEngine(
            zone_name=zone_name,
            polygon_norm=zone_polygon,
            loiter_threshold_s=loiter_threshold_s,
            transition_frames=config.TRANSITION_FRAMES,
            lost_timeout_s=config.LOST_TRACK_TIMEOUT_S,
            snapshot_dir=config.ALERT_DIR,
        )
    except ZoneConfigError as exc:
        st.session_state.det_state = "error"
        st.session_state.det_error = f"Invalid zone configuration: {exc}"
        st.rerun()
    st.session_state.det_engine = engine  # fresh engine: no state carried over from earlier runs
    render_event_panel(ui["alerts"], engine)

    stats = st.session_state.det_stats
    total_frames = metadata["frame_count"]
    video_fps = metadata["fps"] or config.FALLBACK_FPS
    error_message = None

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError("Could not open the video for processing.")

        frame_idx = 0
        start_time = time.perf_counter()
        while True:
            if not cap.grab():  # end of video or read failure
                break

            if frame_idx % frame_step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    t0 = time.perf_counter()
                    detections = track_objects(model, frame, conf_threshold, imgsz, people_only)
                    infer_ms = (time.perf_counter() - t0) * 1000.0

                    annotated = draw_detections(frame, detections)
                    engine.draw_zone(annotated)

                    # Event timing uses VIDEO time (frame index / fps), not processing time.
                    timestamp_s = frame_idx / video_fps
                    new_events = engine.update(detections, timestamp_s, annotated)

                    display_rgb = to_display_rgb(annotated)
                    record_frame(
                        stats,
                        detections,
                        infer_ms,
                        frame_idx,
                        total_frames,
                        time.perf_counter() - start_time,
                        display_rgb,
                    )
                    stats["video_time_s"] = timestamp_s
                    stats["occupants"] = engine.occupants(timestamp_s)
                    stats["event_counts"] = engine.counts()

                    frame_ph.image(display_rgb, channels="RGB", output_format="JPEG", use_container_width=True)
                    progress_bar.progress(
                        stats["progress"],
                        text=f"Frame {frame_idx + 1:,} of {total_frames:,}",
                    )
                    render_live_stats(ui, stats)
                    if new_events:
                        render_event_panel(ui["alerts"], engine)

            frame_idx += 1
    except (DetectorError, VideoProcessingError, ZoneConfigError, cv2.error) as exc:
        # DetectorError also covers TrackingError.
        error_message = str(exc)
    finally:
        cap.release()  # also runs when Streamlit interrupts the script (Stop / Reset)

    if error_message:
        st.session_state.det_state = "error"
        st.session_state.det_error = f"Processing failed: {error_message}"
    else:
        stats["progress"] = 1.0
        st.session_state.det_state = "finished"
    st.rerun()  # redraw with the final state so the buttons reset correctly