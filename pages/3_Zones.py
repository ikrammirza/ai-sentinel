"""AI Sentinel: zones. Draw each camera's zones on a background picture, set their work profile
and assign workers. Zones are saved one at a time and keep their id, so assignments survive edits.
A camera can have any number of zones; each has its own name, colour, profile, workers and (database
version 6) work regions: the machine panel, bench or keyboard where the hands or eyes are during work.
An uploaded video is analysed with the zones of the camera chosen for it."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

try:
    from streamlit_image_coordinates import streamlit_image_coordinates

    HAS_CLICK_CANVAS = True
except ImportError:  # optional: corners can still be typed in
    streamlit_image_coordinates = None
    HAS_CLICK_CANVAS = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config
from sentinel.storage.database import Database, WorkerError, Zone, ZoneError
from sentinel.storage.migrate import V3, V6
from sentinel.ui.theme import CUSTOM_CSS
from sentinel.ui.zone_editor import click_id, click_point, draw_region_editor, draw_zone_editor
from sentinel.vision.cameras import Camera, CameraError, grab_picture
from sentinel.zones.geometry import ZoneConfigError, parse_polygon_text, polygon_to_text

CANVAS_WIDTH = 640  # width (px) of the clickable picture
BACKGROUND_MAX_WIDTH = 1280  # stored background pictures are reduced to this width
NEW = 0  # zone selector value for "New zone"
DRAFT = "draft"  # editor id of the zone being edited

st.set_page_config(page_title="AI Sentinel: Zones", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Zones")

db = Database(config.DB_PATH)

if db.schema_version() < V3:  # zones by id and worker assignments
    st.warning(
        "This page needs the updated database layout. Stop the app and the camera service, then run "
        "this command in the project folder:"
    )
    st.code(f'python -m sentinel.storage.migrate "{config.DB_PATH}" --confirm-real', language="bash")
    st.caption("The command backs up the database first and keeps all workers, cameras, zones and history.")
    st.stop()

state = st.session_state
state.setdefault("zones_version", 0)  # changing widget keys reloads the editor after a change
state.setdefault("zones_selected", None)
state.setdefault("zones_last_click", None)
state.setdefault("zones_region_selected", None)
if state.get("zones_notice"):
    level, text = state.zones_notice
    getattr(st, level)(text)
    state.zones_notice = None
version = state.zones_version


def changed(level: str, message: str, select: int | None) -> None:
    """Show the message after a rerun that reloads everything from the database."""
    state.zones_notice = (level, message)
    state.zones_selected = select
    state.zones_version += 1
    st.rerun()


# ---------- background pictures ----------
def background_path(camera_id: int) -> Path:
    return config.BACKGROUND_DIR / f"camera_{camera_id}.jpg"


def load_background(camera_id: int) -> np.ndarray | None:
    path = background_path(camera_id)
    if not path.is_file():
        return None
    picture = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    return picture if picture is not None and picture.size else None


def save_background(camera_id: int, picture: np.ndarray) -> None:
    height, width = picture.shape[:2]
    if width > BACKGROUND_MAX_WIDTH:
        picture = cv2.resize(
            picture, (BACKGROUND_MAX_WIDTH, round(height * BACKGROUND_MAX_WIDTH / width)), interpolation=cv2.INTER_AREA
        )
    ok, encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("The picture could not be encoded.")
    config.BACKGROUND_DIR.mkdir(parents=True, exist_ok=True)
    background_path(camera_id).write_bytes(encoded.tobytes())


def picture_from_upload(name: str, data: bytes, second: float) -> np.ndarray:
    """A picture file as it is, or the frame of a video at the given second. Raises ValueError."""
    suffix = Path(name).suffix.lower()
    if suffix in (".jpg", ".jpeg", ".png"):
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if picture is None or not picture.size:
            raise ValueError("This picture could not be read.")
        return picture
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("This video could not be opened.")
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
        finally:
            capture.release()
    if not ok or frame is None or not frame.size:
        raise ValueError("No picture at that time. The video may be shorter; try an earlier second.")
    return frame


# ---------- camera ----------
cameras = db.all_cameras()
if not cameras:
    st.info("Add a camera on the **Cameras** page first. A camera used only for uploaded videos needs no address.")
    st.stop()

by_camera = {c.camera_id: c for c in cameras}
camera_ids = list(by_camera)
if state.get("zones_camera") not in camera_ids:
    state.zones_camera = camera_ids[0]
camera_id = st.selectbox(
    "Camera",
    camera_ids,
    format_func=lambda i: by_camera[i].name + ("" if by_camera[i].source else " (uploads only)"),
    key="zones_camera",
)
camera: Camera = by_camera[camera_id]
st.caption("Zones are saved per camera. Live monitoring picks up saved changes within a few seconds.")

background = load_background(camera.camera_id)
with st.expander("Background picture", expanded=background is None):
    st.caption("Draw the zones on a picture of this camera's view. It is kept until you replace it.")
    if camera.source:
        if st.button("Take a picture from the camera", key=f"zones_grab_{camera.camera_id}"):
            try:
                with st.spinner("Connecting..."):
                    save_background(camera.camera_id, grab_picture(camera))
            except (CameraError, OSError) as exc:
                st.error(str(exc))
            else:
                changed("success", f"Took a new background picture for {camera.name}.", state.zones_selected)
    upload = st.file_uploader(
        "Or use a video or a picture from this camera",
        type=["mp4", "avi", "mov", "jpg", "jpeg", "png"],
        key=f"zones_upload_{camera.camera_id}_{version}",
    )
    if upload is not None:
        is_video = Path(upload.name).suffix.lower() in (".mp4", ".avi", ".mov")
        second = (
            st.number_input("Take the picture at second", min_value=0.0, value=0.0, step=1.0, key=f"zones_second_{version}")
            if is_video
            else 0.0
        )
        if st.button("Use this picture", type="primary", key=f"zones_use_{version}"):
            try:
                save_background(camera.camera_id, picture_from_upload(upload.name, upload.getvalue(), second))
            except (ValueError, OSError) as exc:
                st.error(str(exc))
            else:
                changed("success", f"Saved the background picture for {camera.name}.", state.zones_selected)

if background is None:
    st.info("No background picture yet: zones are drawn on a blank area until you add one above.")
    background = np.full((360, 640, 3), 48, np.uint8)

# ---------- zones and the zone being edited ----------
try:
    zones: list[Zone] = db.list_zones(camera.camera_id)
    workers = db.list_workers(include_archived=True)
except sqlite3.Error as exc:
    st.error(f"Could not read the zones: {exc}")
    st.stop()
by_zone = {z.id: z for z in zones}
worker_by_id = {w.id: w for w in workers}

choices = [*by_zone, NEW]


def next_name() -> str:
    taken = {z.name.lower() for z in zones}
    number = len(zones) + 1
    while f"zone {number}" in taken:
        number += 1
    return f"Zone {number}"


def next_color() -> str:
    used = {z.color.lower() for z in zones}
    return next((c for c in config.ZONE_PALETTE_HEX if c.lower() not in used), config.ZONE_PALETTE_HEX[0])


def set_points(points: list) -> None:
    state.zones_points = points
    state.zones_points_rev += 1


def set_region_points(points: list) -> None:
    state.zones_region_points = points
    state.zones_region_rev += 1


has_regions = db.schema_version() >= V6
camera_regions = db.camera_work_regions(camera.camera_id) if has_regions else []
zone_color = {z.id: z.color for z in zones}


left, right = st.columns([2, 1], gap="large")  # the settings (right) are built first

with right:
    st.subheader("Zone")
    selected = st.selectbox(
        "Zone to edit",
        choices,
        index=choices.index(state.zones_selected) if state.zones_selected in choices else 0,
        format_func=lambda i: "➕ New zone" if i == NEW else by_zone[i].name,
        key=f"zones_pick_{camera.camera_id}_{version}",  # a new key after each change applies `index`
    )
    state.zones_selected = selected
    # The draft holds the corners of the zone being edited; it is rebuilt when another zone is
    # chosen or after a change. The other fields are ordinary widgets.
    draft_key = (camera.camera_id, selected, version)
    if state.get("zones_draft_key") != draft_key:
        state.zones_draft_key = draft_key
        state.zones_points = list(by_zone[selected].points) if selected in by_zone else []
        state.zones_points_rev = 0
    key = f"{camera.camera_id}_{selected}_{version}"
    editing = by_zone.get(selected)

    name = st.text_input(
        "Name",
        value=editing.name if editing else next_name(),
        max_chars=config.ZONE_NAME_MAX,
        key=f"zones_name_{key}",
        help="Unique on this camera. Use plain English letters and digits: other scripts cannot be drawn on the video.",
    )
    color = st.color_picker("Colour", value=editing.color if editing else next_color(), key=f"zones_color_{key}")
    profiles = list(config.WORK_PROFILES)
    profile = st.selectbox(
        "Work profile",
        profiles,
        index=profiles.index(editing.work_profile if editing else config.DEFAULT_WORK_PROFILE),
        format_func=config.WORK_PROFILES.get,
        key=f"zones_profile_{key}",
        help="Hands-on: work done with the hands. Machine tending: long hands-off periods while a machine runs. "
        "Used by the work engagement rules.",
    )
    assigned = list(editing.worker_ids) if editing else []
    options = [w.id for w in workers if w.active or w.id in assigned]
    chosen = st.multiselect(
        "Assigned workers",
        options,
        default=[i for i in assigned if i in options],
        format_func=lambda i: f"{worker_by_id[i].name} ({worker_by_id[i].code})"
        + ("" if worker_by_id[i].active else " · archived"),
        key=f"zones_workers_{key}",
        help="Workers who belong to this zone. Archived workers cannot be added; restore them on the Workers page.",
        placeholder="No workers assigned" if options else "Add workers on the Workers page first",
    )

    points = state.zones_points
    undo_col, clear_col = st.columns(2)
    if undo_col.button("↩ Undo last corner", disabled=not points, width="stretch", key=f"zones_undo_{key}"):
        set_points(points[:-1])
        st.rerun()
    if clear_col.button("✖ Clear corners", disabled=not points, width="stretch", key=f"zones_clear_{key}"):
        set_points([])
        st.rerun()

    with st.expander("Corners as numbers (advanced)"):
        typed = st.text_area(
            "One corner per line as x, y (0 to 1; y = 0 is the top)",
            value=polygon_to_text(points),
            key=f"zones_text_{key}_{state.zones_points_rev}",
            height=140,
        )
        if st.button("Use these corners", key=f"zones_text_use_{key}"):
            try:
                set_points(list(parse_polygon_text(typed)))
            except ZoneConfigError as exc:
                st.error(str(exc))
            else:
                st.rerun()

    if st.button("Save zone", type="primary", width="stretch", key=f"zones_save_{key}"):
        try:
            saved_id = db.save_zone(camera.camera_id, editing.id if editing else None, name, points, color, profile)
        except ZoneError as exc:
            st.error(str(exc))
        except sqlite3.Error as exc:
            st.error(f"Could not save the zone: {exc}. Try again in a moment.")
        else:
            try:
                db.set_zone_workers(saved_id, chosen)
            except (ZoneError, WorkerError, sqlite3.Error) as exc:
                changed("warning", f"Saved the zone, but not its assigned workers: {exc}", saved_id)
            changed("success", f"Saved zone {' '.join(name.split())}.", saved_id)

    if editing:
        with st.expander("Delete this zone"):
            count = len(editing.worker_ids)
            region_count = sum(1 for r in camera_regions if r.zone_id == editing.id)
            extras = [f"its {count} worker assignment(s)"] if count else []
            extras += [f"its {region_count} work region(s)"] if region_count else []
            st.warning(
                f"Deleting removes the zone **{editing.name}**"
                + (f" and {' and '.join(extras)}" if extras else "")
                + ". It cannot be undone. Past visits and events keep the zone name they recorded."
            )
            sure = st.checkbox(f"Yes, delete {editing.name}", key=f"zones_confirm_{key}")
            if st.button("Delete zone", disabled=not sure, key=f"zones_delete_{key}"):
                try:
                    db.delete_zone(editing.id)
                except (ZoneError, sqlite3.Error) as exc:
                    st.error(str(exc))
                else:
                    changed("success", f"Deleted zone {editing.name}.", None)

    # ---------- work regions of this zone ----------
    st.divider()
    st.subheader("Work regions")
    st.caption(
        "Optional. From database version 7 the system finds machines, tools, benches, computers and other objects "
        "by itself (list: sentinel/objects/objects.txt) and records who interacts with them. Draw a work region "
        "only for something the detector does not find, such as a flat machine panel."
    )
    drawing_region = False
    region_points: list = []
    region_name = ""
    selected_region = NEW
    if not has_regions:
        st.info("Work regions need the database update to version 6. Stop the app and monitoring, then run: "
                f'python -m sentinel.storage.migrate "{config.DB_PATH}" --confirm-real')
    elif editing is None:
        st.caption("Save the zone first. Then mark where its work happens: the machine panel, the bench, the keyboard.")
    else:
        st.caption(
            "Draw where the hands or the eyes are when someone works in this zone. Unlike the zone (the floor, "
            "judged by the feet), a work region is drawn on the panel, bench top or keyboard itself, so it may "
            "lie outside the zone. Behaviour analysis uses them for 'hands at work area' and 'facing work area'."
        )
        regions_here = [r for r in camera_regions if r.zone_id == editing.id]
        by_region = {r.id: r for r in regions_here}
        region_choices = [*by_region, NEW]
        selected_region = st.selectbox(
            "Work region to edit",
            region_choices,
            index=region_choices.index(state.zones_region_selected) if state.zones_region_selected in region_choices else 0,
            format_func=lambda i: "➕ New work region" if i == NEW
            else f"{by_region[i].name} ({config.WORK_REGION_KINDS.get(by_region[i].kind, by_region[i].kind)})",
            key=f"zones_region_pick_{key}",
        )
        state.zones_region_selected = selected_region
        region_draft_key = (editing.id, selected_region, version)
        if state.get("zones_region_draft_key") != region_draft_key:
            state.zones_region_draft_key = region_draft_key
            state.zones_region_points = list(by_region[selected_region].points) if selected_region in by_region else []
            state.zones_region_rev = 0
        region = by_region.get(selected_region)
        rkey = f"{key}_{selected_region}"
        taken = {r.name.lower() for r in regions_here}
        default_name = next(f"Region {n}" for n in range(len(regions_here) + 1, len(regions_here) + 100)
                            if f"region {n}" not in taken)
        region_name = st.text_input("Region name", value=region.name if region else default_name,
                                    max_chars=config.WORK_REGION_NAME_MAX, key=f"zones_region_name_{rkey}",
                                    help="Unique within this zone, for example 'Control panel' or 'Packing table'.")
        kinds = list(config.WORK_REGION_KINDS)
        region_kind = st.selectbox(
            "Kind", kinds, index=kinds.index(region.kind if region and region.kind in kinds else config.DEFAULT_WORK_REGION_KIND),
            format_func=config.WORK_REGION_KINDS.get, key=f"zones_region_kind_{rkey}",
        )
        drawing_region = st.toggle(
            "Clicks on the picture draw this work region", value=region is None, key=f"zones_region_draw_{rkey}",
            help="Off: clicks add corners to the zone itself.",
        )
        region_points = state.zones_region_points
        r_undo, r_clear = st.columns(2)
        if r_undo.button("↩ Undo region corner", disabled=not region_points, width="stretch", key=f"zones_region_undo_{rkey}"):
            set_region_points(region_points[:-1])
            st.rerun()
        if r_clear.button("✖ Clear region corners", disabled=not region_points, width="stretch", key=f"zones_region_clear_{rkey}"):
            set_region_points([])
            st.rerun()
        with st.expander("Region corners as numbers (advanced)"):
            typed_region = st.text_area(
                "One corner per line as x, y (0 to 1; y = 0 is the top)",
                value=polygon_to_text(region_points), key=f"zones_region_text_{rkey}_{state.zones_region_rev}", height=120,
            )
            if st.button("Use these region corners", key=f"zones_region_text_use_{rkey}"):
                try:
                    set_region_points(list(parse_polygon_text(typed_region)))
                except ZoneConfigError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        if st.button("Save work region", type="primary", width="stretch", key=f"zones_region_save_{rkey}"):
            try:
                saved_region = db.save_work_region(editing.id, region.id if region else None, region_name,
                                                   region_kind, region_points)
            except ZoneError as exc:
                st.error(str(exc))
            except sqlite3.Error as exc:
                st.error(f"Could not save the work region: {exc}. Try again in a moment.")
            else:
                state.zones_region_selected = saved_region
                changed("success", f"Saved work region {' '.join(region_name.split())} in {editing.name}.", editing.id)
        if region:
            with st.expander("Delete this work region"):
                sure_region = st.checkbox(f"Yes, delete {region.name}", key=f"zones_region_confirm_{rkey}")
                if st.button("Delete work region", disabled=not sure_region, key=f"zones_region_delete_{rkey}"):
                    try:
                        db.delete_work_region(region.id)
                    except (ZoneError, sqlite3.Error) as exc:
                        st.error(str(exc))
                    else:
                        state.zones_region_selected = None
                        changed("success", f"Deleted work region {region.name}.", editing.id)

with left:
    height, width = background.shape[:2]
    canvas_w = min(CANVAS_WIDTH, width)
    canvas_h = max(1, round(height * canvas_w / width))
    canvas = cv2.resize(background, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)
    shown = [
        {"id": z.id, "name": z.name, "color": z.color, "points": z.points} for z in zones if z.id != selected
    ]
    shown.append({"id": DRAFT, "name": name, "color": color, "points": points})
    draw_zone_editor(canvas, shown, None if drawing_region else DRAFT)
    region_shown = [  # the saved regions of every zone; the one being edited is shown as its draft
        {"id": r.id, "name": r.name, "color": zone_color.get(r.zone_id, "#FFFFFF"), "points": r.points}
        for r in camera_regions if r.id != selected_region
    ]
    if editing is not None and has_regions:
        region_shown.append({"id": DRAFT, "name": region_name, "color": color, "points": region_points})
    draw_region_editor(canvas, region_shown, DRAFT, show_corners=drawing_region)
    picture = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    if HAS_CLICK_CANVAS:
        click = streamlit_image_coordinates(picture, width=canvas_w, key=f"zones_canvas_{camera.camera_id}")
        if drawing_region:
            st.caption(
                f"Drawing work region **{region_name.strip() or 'Unnamed region'}** of {name.strip()}: "
                f"{len(region_points)} corner(s). Click to add corner {len(region_points) + 1} (at least 3), "
                "then press **Save work region**."
            )
        else:
            st.caption(
                f"Editing **{name.strip() or 'Unnamed zone'}**: {len(points)} corner(s). Click the picture to add "
                f"corner {len(points) + 1}, in order around the shape (at least 3). Then press **Save zone**."
            )
        if click is not None and click_id(click) != state.zones_last_click:
            state.zones_last_click = click_id(click)
            if drawing_region:
                set_region_points([*region_points, click_point(click, canvas_w, canvas_h)])
            else:
                set_points([*points, click_point(click, canvas_w, canvas_h)])
            st.rerun()
    else:
        st.image(picture)
        st.info(
            "Click-to-draw needs the 'streamlit-image-coordinates' package. You can type the corners "
            "under 'Corners as numbers'."
        )
    st.caption(
        "A person is inside a zone when the bottom centre of their box is inside it. Zones may overlap; each "
        "counts its own visits. Work regions are the dashed outlines. Unsaved corners are lost when you choose "
        "another zone, work region or camera."
    )
