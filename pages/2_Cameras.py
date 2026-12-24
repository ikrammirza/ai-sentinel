"""AI Sentinel: live cameras and the background service."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import config
from cameras import (
    OFFLINE,
    ONLINE,
    Camera,
    CameraError,
    check_source,
    encrypt_password,
    grab_picture,
    record_clip,
    split_credentials,
)
from database import Database
from ui_theme import CUSTOM_CSS

SERVICE_SILENT_S = 60.0  # without a sign of life for this long, the service is considered dead
NEW = "New camera"

st.set_page_config(page_title="AI Sentinel: Cameras", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Cameras")

db = Database(config.DB_PATH)

if st.session_state.get("camera_notice"):
    level, text = st.session_state.camera_notice
    getattr(st, level)(text)
    st.session_state.camera_notice = None


def notify(level: str, text: str) -> None:
    st.session_state.camera_notice = (level, text)


# ---------- Service ----------
def start_service() -> None:
    flags = 0
    if sys.platform == "win32":  # keeps running when the browser and this web app are closed
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        [sys.executable, str(BASE_DIR / "service.py")],
        cwd=BASE_DIR,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        age = db.service_age_s()
        if age is not None and age < 5:
            notify("success", "Monitoring started. It keeps running when you close the browser.")
            return
        time.sleep(0.5)
    notify("error", f"Monitoring did not start. Details are in {config.SERVICE_LOG}.")


def stop_service() -> None:
    db.request_service_stop()
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if db.service_age_s() is None:
            notify("success", "Monitoring stopped.")
            return
        time.sleep(0.5)
    notify("warning", "Monitoring has not confirmed the stop yet. Check again in a moment.")


@st.fragment(run_every=3)
def live_view() -> None:
    age = db.service_age_s()
    running = age is not None and age < SERVICE_SILENT_S
    state_col, button_col = st.columns([4, 1])
    if running:
        state_col.success("Monitoring is running.")
        if button_col.button("Stop monitoring", use_container_width=True):
            with st.spinner("Saving results and stopping..."):
                stop_service()
            st.rerun()
    else:
        state_col.info(
            "Monitoring is stopped."
            if age is None
            else "Monitoring ended unexpectedly. Results up to its last save are kept."
        )
        if button_col.button(
            "Start monitoring", type="primary", use_container_width=True, disabled=not db.load_cameras()
        ):
            with st.spinner("Starting..."):
                start_service()
            st.rerun()

    cameras = db.load_cameras()
    if not cameras:
        st.caption("No cameras yet. Add one below.")
        return
    statuses = db.load_status() if running else {}
    columns = st.columns(2)
    for index, camera in enumerate(cameras):
        with columns[index % 2].container(border=True):
            st.markdown(f"**{camera.name}**")
            status = statuses.get(camera.camera_id)
            if not camera.enabled:
                st.caption("Switched off.")
                continue
            if status is None:
                st.caption("Connecting..." if running else "Not monitored.")
                continue
            if status["state"] != ONLINE:
                (st.error if status["state"] == OFFLINE else st.info)(status["message"] or "Connecting...")
                continue
            picture = config.LIVE_DIR / f"{camera.camera_id}.jpg"
            try:
                st.image(picture.read_bytes(), use_container_width=True)
            except OSError:
                st.caption("The first picture is on its way.")
            st.caption(f"{status['people']} people · {status['fps']:.1f} pictures analysed per second")
            if status["message"]:
                st.warning(status["message"])
            if 0 < status["fps"] < config.LIVE_MIN_FPS:
                st.warning("Too slow to judge movement reliably. Use fewer cameras or a faster PC.")
            if status["stations"]:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Station": s["name"],
                                "Status": s["status"],
                                "Present": f"{s['present']} of {s['crew_size']}",
                                "Active": s["active"],
                                "Possibly idle": s["idle"],
                                "Can't tell": s["unclear"],
                            }
                            for s in status["stations"]
                        ]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )


live_view()
if not db.load_shifts():
    st.caption(
        "No shifts are set, so every hour counts as working time and empty stations raise alerts at night too. "
        "Add your shifts on the 'Workers and Shifts' page."
    )

# ---------- Add or edit ----------
st.divider()
st.subheader("Add or edit a camera")
cameras = {camera.name: camera for camera in db.load_cameras()}
version = st.session_state.get("camera_version", 0)
choice = st.selectbox("Camera", [NEW, *cameras], key=f"camera_choice_{version}")
existing = cameras.get(choice)
key = f"{version}_{existing.camera_id if existing else 0}"

name = st.text_input("Name", value=existing.name if existing else "", key=f"name_{key}", placeholder="Machine hall 1")
source = st.text_input(
    "Address",
    value=existing.source if existing else "",
    key=f"source_{key}",
    placeholder="rtsp://192.168.1.64:554/...",
    help="The camera's RTSP address. For a test you can also enter the full path of a video file, "
    "or 0 for a USB camera.",
)
with st.expander("What is my camera's address?"):
    st.markdown(
        "It is in the manual or the settings page of the camera or recorder, usually under *RTSP*. "
        "Common forms, where 192.168.1.64 stands for your recorder:\n"
        "- Hikvision: `rtsp://192.168.1.64:554/Streaming/Channels/102` (camera 1; camera 2 is `202`)\n"
        "- Dahua and CP Plus: `rtsp://192.168.1.64:554/cam/realmonitor?channel=1&subtype=1`\n\n"
        "Both examples use the smaller *sub stream*, which saves a lot of computing time."
    )
user_col, password_col = st.columns(2)
username = user_col.text_input("User name", value=existing.username if existing else "", key=f"user_{key}")
password = password_col.text_input(
    "Password",
    type="password",
    key=f"password_{key}",
    placeholder="Leave empty to keep the saved one" if existing and existing.password_encrypted else "",
    help="Encrypted by Windows and stored only on this PC. A separate view-only camera user is safest.",
)
enabled = st.checkbox("Monitor this camera", value=existing.enabled if existing else True, key=f"enabled_{key}")


def entered_camera() -> Camera:
    """The camera as typed in. Raises CameraError when something is missing."""
    address, url_user, url_password = split_credentials(source)
    check_source(address)
    new_password = password or url_password
    kept = existing.password_encrypted if existing and not new_password else b""
    if kept and address != existing.source:
        # Never send a saved password to a different device without the user typing it again.
        raise CameraError("The address changed. Enter the password again.")
    return Camera(
        existing.camera_id if existing else 0,
        name.strip(),
        address,
        username.strip() or url_user,
        encrypt_password(new_password) if new_password else kept,
        enabled,
    )


test_col, save_col, clip_col, remove_col = st.columns(4)
if test_col.button("Test connection", use_container_width=True):
    try:
        with st.spinner("Connecting..."):
            frame = grab_picture(entered_camera())
        st.success(f"Connected. Picture size {frame.shape[1]} × {frame.shape[0]}.")
        if frame.shape[1] > config.LARGE_PICTURE_WIDTH:
            st.warning(config.SUB_STREAM_HINT)
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width=640)
    except CameraError as exc:
        st.error(str(exc))

if save_col.button("Save camera", type="primary", use_container_width=True):
    taken = {n.lower() for n in cameras if existing is None or n != existing.name}
    try:
        camera = entered_camera()
        if not camera.name:
            raise CameraError("Give the camera a name.")
        if camera.name.lower() in taken:
            raise CameraError("Another camera already has this name.")
        db.save_camera(camera)
    except CameraError as exc:
        st.error(str(exc))
    except sqlite3.IntegrityError:
        st.error("This name is already used by a camera with saved zones. Choose another name.")
    except sqlite3.Error as exc:
        st.error(f"Could not save the camera: {exc}")
    else:
        notify("success", f"Saved {camera.name}. Record a clip next to draw its zones.")
        st.session_state.camera_version = version + 1
        st.rerun()

if clip_col.button(
    f"Record {config.CLIP_SECONDS:.0f} s clip",
    use_container_width=True,
    disabled=existing is None,
    help="Then open the main page, choose the clip, draw this camera's zones on it and save them.",
):
    try:
        with st.spinner("Recording..."):
            record_clip(existing, config.CLIP_DIR / f"{existing.camera_id}.mp4", config.CLIP_SECONDS)
        st.success("Clip recorded. Open the main page and choose it under 'Or use a clip from a camera'.")
    except (CameraError, OSError) as exc:
        st.error(str(exc))

if remove_col.button("Remove camera", use_container_width=True, disabled=existing is None):
    db.remove_connection(existing.camera_id)
    notify("success", f"Removed the connection of {existing.name}. Its zones and history are kept.")
    st.session_state.camera_version = version + 1
    st.rerun()
