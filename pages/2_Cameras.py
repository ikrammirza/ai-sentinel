"""AI Sentinel: cameras. Add, test, edit or remove camera connections. Starting monitoring and the
live pictures are on the Monitoring page."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import cv2
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sentinel import config
from sentinel.vision.cameras import (
    Camera,
    CameraError,
    check_source,
    encrypt_password,
    grab_picture,
    split_credentials,
)
from sentinel.storage.database import Database
from sentinel.ui.theme import CUSTOM_CSS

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


st.caption("Start and stop monitoring, and see the live pictures, on the Monitoring page. Changes saved "
           "here reach a running camera within a few seconds.")

# ---------- Add or edit ----------
st.subheader("Add or edit a camera")
cameras = {camera.name: camera for camera in db.all_cameras()}
version = st.session_state.get("camera_version", 0)
choice = st.selectbox(
    "Camera",
    [NEW, *cameras],
    format_func=lambda n: n if n == NEW or cameras[n].source else f"{n} (uploads only)",
    key=f"camera_choice_{version}",
)
existing = cameras.get(choice)
key = f"{version}_{existing.camera_id if existing else 0}"

name = st.text_input("Name", value=existing.name if existing else "", key=f"name_{key}", placeholder="Machine hall 1")
uploads_only = st.checkbox(
    "Used only for uploaded videos (no live connection)",
    value=bool(existing and not existing.source),
    key=f"uploads_only_{key}",
    help="For recorded videos from this camera: its zones are drawn on the Zones page and used when you "
    "upload its videos. Saving this removes any saved address and password.",
)
if not uploads_only:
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
    enabled = st.checkbox(
        "Monitor this camera", value=existing.enabled if existing else True, key=f"enabled_{key}",
        help="Can also be switched on and off on the Monitoring page.",
    )
else:
    source = username = password = ""
    enabled = False


def entered_camera() -> Camera:
    """The camera as typed in. Raises CameraError when something is missing."""
    if uploads_only:
        return Camera(existing.camera_id if existing else 0, name.strip(), "", "", b"", False)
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


test_col, save_col, remove_col = st.columns(3)
if test_col.button("Test connection", width="stretch", disabled=uploads_only):
    try:
        with st.spinner("Connecting..."):
            frame = grab_picture(entered_camera())
        st.success(f"Connected. Picture size {frame.shape[1]} × {frame.shape[0]}.")
        if frame.shape[1] > config.LARGE_PICTURE_WIDTH:
            st.warning(config.SUB_STREAM_HINT)
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width=640)
    except CameraError as exc:
        st.error(str(exc))

if save_col.button("Save camera", type="primary", width="stretch"):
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
        st.error("Another camera already has this name. Choose another name.")
    except sqlite3.Error as exc:
        st.error(f"Could not save the camera: {exc}")
    else:
        notify("success", f"Saved {camera.name}. Draw its zones on the Zones page.")
        st.session_state.camera_version = version + 1
        st.rerun()

if remove_col.button(
    "Remove connection",
    width="stretch",
    disabled=existing is None or not existing.source,
    help="Forgets the address and password. The camera's zones and history are kept.",
):
    db.remove_connection(existing.camera_id)
    notify("success", f"Removed the connection of {existing.name}. Its zones and history are kept.")
    st.session_state.camera_version = version + 1
    st.rerun()
