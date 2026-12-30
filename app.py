"""AI Sentinel: home page. An overview of the system, with links to the pages that do the work.

Start the app with:  streamlit run app.py
- Workers (pages/1_Workers.py): add, edit, archive and delete workers.
- Cameras (pages/2_Cameras.py): add, test, edit and remove camera connections.
- Zones (pages/3_Zones.py): draw each camera's zones and assign workers to them.
- Monitoring (pages/4_Monitoring.py): start live cameras, analyse uploaded videos, follow sessions.
- Ground truth (pages/5_Ground_Truth.py): label videos and score the behaviour cues against the labels.
All analysis runs in the background runner (python service.py), never in the browser.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sentinel import config
from sentinel.storage.database import SESSION_PAUSED, SESSION_QUEUED, SESSION_RUNNING, Database
from sentinel.storage.migrate import LATEST, V2, V3, V4
from sentinel.ui.theme import CUSTOM_CSS

st.set_page_config(page_title="AI Sentinel", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("🛡️ AI Sentinel")
st.caption("Factory worker monitoring: zones, presence, posture and behaviour cues from your cameras and recorded videos.")

try:
    db = Database(config.DB_PATH)
    version = db.schema_version()
except sqlite3.Error as exc:
    st.error(f"The database could not be opened: {exc}")
    st.stop()

if version < LATEST:
    st.warning(
        "The database needs an update before monitoring and worker identification can be used. Stop the app and live monitoring, "
        "then run this command in the project folder:"
    )
    st.code(f'python -m sentinel.storage.migrate "{config.DB_PATH}" --confirm-real', language="bash")
    st.caption("The command backs up the database first and keeps all workers, cameras, zones and history.")

# ---------- overview ----------
age = db.service_age_s()
running = age is not None and age < config.SERVICE_SILENT_S
cameras = db.all_cameras()
live_cameras = [camera for camera in cameras if camera.source]
workers = db.list_workers() if version >= V2 else []
zones = sum(len(db.list_zones(camera.camera_id)) for camera in cameras) if version >= V3 else None
sessions = db.list_sessions(limit=200) if version >= V4 else []
active = [s for s in sessions if s.status in (SESSION_RUNNING, SESSION_PAUSED)]
queued = [s for s in sessions if s.status == SESSION_QUEUED]

columns = st.columns(5)
columns[0].metric("Monitoring", "Running" if running else "Stopped")
columns[1].metric("Active workers", len(workers))
columns[2].metric("Cameras", len(cameras), help=f"{len(live_cameras)} with a live connection")
columns[3].metric("Zones", "—" if zones is None else zones)
columns[4].metric("Sessions open", len(active), help=f"{len(queued)} video(s) waiting")

# ---------- where to go ----------
st.subheader("Getting started")
steps = [
    ("pages/1_Workers.py", "Workers", "👷", "Add each worker with a unique worker ID.", bool(workers)),
    ("pages/2_Cameras.py", "Cameras", "📷", "Add your cameras, or a camera used only for uploaded videos.", bool(cameras)),
    ("pages/3_Zones.py", "Zones", "🔷", "Draw the work zones on each camera's picture and assign workers.", bool(zones)),
    ("pages/4_Monitoring.py", "Monitoring", "▶️", "Start live cameras or analyse a video, then follow the results.",
     bool(sessions)),
    ("pages/5_Ground_Truth.py", "Ground truth", "🏷️",
     "Label what people in a video were really doing and check the behaviour cues against it.", None),
]
for path, label, icon, text, done in steps:
    with st.container(border=True):
        link_col, text_col = st.columns([1, 4])
        with link_col:
            st.page_link(path, label=label, icon=icon)
        text_col.markdown(text if done is None else f"{'✅' if done else '⬜'} {text}")

if active or queued:
    st.subheader("Now")
    for session in active + queued:
        source = "live" if session.kind == "live" else session.source_label
        st.markdown(f"- Session #{session.id} · {session.camera_name} · {source} · {session.status}")
    st.page_link("pages/4_Monitoring.py", label="Open Monitoring", icon="▶️")
