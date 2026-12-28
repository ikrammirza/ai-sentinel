"""AI Sentinel: all stations of all live cameras on one screen."""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config
from sentinel.vision.cameras import ONLINE
from sentinel.storage.database import Database
from sentinel.zones.engine import (
    EVENT_ENTRY,
    EVENT_EXIT,
    EVENT_INACTIVITY,
    EVENT_LOITERING,
    EVENT_UNATTENDED,
    EVENT_UNDERSTAFFED,
)
from sentinel.ui.theme import CUSTOM_CSS
from sentinel.workforce import Schedule

ALERT_NAMES = {
    EVENT_UNATTENDED: "Station empty",
    EVENT_UNDERSTAFFED: "Workers missing",
    EVENT_INACTIVITY: "Possibly idle",
    EVENT_ENTRY: "Restricted area entered",
    EVENT_EXIT: "Restricted area left",
    EVENT_LOITERING: "Staying in restricted area",
}

st.set_page_config(page_title="AI Sentinel: Live Dashboard", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Live Dashboard")

db = Database(config.DB_PATH)


def station_state(station: dict) -> tuple[int, str]:
    """(urgency, text) of one station. Lower numbers are shown first."""
    if station["status"] in ("Break", "Off shift"):
        return 6, f"⏸️ {station['status']}"
    if station["present"] == 0:
        return 0, "🔴 Empty"
    if station["present"] < station["crew_size"]:
        return 1, f"🟠 {station['crew_size'] - station['present']} missing"
    if station["idle"]:
        return 2, f"🟡 {station['idle']} possibly idle"
    return 5, "🟢 Fully staffed"


@st.fragment(run_every=5)
def dashboard() -> None:
    now = datetime.now()
    age = db.service_age_s()
    running = age is not None and age < config.SERVICE_SILENT_S
    if not running:
        st.warning("Monitoring is not running. Start it on the Cameras page.")
    cameras = [camera for camera in db.load_cameras() if camera.enabled]
    if not cameras:
        st.info("No cameras are set up yet. Add them on the Cameras page.")
        return

    shift = Schedule(db.load_shifts(), now).at(0.0)[1]
    crews: dict[tuple[str, str], list[str]] = {}
    for row in db.load_assignments(shift.shift_id) if shift else []:
        crews.setdefault((row["camera"].lower(), row["zone"].lower()), []).append(row["worker"])

    statuses = db.load_status() if running else {}
    rows, online, present, expected, idle = [], 0, 0, 0, 0
    for camera in cameras:
        status = statuses.get(camera.camera_id)
        fresh = status is not None and time.time() - status["updated_at"] < config.SERVICE_SILENT_S
        connected = fresh and status["state"] == ONLINE
        online += connected
        live = {station["name"]: station for station in status["stations"]} if connected else {}
        for zone in db.load_zones(camera.name):
            if zone["type"] != "workstation":
                continue
            station = live.get(zone["name"])
            urgency, text = station_state(station) if station else (3, "⚫ No signal")
            if station and urgency != 6:
                present += min(station["present"], station["crew_size"])
                expected += station["crew_size"]
                idle += station["idle"]
            rows.append(
                {
                    "urgency": urgency,
                    "Status": text,
                    "Station": zone["name"],
                    "Camera": camera.name,
                    "Present": f"{station['present']} of {station['crew_size']}" if station else "—",
                    "Active": str(station["active"]) if station else "—",
                    "Possibly idle": str(station["idle"]) if station else "—",
                    "Can't tell": str(station["unclear"]) if station else "—",
                    "Crew": ", ".join(crews.get((camera.name.lower(), zone["name"].lower()), [])) or "—",
                }
            )

    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    alerts = db.load_live_events(midnight, now)
    tiles = st.columns(5)
    tiles[0].metric("Shift", shift.name if shift else "—")
    tiles[1].metric("Cameras online", f"{online} of {len(cameras)}")
    tiles[2].metric("Expected workers present", f"{present} of {expected}" if expected else "—")
    tiles[3].metric("Possibly idle now", idle if expected else "—")
    tiles[4].metric("Alerts today", len(alerts))

    st.subheader("Stations")
    if rows:
        rows.sort(key=lambda row: (row["urgency"], row["Camera"], row["Station"]))
        st.dataframe(
            pd.DataFrame(rows).drop(columns="urgency"),
            hide_index=True,
            use_container_width=True,
            height=38 + 35 * len(rows),
        )
        st.caption("Stations that need attention come first. 'Possibly idle' needs a look before acting on it.")
    else:
        st.info("No workstations yet. Record a clip on the Cameras page and draw the zones on the main page.")

    st.subheader("Recent alerts")
    if not alerts:
        st.caption("No alerts today.")
        return
    with_picture = [a for a in alerts if a["snapshot_path"] and Path(a["snapshot_path"]).is_file()][:4]
    for column, alert in zip(st.columns(4), with_picture):
        column.image(alert["snapshot_path"], use_container_width=True)
        column.caption(
            f"{alert['clock']:%H:%M:%S} · {ALERT_NAMES.get(alert['event_type'], alert['event_type'])} · "
            f"{alert['camera']}: {alert['zone']}"
        )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Time": f"{alert['clock']:%H:%M:%S}",
                    "Alert": ALERT_NAMES.get(alert["event_type"], alert["event_type"]),
                    "Camera": alert["camera"],
                    "Zone": alert["zone"],
                    "Details": alert["description"],
                }
                for alert in alerts[:50]
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    if len(alerts) > 50:
        st.caption(f"The latest 50 of {len(alerts)} alerts today.")


dashboard()
