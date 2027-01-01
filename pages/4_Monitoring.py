"""AI Sentinel: monitoring. Start the background runner, start or stop live cameras, upload videos
for analysis, and follow each monitoring session: its labelled picture and what it recorded.

The runner (python service.py) does the analysis, so it continues when the browser is closed. People
are shown by their tracker number ("Person 7") until the operator says which worker they are (database
version 5): for the whole track or from a moment on, or "not a worker". Corrections keep the history.
Identified workers' time in each zone (presence, not work) is worked out from these identities by
sentinel/monitoring/attribution.py whenever the page refreshes. From database version 6 the runner also
records behaviour cues (phone call, talking, hands at work area...; see sentinel/behaviour), shown with
a reminder that the rules are not validated on manufacturing footage. From version 7 it also finds
objects by itself and records who interacted with which object and for how long (sentinel/objects).
"""

from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sentinel import config
from sentinel.activity.posture import SITTING, STANDING, UNKNOWN, WALKING
from sentinel.behaviour import labels as behaviour_labels
from sentinel.behaviour.summary import engagement_seconds
from sentinel.monitoring import attribution
from sentinel.objects.detector import FALLBACK_WARNING, MODE_COCO, MODE_OPEN, model_path, read_status
from sentinel.objects.summary import interaction_totals, object_use
from sentinel.objects.vocabulary import CATEGORIES, KIND_LABELS, load_vocabulary
from sentinel.monitoring.attribution import VisitPiece, attribute_visits, worker_activity, worker_zone_times
from sentinel.monitoring.people import delete_people, find_continuations, load_tracks, person_picture
from sentinel.storage.database import (
    REQUEST_PAUSE,
    REQUEST_RESUME,
    REQUEST_STOP,
    SESSION_FINAL,
    SESSION_LIVE,
    SESSION_PAUSED,
    SESSION_QUEUED,
    SESSION_RUNNING,
    Database,
    IdentityLink,
    MonitoringSession,
    SessionError,
)
from sentinel.storage.migrate import V4, V5, V6, V7
from sentinel.ui.theme import CUSTOM_CSS
from sentinel.vision.cameras import OFFLINE, ONLINE
from sentinel.zones.presence import END_LEFT

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v"]
SESSION_LIST_LIMIT = 50
STATUS_LABELS = {
    "queued": "⏳ Waiting",
    "running": "▶️ Running",
    "paused": "⏸️ Paused",
    "finished": "✅ Finished",
    "stopped": "⏹️ Stopped",
    "interrupted": "⚠️ Interrupted",
    "failed": "❌ Failed",
}
ENTRY_LABELS = {
    attribution.ENTRY_WALKED_IN: "walked in",
    attribution.ENTRY_SEEN_INSIDE: "already inside when first seen",
    attribution.ENTRY_IDENTITY_STARTS: "identity changed here",
}
EXIT_LABELS = {
    attribution.EXIT_LEFT: "left",
    attribution.EXIT_LOST: "lost from view",
    attribution.EXIT_SESSION_ENDED: "still inside when the session ended",
    attribution.EXIT_IDENTITY_ENDS: "identity changed here",
    attribution.EXIT_STILL_INSIDE: "still inside",
    attribution.EXIT_UNRECORDED: "no exit recorded (the session closed early)",
}
ZONE_STATUS_LABELS = {
    attribution.STATUS_INSIDE: "Inside zone",
    attribution.STATUS_OUTSIDE: "Outside zone",
    attribution.STATUS_SESSION_ENDED: "Session ended",
    attribution.STATUS_UNRECORDED: "Unknown: exit not recorded",
}
POSTURES = ((WALKING, "Walking"), (STANDING, "Standing"), (SITTING, "Sitting"), (UNKNOWN, "Posture unknown"))
BEHAVIOURS = tuple((key, behaviour_labels.LABELS[key]) for key in behaviour_labels.BEHAVIOURS)
ENGAGEMENTS = (
    (behaviour_labels.ENGAGED, "Work cues"),
    (behaviour_labels.NOT_ENGAGED, "No work cues"),
    (behaviour_labels.IN_TRANSIT, "In transit"),
    (behaviour_labels.NO_JUDGEMENT, "Cannot tell"),
)
BEHAVIOUR_NOTE = (
    "Behaviour cues are rule-based judgements of body points over a few seconds (hand at the ear, a phone seen in "
    "the hand, facing a nearby person, wrists in a work region). They have NOT been validated on manufacturing-floor "
    "footage, can be wrong (a hand at the ear may be a scratch; two people at one bench may be working together), "
    "and show what the body looked like, not output or productivity. Work cues: hands at a work area, or facing it "
    "in a machine-tending or computer-work zone. Use them as pointers to check, not as verdicts."
)

INTERACTION_NOTE = (
    "Objects are found automatically by an open-vocabulary detector from the list in sentinel/objects/objects.txt, "
    "and an interaction is a wrist on an object (or the hips on a chair, a small object found in the hands, the face "
    "turned to a machine or screen) for a few seconds. The words come from the kind of object and the kind of contact: "
    "they describe what was seen, not the task that was done. The detector can mistake one object for a similar one, "
    "and in the 2-D picture a hand in front of a machine looks like a hand on it. NOT validated on manufacturing-floor "
    "footage; use these as pointers to check."
)

st.set_page_config(page_title="AI Sentinel: Monitoring", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Monitoring")

db = Database(config.DB_PATH)

if db.schema_version() < V4:
    st.warning(
        "Monitoring needs the updated database layout (version 4). Stop the app and live monitoring, then "
        "run this command in the project folder:"
    )
    st.code(f'python -m sentinel.storage.migrate "{config.DB_PATH}" --confirm-real', language="bash")
    st.caption("The command backs up the database first and keeps all workers, cameras, zones and history.")
    st.stop()

identity = db.schema_version() >= V5  # identity links exist from database version 5 on
state = st.session_state
state.setdefault("monitor_selected", None)
state.setdefault("monitor_identity_version", 0)
state.setdefault("monitor_upload_version", 0)
if state.get("monitor_notice"):
    level, text = state.monitor_notice
    getattr(st, level)(text)
    state.monitor_notice = None


def notify(level: str, text: str) -> None:
    state.monitor_notice = (level, text)


# ---------- formatting ----------
def duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"


def moment(session: MonitoringSession, t: float | None) -> str:
    """Clock time when the session's start is known, otherwise video time."""
    if t is None:
        return "—"
    if session.wall_clock_known and session.started_at:
        return (datetime.fromisoformat(session.started_at) + timedelta(seconds=t)).strftime("%H:%M:%S")
    minutes, seconds = divmod(t, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}:{minutes:02d}:{seconds:04.1f}"


def local_time(utc_text: str | None) -> str:
    if not utc_text:
        return "—"
    try:
        return datetime.fromisoformat(utc_text.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return utc_text


def session_start(session: MonitoringSession) -> str:
    if session.started_at and session.wall_clock_known:
        return datetime.fromisoformat(session.started_at).strftime("%Y-%m-%d %H:%M")
    return local_time(session.created_at) + " (added)"


def progress_text(session: MonitoringSession) -> str:
    if session.kind == SESSION_LIVE:
        return duration(session.processed_until_s)
    if session.duration_s:
        share = min(1.0, session.processed_until_s / session.duration_s)
        return f"{share:.0%} of {duration(session.duration_s)}"
    return duration(session.processed_until_s)


def session_label(session: MonitoringSession) -> str:
    kind = "Live" if session.kind == SESSION_LIVE else session.source_label
    return f"#{session.id} · {session.camera_name} · {kind} · {STATUS_LABELS.get(session.status, session.status)}"


def link_text(session: MonitoringSession, link: IdentityLink, with_range: bool = True) -> str:
    who = "Not a worker" if link.worker_id is None else f"{link.worker_name} ({link.worker_code})"
    if link.source == "handover":
        who += " (carried over)"
    if not with_range or (link.from_s == 0 and link.to_s is None):
        return who
    return f"{who} from {moment(session, link.from_s)}" + (f" to {moment(session, link.to_s)}" if link.to_s is not None else "")


def identity_text(session: MonitoringSession, links: list[IdentityLink]) -> str:
    return "; ".join(link_text(session, link) for link in links) if links else "not identified"


def parse_moment(session: MonitoringSession, text: str) -> float:
    """Session seconds from a time typed as shown on this page: the time of day (H:MM or H:MM:SS)
    when the session's start is known, otherwise video time (M:SS, H:MM:SS or seconds)."""
    try:
        parts = [float(part) for part in text.strip().split(":")]
    except ValueError:
        raise ValueError("Type a time such as 10:32:05 or 0:12:31.") from None
    if not parts or len(parts) > 3 or any(part < 0 for part in parts):
        raise ValueError("Type a time such as 10:32:05 or 0:12:31.")
    if session.wall_clock_known and session.started_at:
        if len(parts) == 1:
            raise ValueError("Type the time of day, such as 10:32 or 10:32:05.")
        start = datetime.fromisoformat(session.started_at)
        hours, minutes, seconds = (parts + [0.0])[:3]
        clock = datetime.combine(start.date(), datetime.min.time()) + timedelta(hours=hours, minutes=minutes, seconds=seconds)
        if clock < start:
            clock += timedelta(days=1)  # after midnight
        return (clock - start).total_seconds()
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return total


def session_picture(session: MonitoringSession) -> Path:
    """Where the runner writes the newest labelled picture (see monitoring/runner.py)."""
    if session.kind == SESSION_LIVE:
        return config.LIVE_DIR / f"{session.camera_id}.jpg"
    return config.LIVE_DIR / f"session_{session.id}.jpg"


# ---------- runner ----------
def runner_age() -> float | None:
    return db.service_age_s()


def runner_running() -> bool:
    age = runner_age()
    return age is not None and age < config.SERVICE_SILENT_S


def start_runner() -> None:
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
        age = runner_age()
        if age is not None and age < 5:
            notify("success", "Monitoring started. It keeps running when you close the browser.")
            return
        time.sleep(0.5)
    notify("error", f"Monitoring did not start. Details are in {config.SERVICE_LOG}.")


def stop_runner() -> None:
    db.request_service_stop()
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if runner_age() is None:
            notify("success", "Monitoring stopped. Results are saved; a video being analysed is marked interrupted.")
            return
        time.sleep(0.5)
    notify("warning", "Monitoring has not confirmed the stop yet. Check again in a moment.")


st.subheader("Monitoring service")
age = runner_age()
running = runner_running()
state_col, button_col = st.columns([4, 1])
if running:
    state_col.success("Monitoring is running: live cameras that are switched on and uploaded videos are analysed.")
    if button_col.button("Stop monitoring", width="stretch"):
        with st.spinner("Saving results and stopping..."):
            stop_runner()
        st.rerun()
else:
    state_col.info(
        "Monitoring is stopped. Start it to analyse live cameras and uploaded videos."
        if age is None
        else "Monitoring ended unexpectedly. Results up to its last save are kept."
    )
    if button_col.button("Start monitoring", type="primary", width="stretch"):
        with st.spinner("Starting..."):
            start_runner()
        st.rerun()


# ---------- object detection mode ----------
PREPARE_COMMAND = "python -m sentinel.objects.prepare"


def status_time(utc_text: str | None) -> float | None:
    try:
        return datetime.fromisoformat((utc_text or "").replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


@st.fragment(run_every=10)
def object_detection_status() -> None:
    """Which object model monitoring uses (written by sentinel/objects/detector.py in the monitoring
    process), with a clear warning when it fell back to the COCO objects."""
    if not config.OBJECT_DETECTION:
        st.caption("Object detection is turned off in config.OBJECT_DETECTION.")
        return
    try:
        vocabulary = load_vocabulary(config.OBJECT_LIST_PATH)
    except OSError as exc:
        st.warning(f"Cannot read the object list {config.OBJECT_LIST_PATH}: {exc}")
        return
    prepared = model_path(vocabulary)
    status = read_status()
    if status is None:  # monitoring has not searched for objects yet
        if not config.OBJECT_OPEN_VOCABULARY:
            st.warning(f"⚠️ {FALLBACK_WARNING} Reason: turned off in config.OBJECT_OPEN_VOCABULARY.")
        elif prepared.is_file():
            st.info("Object detection: the YOLO-World model for objects.txt is built and is loaded at the first search.")
        else:
            st.warning(
                "The YOLO-World model for objects.txt has not been built yet. Monitoring tries to build it at its first "
                "search (needs internet and git); if that fails, it falls back to the few everyday COCO objects and "
                "specialised manufacturing object detection is NOT active. Build it now in the project folder:"
            )
            st.code(PREPARE_COMMAND, language="bash")
        return
    when = local_time(status.get("updated_utc"))
    source = "" if runner_running() else " (last monitoring run)"
    mode = status.get("mode")
    if mode == MODE_OPEN:
        text = (f"Object detection: YOLO-World specialised detection active, {status.get('object_names', 0)} names "
                f"from objects.txt (loaded {when}{source}).")
        if status.get("fingerprint") != vocabulary.fingerprint:
            text += " objects.txt has changed since: restart monitoring to use the new list."
        st.success(text)
    elif mode == MODE_COCO:
        st.warning(f"⚠️ {FALLBACK_WARNING}")
        st.caption(f"Reason ({when}{source}): {status.get('reason') or 'unknown'}")
        loaded_at = status_time(status.get("updated_utc"))
        if prepared.is_file() and loaded_at is not None and prepared.stat().st_mtime > loaded_at:
            st.info("The YOLO-World model has been built since. Stop and start monitoring to use it.")
        else:
            st.caption("Fix: run this in the project folder (needs internet and git), then stop and start monitoring.")
            st.code(PREPARE_COMMAND, language="bash")
    else:
        st.error(f"Object detection is off ({when}{source}): {status.get('reason') or 'unknown'}. "
                 "People tracking and the rest of monitoring carry on without objects.")


object_detection_status()


# ---------- live cameras ----------
@st.fragment(run_every=3)
def live_cameras() -> None:
    cameras = [camera for camera in db.load_cameras() if camera.source]
    if not cameras:
        st.caption("No live cameras. Add one on the Cameras page.")
        return
    is_running = runner_running()
    statuses = db.load_status() if is_running else {}
    columns = st.columns(2)
    for index, camera in enumerate(cameras):
        with columns[index % 2].container(border=True):
            title_col, toggle_col = st.columns([3, 1])
            title_col.markdown(f"**{camera.name}**")
            if camera.enabled:
                if toggle_col.button("Stop camera", key=f"cam_stop_{camera.camera_id}", width="stretch"):
                    db.set_camera_enabled(camera.camera_id, False)
                    st.rerun()
            elif toggle_col.button("Start camera", key=f"cam_start_{camera.camera_id}", type="primary", width="stretch"):
                db.set_camera_enabled(camera.camera_id, True)
                st.rerun()
            if not camera.enabled:
                st.caption("Not monitored.")
                continue
            if not is_running:
                st.caption("Switched on. Start monitoring above to analyse it.")
                continue
            status = statuses.get(camera.camera_id)
            if status is None:
                st.caption("Connecting...")
                continue
            if status["state"] != ONLINE:
                (st.error if status["state"] == OFFLINE else st.info)(status["message"] or "Connecting...")
                continue
            try:
                st.image((config.LIVE_DIR / f"{camera.camera_id}.jpg").read_bytes(), width="stretch")
            except OSError:
                st.caption("The first picture is on its way.")
            st.caption(f"{status['people']} people · {status['fps']:.1f} pictures analysed per second")
            if status["message"]:
                st.warning(status["message"])
            if 0 < status["fps"] < config.LIVE_MIN_FPS:
                st.warning("Too slow to judge movement reliably. Use fewer cameras or a faster PC.")


st.subheader("Live cameras")
st.caption("A camera's zones and assigned workers are copied when its session starts. Saving a zone change "
           "starts a new session within a few seconds.")
live_cameras()


# ---------- upload ----------
st.subheader("Analyse a video")
all_cameras = db.all_cameras()
if not all_cameras:
    st.caption("Add a camera on the Cameras page first: its zones are used for the video.")
else:
    with st.form(f"upload_{state.monitor_upload_version}", border=True):
        uploaded = st.file_uploader("Video file", type=VIDEO_TYPES)
        camera_col, step_col = st.columns([2, 1])
        camera_names = {camera.name: camera for camera in all_cameras}
        camera_name = camera_col.selectbox(
            "Camera whose zones apply", list(camera_names),
            help="The video is analysed with this camera's zones and assigned workers, as they are now.",
        )
        frame_step = step_col.number_input(
            "Analyse every Nth frame", min_value=1, max_value=10, value=1,
            help="1 analyses every frame (most accurate). 2 or 3 is faster on a slow PC.",
        )
        known = st.checkbox("I know when this video was recorded")
        date_col, time_col = st.columns(2)
        recorded_date = date_col.date_input("Recording date", value=datetime.now().date())
        recorded_time = time_col.time_input("Time of the first frame", value=datetime.now().time().replace(microsecond=0),
                                            step=60)
        st.caption("Without a recording time, results show video time (for example 0:12:31.4) instead of the time of day.")
        submitted = st.form_submit_button("Add to the queue", type="primary")
    if submitted:
        if uploaded is None:
            st.error("Choose a video file first.")
        else:
            config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(uploaded.name).name).strip("._") or "video"
            target = config.UPLOAD_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{safe_name}"
            try:
                target.write_bytes(uploaded.getbuffer())
                session_id = db.create_video_session(
                    camera_names[camera_name].camera_id, uploaded.name, str(target), int(frame_step),
                    datetime.combine(recorded_date, recorded_time) if known else None,
                )
            except (OSError, sqlite3.Error, SessionError) as exc:
                target.unlink(missing_ok=True)
                st.error(f"Could not add the video: {exc}")
            else:
                state.monitor_selected = session_id
                state.monitor_upload_version += 1
                notify("success", f"Added {uploaded.name} as session #{session_id}."
                       + ("" if running else " Start monitoring to analyse it."))
                st.rerun()


# ---------- sessions ----------
st.subheader("Sessions")
sessions = db.list_sessions(limit=SESSION_LIST_LIMIT)
if not sessions:
    st.caption("No sessions yet. Start a live camera or add a video.")
    st.stop()

st.dataframe(
    pd.DataFrame(
        [
            {
                "Session": f"#{s.id}",
                "Camera": s.camera_name,
                "Source": "Live" if s.kind == SESSION_LIVE else s.source_label,
                "Status": STATUS_LABELS.get(s.status, s.status),
                "Started": session_start(s),
                "Analysed": progress_text(s),
            }
            for s in sessions
        ]
    ),
    hide_index=True,
    width="stretch",
)
if len(sessions) == SESSION_LIST_LIMIT:
    st.caption(f"Showing the newest {SESSION_LIST_LIMIT} sessions.")

ids = [s.id for s in sessions]
if state.monitor_selected not in ids:
    state.monitor_selected = ids[0]
by_id = {s.id: s for s in sessions}
chosen = st.selectbox(
    "Open session", ids, index=ids.index(state.monitor_selected),
    format_func=lambda i: session_label(by_id[i]), key=f"monitor_pick_{state.monitor_selected}",
)
state.monitor_selected = chosen


def people_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    """One row per tracked person: visible time, time in each zone, entries, exits and posture."""
    now_s = session.processed_until_s
    zone_names = list(dict.fromkeys(v["zone_name"] for v in facts["visits"]))
    rows: dict[int, dict] = {}

    def row(track_id: int) -> dict:
        return rows.setdefault(track_id, {"visible": 0.0, "zones": dict.fromkeys(zone_names, 0.0),
                                          "entries": 0, "exits": 0, **{key: 0.0 for key, _ in POSTURES}})

    for track in facts["tracks"]:
        row(track["track_id"]).update(first=track["first_s"], last=track["last_s"])
    for period in facts["visible"]:
        row(period["track_id"])["visible"] += period["end_s"] - period["start_s"]
    for visit in facts["visits"]:
        r = row(visit["track_id"])
        end = visit["exit_s"] if visit["exit_s"] is not None else now_s
        r["zones"][visit["zone_name"]] += max(0.0, end - visit["entry_s"])
        r["entries"] += 1
        r["exits"] += visit["end_reason"] == END_LEFT
    for period in facts["postures"]:
        r = row(period["track_id"])
        if period["posture"] in r:
            r[period["posture"]] += period["end_s"] - period["start_s"]

    table = []
    for track_id in sorted(rows):
        r = rows[track_id]
        line = {
            "Person": f"Person {track_id}",
            **({"Worker": identity_text(session, links.get(track_id, []))} if identity else {}),
            "First seen": moment(session, r.get("first")),
            "Last seen": moment(session, r.get("last")),
            "Visible": duration(r["visible"]),
        }
        line.update({f"In {name}": duration(r["zones"][name]) for name in zone_names})
        line.update({"Entries": r["entries"], "Exits": r["exits"]})
        line.update({label: duration(r[key]) for key, label in POSTURES})
        table.append(line)
    return pd.DataFrame(table)


def behaviour_detail(row: dict) -> str:
    detail = row.get("detail") or {}
    parts = []
    if detail.get("region"):
        parts.append(f"at {detail['region']}")
    if detail.get("partner") is not None:
        parts.append(f"with Person {detail['partner']}")
    if detail.get("phone_checks"):
        parts.append(f"phone seen in {detail.get('phone_seen', 0)} of {detail['phone_checks']} checks")
    if detail.get("reason"):
        parts.append(detail["reason"])
    return ", ".join(parts)


def behaviour_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]], zones: list) -> pd.DataFrame:
    """One row per tracked person: seconds per behaviour and per engagement class."""
    profiles = {zone.id: zone.work_profile for zone in zones}
    engaged = engagement_seconds(facts["behaviours"], facts["visits"], profiles, session.processed_until_s)
    seconds: dict[int, dict[str, float]] = {}
    for row in facts["behaviours"]:
        per = seconds.setdefault(row["track_id"], {})
        per[row["behaviour"]] = per.get(row["behaviour"], 0.0) + max(0.0, row["end_s"] - row["start_s"])
    table = []
    for track_id in sorted(seconds):
        line = {"Person": f"Person {track_id}"}
        if identity:
            line["Worker"] = identity_text(session, links.get(track_id, []))
        line.update({label: duration(seconds[track_id].get(key, 0.0)) for key, label in BEHAVIOURS})
        line.update({label: duration(engaged.get(track_id, {}).get(key, 0.0)) for key, label in ENGAGEMENTS})
        table.append(line)
    return pd.DataFrame(table)


def worker_behaviour_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    """One row per identified worker: seconds per behaviour over all their tracker numbers."""
    rows = [{"track_id": b["track_id"], "posture": b["behaviour"], "start_s": b["start_s"], "end_s": b["end_s"]}
            for b in facts["behaviours"]]
    return pd.DataFrame(
        [
            {
                "Worker": row.worker_name,
                "Worker ID": row.worker_code,
                "Tracked as": ", ".join(f"Person {track_id}" for track_id in row.track_ids),
                **{label: duration(row.posture_s.get(key, 0.0)) for key, label in BEHAVIOURS},
            }
            for row in worker_activity(facts["visible"], rows, [l for t in links.values() for l in t])
        ]
    )


def behaviour_periods_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Person": f"Person {b['track_id']}",
                **({"Worker": identity_text(session, links.get(b["track_id"], []))} if identity else {}),
                "Behaviour": behaviour_labels.LABELS.get(b["behaviour"], b["behaviour"]),
                "From": moment(session, b["start_s"]),
                "To": moment(session, b["end_s"]),
                "Duration": duration(b["end_s"] - b["start_s"]),
                "Evidence": f"{b['evidence']:.0%}" if b["behaviour"] != behaviour_labels.UNCLEAR else "",
                "Details": behaviour_detail(b),
            }
            for b in facts["behaviours"]
        ]
    )


def interaction_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    """One row per person and activity: what they did with objects, how often and for how long."""
    table = []
    for track_id, rows in sorted(interaction_totals(facts["interactions"]).items()):
        for description, count, seconds in rows:
            table.append({
                "Person": f"Person {track_id}",
                **({"Worker": identity_text(session, links.get(track_id, []))} if identity else {}),
                "What they did": description,
                "Times": count,
                "Total time": duration(seconds),
            })
    return pd.DataFrame(table)


def worker_interaction_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    """One row per identified worker and activity, over all their tracker numbers."""
    rows = [{"track_id": i["track_id"], "posture": i["description"], "start_s": i["start_s"], "end_s": i["end_s"]}
            for i in facts["interactions"]]
    table = []
    for row in worker_activity(facts["visible"], rows, [l for t in links.values() for l in t]):
        for description, seconds in sorted(row.posture_s.items(), key=lambda item: -item[1]):
            if seconds > 0:
                table.append({"Worker": row.worker_name, "Worker ID": row.worker_code,
                              "What they did": description, "Total time": duration(seconds)})
    return pd.DataFrame(table)


def interaction_periods_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Person": f"Person {i['track_id']}",
                **({"Worker": identity_text(session, links.get(i["track_id"], []))} if identity else {}),
                "What they did": i["description"],
                "Object": f"{i['label']} #{i['object_no']}" if i["object_no"] is not None else f"{i['label']} (in hand)",
                "Contact": KIND_LABELS.get(i["kind"], i["kind"]),
                "From": moment(session, i["start_s"]),
                "To": moment(session, i["end_s"]),
                "Duration": duration(i["end_s"] - i["start_s"]),
                "Evidence": f"{i['evidence']:.0%}",
            }
            for i in facts["interactions"]
        ]
    )


def objects_table(session: MonitoringSession, facts: dict) -> pd.DataFrame:
    use = object_use(facts["interactions"])
    table = []
    for o in facts["objects"]:
        seconds, people = use.get(o["object_no"], (0.0, set()))
        table.append({
            "Object": f"{o['label']} #{o['object_no']}",
            "Kind": CATEGORIES[o["category"]].name if o["category"] in CATEGORIES else o["category"],
            "First seen": moment(session, o["first_s"]),
            "Last seen": moment(session, o["last_s"]),
            "Found in searches": o["sightings"],
            "Best score": f"{o['confidence']:.2f}",
            "In use": duration(seconds),
            "Used by": ", ".join(f"Person {t}" for t in sorted(people)),
        })
    return pd.DataFrame(table)


def piece_worker(piece: VisitPiece) -> str:
    if piece.identity == attribution.IDENTIFIED:
        return f"{piece.worker_name} ({piece.worker_code})"
    return "Not a worker" if piece.identity == attribution.NOT_A_WORKER else "not identified"


def visits_table(session: MonitoringSession, pieces: list[VisitPiece]) -> pd.DataFrame:
    """One row per zone visit, split where the person's identity changes during the visit."""
    return pd.DataFrame(
        [
            {
                "Person": f"Person {p.track_id}",
                **({"Worker": piece_worker(p),
                    "Assigned to zone": "" if p.assigned is None else ("yes" if p.assigned else "no")} if identity else {}),
                "Zone": p.zone_name,
                "Entered": moment(session, p.start_s),
                "How": ENTRY_LABELS.get(p.entry_note, p.entry_note),
                "Left": moment(session, p.exit_s),
                "Ended": EXIT_LABELS.get(p.exit_note, p.exit_note),
                "Stay": duration(p.duration_s) + (" so far" if p.inside_now else ""),
            }
            for p in pieces
        ]
    )


def worker_activity_table(session: MonitoringSession, facts: dict, links: dict[int, list[IdentityLink]]) -> pd.DataFrame:
    """One row per identified worker: visible time and posture time, over all their tracker numbers."""
    return pd.DataFrame(
        [
            {
                "Worker": row.worker_name,
                "Worker ID": row.worker_code,
                "Camera": session.camera_name,
                "Tracked as": ", ".join(f"Person {track_id}" for track_id in row.track_ids),
                "Visible": duration(row.visible_s),
                **{label: duration(row.posture_s.get(key, 0.0)) for key, label in POSTURES},
            }
            for row in worker_activity(facts["visible"], facts["postures"], [l for t in links.values() for l in t])
        ]
    )


def worker_zone_table(session: MonitoringSession, pieces: list[VisitPiece], zones: list) -> pd.DataFrame:
    """One row per identified worker and zone. Overlapping visits are counted once."""
    session_open = session.status in (SESSION_RUNNING, SESSION_PAUSED)
    return pd.DataFrame(
        [
            {
                "Worker": row.worker_name,
                "Worker ID": row.worker_code,
                "Camera": session.camera_name,
                "Zone": row.zone_name,
                "Assigned to zone": "yes" if row.assigned else "no",
                "Visits": row.visits,
                "First entered": moment(session, row.first_entry_s),
                "Last left": moment(session, row.last_exit_s),
                "Time in zone": duration(row.time_s) + (" so far" if row.status == attribution.STATUS_INSIDE else ""),
                "Status": ZONE_STATUS_LABELS.get(row.status, row.status),
            }
            for row in worker_zone_times(pieces, zones, session_open)
        ]
    )


def current_links(session_id: int) -> dict[int, list[IdentityLink]]:
    links: dict[int, list[IdentityLink]] = {}
    if identity:
        for link in db.track_links(session_id):
            links.setdefault(link.track_id, []).append(link)
    return links


def act(session_id: int, request: str) -> None:
    try:
        db.request_session(session_id, request)
    except SessionError as exc:
        notify("error", str(exc))


@st.fragment(run_every=3)
def session_view(session_id: int) -> None:
    session = db.get_session(session_id)
    if session is None:
        st.info("This session was deleted.")
        return
    with st.container(border=True):
        head_col, *button_cols = st.columns([3, 1, 1])
        head_col.markdown(f"**{session_label(session)}**")
        if session.status == SESSION_RUNNING and session.kind != SESSION_LIVE:
            if button_cols[0].button("Pause", key=f"pause_{session.id}", width="stretch"):
                act(session.id, REQUEST_PAUSE)
                st.rerun()
        if session.status == SESSION_PAUSED:
            if button_cols[0].button("Resume", key=f"resume_{session.id}", type="primary", width="stretch"):
                act(session.id, REQUEST_RESUME)
                st.rerun()
        if session.status not in SESSION_FINAL:
            if button_cols[1].button("Stop", key=f"stop_{session.id}", width="stretch",
                                     help="Ends the session and keeps its results. Stopping a live session "
                                          "also stops monitoring that camera."):
                act(session.id, REQUEST_STOP)
                st.rerun(scope="app")
        if session.requested_state:
            st.caption(f"Waiting for the runner to {session.requested_state} this session...")

        details = [f"Started {session_start(session)}", f"Analysed {progress_text(session)}"]
        if session.status in (SESSION_RUNNING, SESSION_PAUSED):
            details.append(f"{session.people} people in view")
            if session.analysis_fps:
                details.append(f"{session.analysis_fps:.1f} pictures per second")
        if session.ended_at:
            details.append(f"ended {local_time(session.ended_at)}")
        st.caption(" · ".join(details))
        if session.kind != SESSION_LIVE and session.duration_s:
            st.progress(min(1.0, session.processed_until_s / session.duration_s))
        if not session.wall_clock_known:
            st.caption("No recording time was given, so times are video time.")
        if session.error:
            st.error(session.error)
        if session.status == SESSION_QUEUED:
            st.info("Waiting for its turn." + ("" if runner_running() else " Start monitoring to analyse it."))
        if session.status == "interrupted":
            st.warning("Monitoring stopped while this session was open. Its results up to then are kept; "
                       "add the video again to analyse all of it.")

        zones = db.session_zones(session.id)
        if session.status != SESSION_QUEUED:
            st.caption("Zones used: " + (", ".join(zone.name for zone in zones) if zones else "none"))

        picture = session_picture(session)
        if session.status in (SESSION_RUNNING, SESSION_PAUSED) or (session.kind != SESSION_LIVE and picture.exists()):
            try:
                st.image(picture.read_bytes(), width=720,
                         caption="Labelled picture" + (" (last analysed)" if session.status in SESSION_FINAL else ""))
            except OSError:
                st.caption("The first picture is on its way.")

        facts = db.session_facts(session.id)
        links = current_links(session.id)
        if facts["tracks"]:
            st.markdown("**People seen**")
            st.dataframe(people_table(session, facts, links), hide_index=True, width="stretch")
            st.caption("Visible: time the person was actually in view. People are numbered per session; "
                       "the same person can get a new number after being hidden.")
            if identity:
                activity = worker_activity_table(session, facts, links)
                if not activity.empty:
                    st.markdown("**Worker activity**")
                    st.dataframe(activity, hide_index=True, width="stretch")
                    st.caption("Each identified worker over all the numbers they were tracked under, counted once "
                               "where those overlap. Posture is how the body looked (walking, standing, sitting); "
                               "it does not show whether the person was working.")
            if facts["behaviours"]:
                st.markdown("**Behaviour cues**")
                st.dataframe(behaviour_table(session, facts, links, zones), hide_index=True, width="stretch")
                if identity:
                    by_worker = worker_behaviour_table(session, facts, links)
                    if not by_worker.empty:
                        st.markdown("**Behaviour cues by worker**")
                        st.dataframe(by_worker, hide_index=True, width="stretch")
                st.caption(BEHAVIOUR_NOTE)
                with st.expander(f"Behaviour periods ({len(facts['behaviours'])})"):
                    st.dataframe(behaviour_periods_table(session, facts, links), hide_index=True, width="stretch")
                    st.caption("Evidence: the largest share of the few-second window that showed the cue. It is not a "
                               "probability.")
            elif db.schema_version() < V6:
                st.caption("Behaviour cues (phone, talking, hands at work) need the database update to version 6.")
            elif db.schema_version() < V7 and not db.session_work_regions(session.id):
                st.caption("No behaviour periods yet. Tip: draw work regions on the Zones page, or update the "
                           "database to version 7 so objects are found automatically.")
            if db.schema_version() < V7:
                st.caption("Automatic objects and interactions need the database update to version 7. Stop the app "
                           "and monitoring, then run: python -m sentinel.storage.migrate "
                           f'"{config.DB_PATH}" --confirm-real')
            elif facts["interactions"]:
                st.markdown("**What people did with objects**")
                st.dataframe(interaction_table(session, facts, links), hide_index=True, width="stretch")
                if identity:
                    by_worker = worker_interaction_table(session, facts, links)
                    if not by_worker.empty:
                        st.markdown("**What workers did with objects**")
                        st.dataframe(by_worker, hide_index=True, width="stretch")
                st.caption(INTERACTION_NOTE)
                with st.expander(f"Interaction periods ({len(facts['interactions'])})"):
                    st.dataframe(interaction_periods_table(session, facts, links), hide_index=True, width="stretch")
                    st.caption("Evidence: the share of the few-second window that showed the contact (for objects in "
                               "the hands, the detector's best score). It is not a probability.")
            elif facts["objects"]:
                st.caption(f"{len(facts['objects'])} object(s) found, no interactions with them yet.")
            elif session.status != SESSION_QUEUED:
                st.caption("No objects found yet. The whole picture is searched every few seconds; the first search "
                           "loads the object model, which can take a while.")
            if facts["objects"]:
                with st.expander(f"Objects found ({len(facts['objects'])})"):
                    st.dataframe(objects_table(session, facts), hide_index=True, width="stretch")
            if facts["visits"]:
                pieces = attribute_visits(
                    facts["visits"], [link for track in links.values() for link in track], zones,
                    session.processed_until_s, session.status in (SESSION_RUNNING, SESSION_PAUSED),
                )
                if identity:
                    st.markdown("**Workers in zones**")
                    workers_in_zones = worker_zone_table(session, pieces, zones)
                    if workers_in_zones.empty:
                        st.caption("No identified worker has been in a zone yet. Say who people are under "
                                   "Who is who below; unidentified people stay as Person N.")
                    else:
                        st.dataframe(workers_in_zones, hide_index=True, width="stretch")
                        st.caption("Time in zone is presence in the zone's area while identified as that worker. "
                                   "It does not show whether the person was working. Visits that overlap are "
                                   "counted once; time before a person was identified stays with Person N. "
                                   "Assigned: the worker belonged to the zone when this session started.")
                with st.expander(f"Zone visits ({len(pieces)})"):
                    st.dataframe(visits_table(session, pieces), hide_index=True, width="stretch")
                    if identity:
                        st.caption("A visit is split where the person's identity was changed during it.")
        elif session.status != SESSION_QUEUED:
            st.caption("Nobody seen yet.")

        if session.status in SESSION_FINAL or session.status == SESSION_QUEUED:
            with st.expander("Delete this session"):
                st.warning("Deletes the session and everything recorded for it"
                           + (", and the uploaded video file." if session.video_path else "."))
                sure = st.checkbox("Yes, delete it", key=f"delete_sure_{session.id}")
                if st.button("Delete session", key=f"delete_{session.id}", disabled=not sure):
                    try:
                        path = db.delete_session(session.id)
                    except SessionError as exc:
                        st.error(str(exc))
                    else:
                        if path and Path(path).resolve().parent == config.UPLOAD_DIR.resolve():
                            Path(path).unlink(missing_ok=True)
                        if session.kind != SESSION_LIVE:
                            picture.unlink(missing_ok=True)
                        delete_people(session.id)
                        state.monitor_selected = None
                        notify("success", f"Deleted session #{session.id}.")
                        st.rerun(scope="app")


session_view(chosen)


# ---------- who is who ----------
def carry_over(session_id: int) -> str:
    """Give identified people's later tracker numbers (same person, found again close by) their identity.
    Returns the people it was carried to, for the message."""
    continuations = find_continuations(load_tracks(session_id), config.HANDOVER_GAP_S, config.HANDOVER_MAX_DISTANCE)
    made = db.carry_identities(session_id, continuations) if continuations else []
    return ", ".join(f"Person {track_id}" for track_id, _, _ in made)


@st.fragment(run_every=3)
def identity_panel(session_id: int) -> None:
    """Say which worker a tracked person is. Refreshed like the session view, so people seen since the
    page was opened are listed. The widgets have fixed keys, so a refresh keeps the choices made."""
    st.subheader("Who is who")
    if not identity:
        st.info("Identifying workers needs the database update to version 5. Stop the app and monitoring, then run: "
                f'python -m sentinel.storage.migrate "{config.DB_PATH}" --confirm-real')
        return
    session = db.get_session(session_id)
    if session is None:
        return
    facts = db.session_facts(session_id)
    if not facts["tracks"]:
        st.caption("Nobody has been seen in this session yet." + (" People appear here within a few seconds of being seen."
                                                                  if session.status not in SESSION_FINAL else ""))
        return
    links = current_links(session_id)
    tracks = sorted(facts["tracks"], key=lambda track: -track["last_s"])  # most recently seen first
    show_short = st.checkbox(
        f"Show people seen for less than {config.SHORT_TRACK_S:g} s", key=f"identity_short_{session_id}",
        help="Very short sightings are usually false detections or a person passing at the edge of the picture.",
    )
    tracks = [
        track for track in tracks
        if show_short or track["last_s"] - track["first_s"] >= config.SHORT_TRACK_S or links.get(track["track_id"])
    ]
    if not tracks:
        st.caption("Only very short sightings so far. Tick the box above to list them.")
        return
    by_track = {track["track_id"]: track for track in tracks}
    version = state.monitor_identity_version
    st.caption("Find the person's number on the labelled picture, then choose who it is. You can do this at any time, "
               "also after a video has finished; the results use the corrected identity.")

    picture_col, person_col, worker_col = st.columns([1, 3, 3])
    track_id = person_col.selectbox(
        "Person",
        list(by_track),
        format_func=lambda tid: f"Person {tid} · seen {moment(session, by_track[tid]['first_s'])}–"
        f"{moment(session, by_track[tid]['last_s'])} · {identity_text(session, links.get(tid, []))}",
        key=f"identity_person_{session_id}_{version}",
    )
    try:
        picture_col.image(person_picture(session_id, track_id).read_bytes(), caption=f"Person {track_id}", width="stretch")
    except OSError:
        picture_col.caption("No picture of this person.")
    here = {worker_id for zone in db.session_zones(session_id) for worker_id in zone.worker_ids}
    workers = sorted(db.list_workers(), key=lambda w: (w.id not in here, w.name.lower()))
    names = {w.id: f"{w.name} ({w.code})" + (" · assigned to these zones" if w.id in here else "") for w in workers}
    NOT_A_WORKER = -1
    worker_id = worker_col.selectbox(
        "Is", [*names, NOT_A_WORKER],
        format_func=lambda wid: "Not a worker (visitor, contractor...)" if wid == NOT_A_WORKER else names[wid],
        key=f"identity_worker_{session_id}_{version}",
        help="Archived workers are not listed. Workers assigned to this session's zones come first.",
    )
    scope = st.radio(
        "For", ["The whole time this person was tracked", "From a moment on (the tracker swapped people)"],
        horizontal=True, key=f"identity_scope_{session_id}_{version}",
    )
    from_s = 0.0
    if scope.startswith("From"):
        example = "10:32:05" if session.wall_clock_known else "0:12:31"
        typed = st.text_input(f"From (as shown on this page, for example {example})", key=f"identity_from_{session_id}_{version}")
        try:
            from_s = parse_moment(session, typed) if typed.strip() else None
        except ValueError as exc:
            st.error(str(exc))
            from_s = None

    assign_col, unassign_col, _ = st.columns([1, 1, 2])
    if assign_col.button("Assign", type="primary", width="stretch", disabled=from_s is None or worker_id is None,
                         key=f"identity_assign_{session_id}_{version}"):
        try:
            db.assign_track(session_id, track_id, None if worker_id == NOT_A_WORKER else worker_id, from_s)
        except (SessionError, sqlite3.Error) as exc:
            st.error(str(exc))
        else:
            who = "not a worker" if worker_id == NOT_A_WORKER else names[worker_id].split(" · ")[0]
            carried = carry_over(session_id)
            notify("success", f"Person {track_id} is {who}" + (f" from {moment(session, from_s)}." if from_s else ".")
                   + (f" Carried over to the same person's later numbers: {carried}." if carried else ""))
            state.monitor_identity_version = version + 1
            st.rerun()
    if unassign_col.button("Unassign", width="stretch", disabled=from_s is None or not links.get(track_id),
                           key=f"identity_unassign_{session_id}_{version}",
                           help="Person becomes unidentified again (from the moment above, if chosen). The history is kept."):
        try:
            db.unassign_track(session_id, track_id, from_s)
        except (SessionError, sqlite3.Error) as exc:
            st.error(str(exc))
        else:
            notify("success", f"Person {track_id} is no longer identified" + (f" from {moment(session, from_s)}." if from_s else "."))
            state.monitor_identity_version = version + 1
            st.rerun()

    history = [link for link in db.track_links(session_id, include_superseded=True) if link.track_id == track_id]
    if history:
        with st.expander(f"Identity history of Person {track_id} ({len(history)})"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Identity": link_text(session, link, with_range=False),
                            "From": moment(session, link.from_s),
                            "To": moment(session, link.to_s) if link.to_s is not None else "end of track",
                            "How": link.source,
                            "Made": local_time(link.created_at),
                            "State": "current" if link.current else f"replaced {local_time(link.superseded_at)}",
                        }
                        for link in history
                    ]
                ),
                hide_index=True,
                width="stretch",
            )


identity_panel(chosen)
