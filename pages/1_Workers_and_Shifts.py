"""AI Sentinel: workers, shifts and station crews."""

from __future__ import annotations

import sqlite3
import sys

from datetime import datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config
from sentinel.storage.database import Database
from sentinel.ui.theme import CUSTOM_CSS
from sentinel.workforce import Shift

st.set_page_config(page_title="AI Sentinel: Workers and Shifts", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Workers and Shifts")

db = Database(config.DB_PATH)

if st.session_state.get("setup_notice"):
    st.success(st.session_state.setup_notice)
    st.session_state.setup_notice = None
if st.session_state.get("setup_error"):
    st.error(st.session_state.setup_error)
    st.session_state.setup_error = None


def saved(message: str) -> None:
    """Show the message after a rerun that reloads the tables from the database."""
    st.session_state.setup_notice = message
    st.session_state.setup_version = st.session_state.get("setup_version", 0) + 1
    st.rerun()


def crew_changed(shift_id: int, camera: str, zone: str, key: str) -> None:
    """Runs only when the user edits a crew, so outdated widgets never overwrite the database."""
    try:
        db.save_crew(shift_id, camera, zone, st.session_state[key])
    except sqlite3.Error as exc:
        st.session_state.setup_error = f"Could not save the crew: {exc}"
        return
    st.session_state.setup_notice = f"Saved the crew of {zone}."
    st.session_state.setup_version = st.session_state.get("setup_version", 0) + 1


def text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def row_id(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def duplicates(names: list[str]) -> bool:
    return len({name.lower() for name in names}) < len(names)


version = st.session_state.get("setup_version", 0)  # new widget keys discard saved edits
workers = db.load_workers()
shifts = db.load_shifts()
workers_tab, shifts_tab, crews_tab = st.tabs(["Workers", "Shifts", "Station crews"])

# ---------- Workers ----------
with workers_tab:
    st.caption("Add a worker in the empty last row. Removing a worker also removes their station assignments.")
    edited = st.data_editor(
        pd.DataFrame(workers, columns=["id", "name", "code"]).astype({"name": "string", "code": "string"}),
        column_config={
            "id": None,
            "name": st.column_config.TextColumn("Name", required=True),
            "code": st.column_config.TextColumn("Employee code (optional)"),
        },
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key=f"workers_{version}",
    )
    if st.button("Save workers", type="primary"):
        rows = [
            {"id": row_id(r["id"]), "name": text(r["name"]), "code": text(r["code"])}
            for r in edited.to_dict("records")
        ]
        rows = [row for row in rows if row["name"] or row["id"]]
        if any(not row["name"] for row in rows):
            st.error("Every worker needs a name.")
        elif duplicates([row["name"] for row in rows]):
            st.error("Two workers have the same name. Add an initial or number to tell them apart.")
        else:
            try:
                db.save_workers(rows)
            except sqlite3.Error as exc:
                st.error(f"Could not save the workers: {exc}")
            else:
                saved(f"Saved {len(rows)} workers.")

# ---------- Shifts ----------
SHIFT_COLUMNS = ["id", "name", "start", "end", "b1_start", "b1_end", "b2_start", "b2_end"]


def shift_row(shift: Shift) -> list:
    times = [clock for pair in shift.breaks[:2] for clock in pair]
    return [shift.shift_id, shift.name, shift.start, shift.end, *times, *[None] * (4 - len(times))]


def to_clock(value) -> time | None:
    """The data editor hands back time cells as time objects or as strings such as "08:00:00"."""
    if value is None or (not isinstance(value, time) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return value.time().replace(microsecond=0)
    if isinstance(value, time):
        return value.replace(microsecond=0)
    try:
        return time.fromisoformat(str(value).strip())
    except ValueError:
        try:
            return pd.Timestamp(str(value).strip()).time().replace(microsecond=0)
        except ValueError:
            raise ValueError(f"'{value}' is not a time; use HH:MM.") from None


def read_shift(row: dict) -> Shift:
    """Raises ValueError with a readable message when the row is incomplete."""
    name = text(row["name"])
    clocks = {key: to_clock(row[key]) for key in SHIFT_COLUMNS[2:]}
    if not name:
        raise ValueError("Every shift needs a name.")
    if clocks["start"] is None or clocks["end"] is None:
        raise ValueError(f"{name}: enter a start and an end time.")
    if clocks["start"] == clocks["end"]:
        raise ValueError(f"{name}: start and end are the same.")
    shift = Shift(row_id(row["id"]), name, clocks["start"], clocks["end"])
    breaks = []
    for number in (1, 2):
        begin, finish = clocks[f"b{number}_start"], clocks[f"b{number}_end"]
        if begin is None and finish is None:
            continue
        if begin is None or finish is None or begin == finish:
            raise ValueError(f"{name}: break {number} needs a start and a later end.")
        breaks.append((begin, finish))
    return Shift(shift.shift_id, shift.name, shift.start, shift.end, tuple(breaks))


with shifts_tab:
    st.caption("A shift that ends earlier than it starts runs past midnight. If shifts overlap, the earlier one counts.")
    time_column = {
        "start": "Start",
        "end": "End",
        "b1_start": "Break 1 from",
        "b1_end": "Break 1 to",
        "b2_start": "Break 2 from",
        "b2_end": "Break 2 to",
    }
    frame = pd.DataFrame([shift_row(shift) for shift in shifts], columns=SHIFT_COLUMNS, dtype="object")
    edited_shifts = st.data_editor(
        frame,
        column_config={
            "id": None,
            "name": st.column_config.TextColumn("Shift", required=True),
            **{
                key: st.column_config.TimeColumn(label, format="HH:mm", step=60, required=key in ("start", "end"))
                for key, label in time_column.items()
            },
        },
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key=f"shifts_{version}",
    )
    if st.button("Save shifts", type="primary"):
        try:
            new_shifts = [read_shift(row) for row in edited_shifts.to_dict("records")]
            if duplicates([shift.name for shift in new_shifts]):
                raise ValueError("Two shifts have the same name.")
            db.save_shifts(new_shifts)
        except (ValueError, sqlite3.Error) as exc:
            st.error(str(exc))
        else:
            saved(f"Saved {len(new_shifts)} shifts.")

# ---------- Crews ----------
with crews_tab:
    stations = [
        (camera, zone)
        for camera in db.cameras_with_zones()
        for zone in db.load_zones(camera)
        if zone["type"] == "workstation"
    ]
    if not workers or not shifts or not stations:
        st.info(
            "To assign crews, first add workers, add a shift, and save at least one workstation zone for a "
            "camera on the main page."
        )
    else:
        shift = st.selectbox("Shift", shifts, format_func=lambda s: f"{s.name} ({s.start:%H:%M} to {s.end:%H:%M})")
        names = {worker["id"]: worker["name"] for worker in workers}
        assigned = db.load_assignments(shift.shift_id)
        st.caption("Each worker has one station per shift. Assigning someone to a second station moves them there.")

        for camera, zone in stations:
            key = f"crew_{version}_{shift.shift_id}_{camera}_{zone['name']}"
            current = [
                a["worker_id"]
                for a in assigned
                if a["camera"].lower() == camera.lower() and a["zone"].lower() == zone["name"].lower()
            ]
            chosen = st.multiselect(
                f"{camera}: {zone['name']} ({zone['crew_size']} expected)",
                options=list(names),
                default=current,
                format_func=names.get,
                key=key,
                on_change=crew_changed,
                args=(shift.shift_id, camera, zone["name"], key),
            )
            if chosen and len(chosen) != zone["crew_size"]:
                st.caption(f"{len(chosen)} assigned, but the zone expects {zone['crew_size']}.")

        placed = {(camera.lower(), zone["name"].lower()) for camera, zone in stations}
        lost = [a for a in assigned if (a["camera"].lower(), a["zone"].lower()) not in placed]
        if lost:
            st.warning(
                "These workers are assigned to a station that no longer exists (renamed or deleted): "
                + ", ".join(f"{a['worker']} ({a['zone']})" for a in lost)
                + ". Assign them again."
            )
        free = [name for worker_id, name in names.items() if worker_id not in {a["worker_id"] for a in assigned}]
        if free:
            st.caption("Not assigned in this shift: " + ", ".join(free))
