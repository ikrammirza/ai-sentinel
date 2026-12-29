"""AI Sentinel: workers. Add, edit, archive, restore and delete one worker at a time."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config
from sentinel.storage.database import WORKER_CODE_MAX, WORKER_NAME_MAX, Database, Worker, WorkerError
from sentinel.storage.migrate import V2, V3
from sentinel.ui.theme import CUSTOM_CSS

st.set_page_config(page_title="AI Sentinel: Workers", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Workers")

db = Database(config.DB_PATH)

if db.schema_version() < V2:
    st.warning(
        "This page needs the updated database layout. Stop the app and the camera service, then run "
        "this command in the project folder:"
    )
    st.code(f'python -m sentinel.storage.migrate "{config.DB_PATH}" --confirm-real', language="bash")
    st.caption("The command backs up the database first and keeps all workers, cameras, zones and history.")
    st.stop()

state = st.session_state
state.setdefault("workers_version", 0)  # changing widget keys clears the forms after a change
state.setdefault("workers_selected", None)
if state.get("workers_notice"):
    st.success(state.workers_notice)
    state.workers_notice = None
version = state.workers_version


def changed(message: str, select: int | None) -> None:
    """Show the message after a rerun that reloads everything from the database."""
    state.workers_notice = message
    state.workers_selected = select
    state.workers_version += 1
    st.rerun()


def attempt(action) -> bool:
    """Run a storage call. A refused change shows a plain message and returns False."""
    try:
        action()
    except WorkerError as exc:
        st.error(str(exc))
        return False
    except sqlite3.Error as exc:
        st.error(f"Could not save the change: {exc}. Try again in a moment; if it keeps failing, restart the app.")
        return False
    return True


def local_time(value: str | None) -> str:
    if not value:
        return "not recorded"
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")


def label(worker: Worker) -> str:
    return f"{worker.name} ({worker.code})" + ("" if worker.active else " · archived")


# ---------- list ----------
show_archived = st.toggle("Show archived workers", key="workers_show_archived")
workers = db.list_workers(include_archived=show_archived)
has_zones = db.schema_version() >= V3  # zone assignments exist from database version 3 on
zone_names = db.worker_zone_names() if has_zones else {}
if workers:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Name": w.name,
                    "Worker ID": w.code,
                    "Status": "Active" if w.active else "Archived",
                    "Assigned zones": ", ".join(zone_names.get(w.id, [])) or ("none" if has_zones else "—"),
                    "Added": local_time(w.created_at),
                    "Last changed": local_time(w.updated_at),
                }
                for w in workers
            ]
        ),
        hide_index=True,
        width="stretch",
    )
elif show_archived or not db.list_workers(include_archived=True):
    st.info("No workers yet. Add the first one below.")
else:
    st.info("Every worker is archived. Turn on **Show archived workers** to see or restore them.")

left, right = st.columns(2, gap="large")

# ---------- add ----------
with left:
    st.subheader("Add a worker")
    with st.form(f"workers_add_{version}"):
        new_name = st.text_input("Name", max_chars=WORKER_NAME_MAX)
        new_code = st.text_input("Worker ID (employee code)", max_chars=WORKER_CODE_MAX)
        if st.form_submit_button("Add worker", type="primary"):
            added: list[int] = []
            if attempt(lambda: added.append(db.add_worker(new_name, new_code))):
                changed(f"Added {' '.join(new_name.split())} ({new_code.strip()}).", added[0])

# ---------- selected worker ----------
with right:
    st.subheader("Edit a worker")
    if not workers:
        st.caption("Workers you add appear here.")
    else:
        ids = [w.id for w in workers]
        by_id = {w.id: w for w in workers}
        archived_ids = [w.id for w in workers if not w.active]
        if state.workers_selected in ids:
            start = ids.index(state.workers_selected)
        elif show_archived and archived_ids:  # just switched on: start with an archived worker
            start = ids.index(archived_ids[0])
        else:
            start = 0
        if show_archived and archived_ids:
            st.caption(f"{len(archived_ids)} archived worker(s) are marked **· archived** in this list.")
        picked = st.selectbox(
            "Worker",
            ids,
            index=start,
            format_func=lambda i: label(by_id[i]),
            key=f"workers_pick_{version}_{int(show_archived)}",  # a fresh list when the toggle changes
        )
        state.workers_selected = picked
        worker = db.get_worker(picked)
        if worker is None:
            st.warning("This worker no longer exists. It may have been deleted in another window.")
        else:
            if not worker.active:
                st.info(f"**{worker.name} ({worker.code})** is archived. Restore them to make them active again.")
                if st.button("Restore worker", type="primary", key=f"workers_restore_{version}"):
                    if attempt(lambda: db.set_worker_active(worker.id, True)):
                        changed(f"Restored {worker.name} ({worker.code}). They are active again.", worker.id)
            elif not show_archived:
                st.caption("To restore an archived worker, turn on **Show archived workers**.")
            with st.form(f"workers_edit_{version}_{worker.id}"):
                name = st.text_input("Name", value=worker.name, max_chars=WORKER_NAME_MAX)
                code = st.text_input("Worker ID (employee code)", value=worker.code, max_chars=WORKER_CODE_MAX)
                if st.form_submit_button("Save changes", type="primary"):
                    if attempt(lambda: db.update_worker(worker.id, name, code)):
                        changed(f"Saved {' '.join(name.split())} ({code.strip()}).", worker.id)

            if worker.active:
                st.caption("Archiving keeps the worker's record and history, and hides them from the list.")
                if st.button("Archive worker", key=f"workers_archive_{version}"):
                    if attempt(lambda: db.set_worker_active(worker.id, False)):
                        changed(f"Archived {worker.name} ({worker.code}). Turn on Show archived workers to restore them.", None)

            with st.expander("Delete this worker"):
                assigned = zone_names.get(worker.id, [])
                linked = db.worker_link_sessions(worker.id)
                st.warning(
                    f"Deleting removes **{worker.name} ({worker.code})** permanently, and it cannot be undone. "
                    + (
                        f"Their assignment to {len(assigned)} zone(s) is removed too: {', '.join(assigned)}. "
                        if assigned
                        else "They are not assigned to any zone. "
                    )
                    + (
                        f"They are identified in {linked} monitoring session(s): those links are removed, and that "
                        "time counts as an unidentified person again. "
                        if linked
                        else "They are not identified in any monitoring session. "
                    )
                    + "To hide a worker but keep their record and assignments, archive them instead."
                )
                sure = st.checkbox(f"Yes, delete {worker.name}", key=f"workers_confirm_{version}_{worker.id}")
                if st.button("Delete worker", type="primary", disabled=not sure, key=f"workers_delete_{version}"):
                    if sure and attempt(lambda: db.delete_worker(worker.id)):
                        changed(f"Deleted {worker.name} ({worker.code}).", None)
