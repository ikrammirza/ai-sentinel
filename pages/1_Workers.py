"""AI Sentinel: workers."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config
from sentinel.storage.database import Database
from sentinel.ui.theme import CUSTOM_CSS

st.set_page_config(page_title="AI Sentinel: Workers", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Workers")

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


def text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def row_id(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def duplicates(names: list[str]) -> bool:
    return len({name.lower() for name in names}) < len(names)


version = st.session_state.get("setup_version", 0)  # new widget keys discard saved edits
workers = db.load_workers()

# ---------- Workers ----------
st.caption("Add a worker in the empty last row. Every worker needs a unique name and a unique employee code.")
edited = st.data_editor(
    pd.DataFrame(workers, columns=["id", "name", "code"]).astype({"name": "string", "code": "string"}),
    column_config={
        "id": None,
        "name": st.column_config.TextColumn("Name", required=True),
        "code": st.column_config.TextColumn("Employee code", required=True),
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
    elif any(not row["code"] for row in rows):
        missing = ", ".join(row["name"] for row in rows if not row["code"])
        st.error(f"Every worker needs an employee code. Missing for: {missing}.")
    elif duplicates([row["code"] for row in rows]):
        st.error("Two workers have the same employee code. Each code must be unique.")
    else:
        try:
            db.save_workers(rows)
        except sqlite3.Error as exc:
            st.error(f"Could not save the workers: {exc}")
        else:
            saved(f"Saved {len(rows)} workers.")
