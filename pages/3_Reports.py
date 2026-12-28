"""AI Sentinel: daily and weekly station reports."""

from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config
from sentinel.storage.database import Database
from sentinel.zones.engine import EVENT_INACTIVITY, EVENT_UNATTENDED, EVENT_UNDERSTAFFED
from sentinel.reporting.station_reports import ALL_DAY, format_hours, format_share, summarize
from sentinel.ui.theme import CUSTOM_CSS

# Checked for colour-blind separation and contrast on the app's dark background.
TIME_COLORS = {"Active": "#3987e5", "Possibly idle": "#c98500", "Away": "#d55181", "Can't tell": "#6b7280"}
TIME_FIELDS = {"Active": "active_s", "Possibly idle": "idle_s", "Away": "away_s", "Can't tell": "unclear_s"}
ALL = "All"

st.set_page_config(page_title="AI Sentinel: Reports", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Reports")

db = Database(config.DB_PATH)


def time_chart(rows: list[dict]) -> alt.Chart:
    """Worker hours per station, split by what the camera saw."""
    order = list(TIME_FIELDS)
    data = pd.DataFrame(
        [
            {
                "Station": row["label"],
                "Time": name,
                "order": order.index(name),
                "Worker hours": row[field] / 3600,
                "Duration": format_hours(row[field]),
            }
            for row in rows
            for name, field in TIME_FIELDS.items()
            if row[field] > 0
        ],
        columns=["Station", "Time", "order", "Worker hours", "Duration"],
    )
    return (
        alt.Chart(data)
        .mark_bar(size=20, stroke="#0a1128", strokeWidth=2)
        .encode(
            y=alt.Y(
                "Station:N",
                sort=[row["label"] for row in rows],
                title=None,
                axis=alt.Axis(ticks=False, domain=False, labelLimit=300),
            ),
            x=alt.X("Worker hours:Q", title="Worker hours", stack="zero"),
            color=alt.Color(
                "Time:N",
                scale=alt.Scale(domain=order, range=[TIME_COLORS[name] for name in order]),
                legend=alt.Legend(orient="top", title=None),
            ),
            order="order:Q",
            tooltip=["Station", "Time", "Duration"],
        )
        .properties(height=alt.Step(34), background="#0a1128")
        .configure_axis(labelColor="#dbe4ff", titleColor="#8fa3d6", gridColor="#1b274d")
        .configure_legend(labelColor="#dbe4ff")
        .configure_view(stroke=None)
    )


# ---------- Filters ----------
period_col, date_col, camera_col, shift_col = st.columns(4)
period = period_col.radio("Period", ["Day", "Week"], horizontal=True)
chosen = date_col.date_input("Date", value=date.today(), max_value=date.today())
first = chosen if period == "Day" else chosen - timedelta(days=chosen.weekday())
last = chosen if period == "Day" else first + timedelta(days=6)

rows = db.load_station_hours(first, last)
for row in rows:
    row["shift"] = row["shift"] or ALL_DAY
camera = camera_col.selectbox("Camera", [ALL, *sorted({row["camera"] for row in rows})])
shift = shift_col.selectbox("Shift", [ALL, *sorted({row["shift"] for row in rows})])
rows = [row for row in rows if camera in (ALL, row["camera"]) and shift in (ALL, row["shift"])]

title = f"{first:%d %b %Y}" if first == last else f"{first:%d %b} to {last:%d %b %Y}"
st.subheader(title)
if not rows:
    st.info("No monitoring results for this selection. Reports are filled while monitoring runs.")
    st.stop()

# ---------- Alerts of the same hours ----------
hours_shown = {(row["camera"], row["station"], row["hour_start"]) for row in rows}
alert_counts: dict[tuple[str, str], dict[str, int]] = {}
# A night shift that began on the last day ends on the day after it.
for event in db.load_live_events(
    datetime.combine(first, time.min), datetime.combine(last + timedelta(days=1), time.max)
):
    hour = event["clock"].replace(minute=0, second=0, microsecond=0).isoformat()
    if (event["camera"], event["zone"], hour) in hours_shown:
        counts = alert_counts.setdefault((event["camera"], event["zone"]), {})
        counts[event["event_type"]] = counts.get(event["event_type"], 0) + 1

# ---------- Summary ----------
overall = summarize(rows, ())[0]
tiles = st.columns(5)
tiles[0].metric("Attendance", format_share(overall["attendance"]))
tiles[1].metric("Active", format_hours(overall["active_s"]))
tiles[2].metric("Possibly idle", format_hours(overall["idle_s"]))
tiles[3].metric("Away", format_hours(overall["away_s"]))
tiles[4].metric("Can't tell", format_hours(overall["unclear_s"]))

stations = summarize(rows, ("camera", "station"))
names = [row["station"] for row in stations]
for row in stations:
    row["label"] = row["station"] if names.count(row["station"]) == 1 else f"{row['station']} ({row['camera']})"
st.altair_chart(time_chart(stations), use_container_width=True, theme=None)


def table_row(row: dict) -> dict:
    return {
        "Attendance": format_share(row["attendance"]),
        "Monitored": format_hours(row["monitored_s"]),
        "Active": format_hours(row["active_s"]),
        "Possibly idle": format_hours(row["idle_s"]),
        "Away": format_hours(row["away_s"]),
        "Can't tell": format_hours(row["unclear_s"]),
    }


st.markdown("**Stations**")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Station": row["station"],
                "Camera": row["camera"],
                **table_row(row),
                "Empty alerts": alert_counts.get((row["camera"], row["station"]), {}).get(EVENT_UNATTENDED, 0),
                "Missing alerts": alert_counts.get((row["camera"], row["station"]), {}).get(EVENT_UNDERSTAFFED, 0),
                "Idle alerts": alert_counts.get((row["camera"], row["station"]), {}).get(EVENT_INACTIVITY, 0),
            }
            for row in stations
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

if period == "Week":
    st.markdown("**Attendance by day**")
    days = [first + timedelta(days=offset) for offset in range(7)]
    by_day = {
        (row["camera"], row["station"], row["shift_date"]): row["attendance"]
        for row in summarize(rows, ("camera", "station", "shift_date"))
    }
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Station": row["station"],
                    "Camera": row["camera"],
                    **{
                        f"{day:%a %d}": format_share(by_day.get((row["camera"], row["station"], day.isoformat())))
                        for day in days
                    },
                }
                for row in stations
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

shifts = summarize(rows, ("shift_date", "shift", "camera", "station"))
st.markdown("**Shifts**")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Date": row["shift_date"],
                "Shift": row["shift"],
                "Station": row["station"],
                "Camera": row["camera"],
                **table_row(row),
            }
            for row in shifts
        ]
    ),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Times are worker time: two people for one hour count as two hours. 'Monitored' is working time in which the "
    "camera sent pictures; attendance is measured only within it. A night shift counts for the day it began. "
    "The camera cannot tell workers apart, so figures describe the station's crew, not a person's performance."
)

# ---------- Download ----------
csv = pd.DataFrame(
    [
        {
            "date": row["shift_date"],
            "shift": row["shift"],
            "camera": row["camera"],
            "station": row["station"],
            "attendance_percent": round(100 * row["attendance"], 1) if row["attendance"] is not None else None,
            **{
                f"{name}_minutes": round(row[f"{name}_s"] / 60, 1)
                for name in ("monitored", "active", "idle", "away", "unclear", "break")
            },
        }
        for row in shifts
    ]
)
st.download_button(
    "Download report (CSV)",
    csv.to_csv(index=False).encode("utf-8-sig"),  # the mark lets Excel recognise UTF-8
    file_name=f"ai_sentinel_{period.lower()}_{first.isoformat()}.csv",
    mime="text/csv",
)
