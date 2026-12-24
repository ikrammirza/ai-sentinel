"""Report calculations for AI Sentinel, based on the hourly station figures in the database."""

from __future__ import annotations

ALL_DAY = "All day"  # shown when no shifts were set

_TOTALS = ("active_s", "idle_s", "unclear_s", "away_s", "break_s", "expected_s")


def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """Add up station hours per combination of keys, e.g. ("camera", "station", "shift").

    monitored_s is the working time in which the camera delivered pictures. Attendance is the
    covered share of the expected worker time within it, 0-1, or None without working time.
    """
    groups: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        total = groups.setdefault(key, {**dict(zip(keys, key)), **dict.fromkeys(_TOTALS, 0.0), "monitored_s": 0.0})
        for name in _TOTALS:
            total[name] += row[name]
        total["monitored_s"] += row["expected_s"] / row["crew_size"]
    for total in groups.values():
        expected = total["expected_s"]
        total["attendance"] = 1.0 - total["away_s"] / expected if expected > 0 else None
    return [groups[key] for key in sorted(groups)]


def format_hours(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def format_share(share: float | None) -> str:
    return "—" if share is None else f"{share:.0%}"
