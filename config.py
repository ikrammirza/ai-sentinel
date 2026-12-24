"""AI Sentinel configuration: default zones and event settings.

Edit the values below to change the defaults. Zones can also be added, drawn, renamed,
recoloured and deleted in the app for the current session without editing this file.

HOW TO DEFINE ZONE POLYGONS
---------------------------
Coordinates are NORMALIZED to the video frame, as (x, y) pairs:

    x = 0.0 is the left edge of the frame,  x = 1.0 is the right edge
    y = 0.0 is the TOP edge of the frame,   y = 1.0 is the BOTTOM edge

List the corners in order around the shape (clockwise or anticlockwise). At least 3
points, and the edges must not cross each other. Examples:

    Right half of the frame:    [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    Centre doorway:             [(0.40, 0.30), (0.60, 0.30), (0.60, 0.90), (0.40, 0.90)]
    Triangle in the lower left: [(0.05, 0.50), (0.45, 0.95), (0.05, 0.95)]

To start the app with several zones, add more entries to DEFAULT_ZONES.
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Where event snapshots are saved (one sub-folder per processing run).
ALERT_DIR = BASE_DIR / "outputs" / "alerts"

# SQLite database with saved camera zones and the results of every run.
DB_PATH = BASE_DIR / "outputs" / "sentinel.db"

# Camera name used until another one is typed in the app.
DEFAULT_CAMERA = "Camera 1"

# ---------- Zones ----------
# Every zone type is measured (occupancy, time, movement). Only ALERT_ZONE_TYPES also raise
# entry, exit and loitering alerts.
ZONE_TYPES: tuple[str, ...] = ("workstation", "walkway", "restricted", "hazard")
ALERT_ZONE_TYPES: frozenset[str] = frozenset({"restricted", "hazard"})
DEFAULT_ZONE_TYPE = "workstation"  # type given to zones added in the app

# Zones loaded when the app starts (and by "Reset all zones to defaults").
# Each zone needs a UNIQUE name. Colours are assigned automatically from ZONE_PALETTE_HEX.
DEFAULT_ZONES: list[dict] = [
    {
        "name": "Restricted Zone A",
        "type": "restricted",
        "polygon": [(0.55, 0.40), (0.95, 0.40), (0.95, 0.95), (0.55, 0.95)],
        "loiter_threshold_s": 10.0,
    },
]

# Colours handed out to new zones in order (hex RGB). Change them in the app with the colour picker.
ZONE_PALETTE_HEX: list[str] = [
    "#FFC800",  # amber
    "#00B4FF",  # blue
    "#FF4D6A",  # red
    "#3DDC97",  # green
    "#B266FF",  # purple
    "#FF8C1A",  # orange
    "#00E5E5",  # cyan
    "#FF66C4",  # pink
]

# ---------- Event thresholds ----------
# Default loitering threshold for newly added zones (video seconds of continuous presence).
LOITERING_THRESHOLD_S = 10.0

# A person must be seen inside (or outside) a zone for this many consecutive PROCESSED
# frames before an entry (or exit) is confirmed. Filters out jitter at the zone edge.
# Set to 1 to react to every single frame.
TRANSITION_FRAMES = 3

# A person inside a zone whose track ID has not been seen for this many video seconds
# is considered gone; the visit is closed with an EXIT event (exit not observed).
LOST_TRACK_TIMEOUT_S = 2.0

# Used for event timestamps only when the video does not report its FPS.
FALLBACK_FPS = 25.0

# ---------- Snapshots ----------
SNAPSHOT_MAX_WIDTH = 1280
SNAPSHOT_JPEG_QUALITY = 85