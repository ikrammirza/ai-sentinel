"""AI Sentinel configuration (Phase 4): restricted zone and event settings.

Edit the values below to change the defaults. The sidebar in the app can override the
zone name, polygon and loitering threshold for a run without editing this file.

HOW TO ADJUST THE ZONE POLYGON
------------------------------
Coordinates are NORMALIZED to the video frame, as (x, y) pairs:

    x = 0.0 is the left edge of the frame,  x = 1.0 is the right edge
    y = 0.0 is the TOP edge of the frame,   y = 1.0 is the BOTTOM edge

List the corners in order around the shape (clockwise or anticlockwise). At least 3
points, and the edges must not cross each other. Examples:

    Right half of the frame:    [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    Centre doorway:             [(0.40, 0.30), (0.60, 0.30), (0.60, 0.90), (0.40, 0.90)]
    Triangle in the lower left: [(0.05, 0.50), (0.45, 0.95), (0.05, 0.95)]

Use the "Restricted Zone Preview" in the app to check the polygon on your video's first
frame, then adjust the numbers.
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Where event snapshots are saved (one sub-folder per processing run).
ALERT_DIR = BASE_DIR / "outputs" / "alerts"

# ---------- Restricted zone ----------
ZONE_NAME = "Restricted Zone A"
ZONE_POLYGON_NORMALIZED: list[tuple[float, float]] = [
    (0.55, 0.40),
    (0.95, 0.40),
    (0.95, 0.95),
    (0.55, 0.95),
]

# ---------- Event thresholds ----------
# Continuous time inside the zone before ONE loitering event is raised (video seconds).
LOITERING_THRESHOLD_S = 10.0

# A person must be seen inside (or outside) the zone for this many consecutive PROCESSED
# frames before an entry (or exit) is confirmed. Filters out jitter at the zone edge.
# Set to 1 to react to every single frame.
TRANSITION_FRAMES = 3

# A person inside the zone whose track ID has not been seen for this many video seconds
# is considered gone; the visit is closed with an EXIT event (exit not observed).
LOST_TRACK_TIMEOUT_S = 2.0

# Used for event timestamps only when the video does not report its FPS.
FALLBACK_FPS = 25.0

# ---------- Snapshots ----------
SNAPSHOT_MAX_WIDTH = 1280
SNAPSHOT_JPEG_QUALITY = 85