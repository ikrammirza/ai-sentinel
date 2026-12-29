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

BASE_DIR = Path(__file__).resolve().parent.parent  # the project folder (this file is in sentinel/)

# Where event snapshots are saved (one sub-folder per processing run).
ALERT_DIR = BASE_DIR / "outputs" / "alerts"

# SQLite database with saved camera zones and the results of every run.
DB_PATH = BASE_DIR / "outputs" / "sentinel.db"

# Camera name used until another one is typed in the app.
DEFAULT_CAMERA = "Camera 1"

# ---------- Zones ----------
# Every zone measures occupancy and time and raises entry and exit events. Zone types no longer
# change behaviour; the values are still accepted so saved zones load and save unchanged.
ZONE_TYPES: tuple[str, ...] = ("workstation", "walkway", "restricted", "hazard")
DEFAULT_ZONE_TYPE = "workstation"  # type stored with zones added in the app

# Zones loaded when the app starts (and by "Reset all zones to defaults").
# Each zone needs a UNIQUE name. Colours are assigned automatically from ZONE_PALETTE_HEX.
DEFAULT_ZONES: list[dict] = [
    {
        "name": "Zone 1",
        "type": DEFAULT_ZONE_TYPE,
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
# Stored with new zones; loitering alerts were removed, so it no longer changes behaviour.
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

# ---------- Activity ----------
# Speeds and distances are in torso lengths, so they do not depend on camera distance.
ACTIVITY_WINDOW_S = 1.5  # video seconds of movement looked at for each decision
ACTIVITY_CONFIRM_S = 0.6  # a new activity must last this long before it is accepted
POSTURE_HOLD_S = 3.0  # keep the last posture this long when the legs are hidden
WALKING_SPEED = 0.5  # hip speed (torso lengths per second) that counts as walking
STILL_BODY_SPEED = 0.3  # above this hip speed a person is never "inactive"
STILL_ARM_SPREAD = 0.04  # arm movement (torso lengths) below this counts as no movement
MOTION_CONFIRM_S = 2.0  # movement or stillness must last this long before it is accepted

# ---------- Former workstation settings ----------
# Defaults still stored with new zones (no rule uses them any more). Work type -> idle limit in seconds.
WORK_TYPE_IDLE_S: dict[str, float] = {"computer": 0.0, "machine": 600.0, "tools": 180.0}
DEFAULT_WORK_TYPE = "machine"
STATION_AWAY_S = 300.0  # stored with new zones; no longer raises an alert

# ---------- Zones page ----------
# Work profile per zone (stored value -> label). Engagement rules use it from Phase 4 Step 6 on.
WORK_PROFILES: dict[str, str] = {"hands_on": "Hands-on", "machine_tending": "Machine tending"}
DEFAULT_WORK_PROFILE = "hands_on"
ZONE_NAME_MAX = 40

REJOIN_GAP_S = 10.0  # a lost person who reappears within this time is the same visit...
REJOIN_MAX_DISTANCE = 0.75  # ...when this close to the same place (in person heights)

# Identity carry-over: an identified person whose track is lost and who reappears under a new tracker
# number within this time, close to where they were last seen, keeps their identity ("carried over").
HANDOVER_GAP_S = 5.0
HANDOVER_MAX_DISTANCE = 0.75  # box centres at most this many person heights apart
SHORT_TRACK_S = 1.0  # Who is who lists people seen for a shorter time only when asked

# ---------- Live cameras ----------
LIVE_DIR = BASE_DIR / "outputs" / "live"  # newest picture of each camera
CLIP_DIR = BASE_DIR / "outputs" / "clips"  # clips recorded by earlier versions (no longer made)
BACKGROUND_DIR = BASE_DIR / "outputs" / "backgrounds"  # one picture per camera for drawing zones
UPLOAD_DIR = BASE_DIR / "outputs" / "uploads"  # uploaded videos, kept until their session is deleted
SERVICE_LOG = BASE_DIR / "outputs" / "service.log"
SERVICE_LOCK = BASE_DIR / "outputs" / "service.lock"

LIVE_IMGSZ = 416  # analysis size; 640 sees smaller people but takes about twice as long
LIVE_MAX_FPS = 3.0  # per camera; more adds little for standing, sitting or working
LIVE_ACTIVITY_WINDOW_S = 4.0  # longer than for videos, because there are fewer pictures per second
LIVE_MIN_FPS = 0.8  # below this, movement cannot be judged in that window
LIVE_TRANSITION_FRAMES = 2
LIVE_LOST_TRACK_TIMEOUT_S = 5.0
LIVE_SAVE_INTERVAL_S = 5.0  # how often results and status are saved
LIVE_PICTURE_INTERVAL_S = 2.0
LIVE_PICTURE_WIDTH = 960
EMPTY_CHANGE_LEVEL = 12  # brightness change (0-255) that wakes up an empty scene
EMPTY_RECHECK_S = 5.0  # an empty scene is analysed at least this often

LARGE_PICTURE_WIDTH = 1280  # wider pictures cost a lot of computing time without better results
SUB_STREAM_HINT = "Use the camera's sub stream: large pictures slow down all cameras."

CAMERA_TIMEOUT_S = 8.0
CAMERA_RETRY_S = (1.0, 3.0, 5.0, 10.0)  # waiting times between connection attempts
SIGNAL_LOST_S = 10.0  # no picture for this long ends the session
SERVICE_SILENT_S = 60.0  # without a sign of life for this long, the service counts as stopped
SERVICE_REFRESH_S = 3.0  # how often the service looks for changed settings
OBSERVE_GAP_VIDEO_S = 2.0  # a track missing for longer ends its visible period (videos)
OBSERVE_GAP_LIVE_S = 3.0  # the same for live cameras, which are analysed less often
COMMAND_POLL_S = 1.0  # how often the runner reads Pause, Resume and Stop for a video
VIDEO_SAVE_INTERVAL_S = 5.0  # how often a video session saves its results
LABEL_REFRESH_S = 2.0  # how often the runner reads worker assignments for the picture labels

# ---------- Snapshots ----------
SNAPSHOT_KEEP_DAYS = 30  # the monitoring service deletes older alert pictures (0 = keep all)
CLEANUP_INTERVAL_S = 6 * 3600.0
SNAPSHOT_MAX_WIDTH = 1280
SNAPSHOT_JPEG_QUALITY = 85