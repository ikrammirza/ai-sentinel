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
# Work profile per zone (stored value -> label). The behaviour summary (behaviour/labels.py) uses it.
# Departments: CNC milling and injection moulding -> machine tending; tool room, manual work, cutting
# and packing -> hands-on; design and programming -> computer work.
WORK_PROFILES: dict[str, str] = {
    "hands_on": "Hands-on",
    "machine_tending": "Machine tending",
    "computer_work": "Computer work",
}
DEFAULT_WORK_PROFILE = "hands_on"
ZONE_NAME_MAX = 40

# ---------- Work regions (inside zones) ----------
# Parts of a station where the hands or the eyes are when someone works there. A zone is the floor
# area (where the feet are); a work region is drawn where the panel, bench or keyboard is in the
# picture, so it may lie outside the zone's floor polygon.
WORK_REGION_KINDS: dict[str, str] = {
    "machine_panel": "Machine control panel",
    "machine_load": "Machine door / loading area",
    "bench": "Workbench",
    "keyboard": "Keyboard / desk",
    "screen": "Screen",
    "material": "Material / packing area",
    "other": "Other work area",
}
DEFAULT_WORK_REGION_KIND = "bench"
WORK_REGION_NAME_MAX = 40

# ---------- Behaviour cues (rule-based, Phase B) ----------
# Geometric rules on body points, plus a phone detector on person crops. These are NOT validated on
# manufacturing footage; they describe what the body looked like, not how productive someone was.
BEHAVIOUR_ENABLED = True
BEHAVIOUR_WINDOW_S = 4.0  # video seconds of cues looked at for each decision
LIVE_BEHAVIOUR_WINDOW_S = 6.0  # longer for live cameras, which are analysed about 3 times a second
BEHAVIOUR_CONFIRM_S = 1.5  # a new behaviour must last this long before it is accepted
FACE_POINT_CONF = 0.5  # nose, eyes and ears
WRIST_CONF = 0.35  # wrists near the face are often found with lower confidence
HAND_EAR_MAX_DISTANCE = 0.45  # torso lengths between a wrist and the ear (or head) for "hand at ear"
HEAD_DOWN_RISE = 0.22  # nose less than this many torso lengths above the shoulders: head bowed
LOOK_MAX_ANGLE = 40.0  # degrees between where the face points and a work region for "facing it"
CALL_SHARE = 0.5  # part of the window with a hand at the ear for "on a call"
CHAT_SHARE = 0.6  # part of the window facing a nearby person for "talking with someone"
HANDS_SHARE = 0.35  # part of the window with a wrist in a work region for "hands at work area"
LOOK_SHARE = 0.5  # part of the window facing a work region for "facing work area"
CHAT_MAX_DISTANCE = 3.0  # torso lengths between two people's shoulders
CHAT_MAX_SIZE_RATIO = 1.35  # bigger size differences mean one person is further away than the other
CHAT_FACING_ANGLE = 60.0  # degrees between where a face points and the other person
# Phone detector (COCO "cell phone", class 67 of yolov8n.pt). It runs on a crop around one person,
# only when the pose suggests a phone (hand at ear, or head down with a hand in front of the body).
PHONE_DETECTION = True
PHONE_MODEL_NAME = "yolov8n.pt"
PHONE_CLASS_ID = 67
PHONE_MIN_CONFIDENCE = 0.25
PHONE_IMGSZ = 320  # small crops are enlarged to this size, which helps with small phones
PHONE_CHECK_INTERVAL_S = 1.0  # at most one check per person per this many video seconds
PHONE_MAX_CHECKS_PER_FRAME = 2
PHONE_HAND_DISTANCE = 0.6  # torso lengths between a phone and a wrist (or the head)

# ---------- Automatic objects and interactions (sentinel/objects) ----------
# The objects listed in OBJECT_LIST_PATH are found by an open-vocabulary detector (YOLO-World), merged
# over time into numbered objects, and every person's contact with them is recorded as interaction
# periods ("operating the CNC lathe machine 4 min"). NOT validated on manufacturing footage.
OBJECT_DETECTION = True
OBJECT_LIST_PATH = BASE_DIR / "sentinel" / "objects" / "objects.txt"
OBJECT_OPEN_VOCABULARY = True  # False: use only the few COCO objects of yolov8n.pt (no CLIP needed)
OBJECT_MODEL_NAME = "yolov8s-worldv2.pt"  # downloaded on first use; -m- and -l- see more but are slower
OBJECT_MODEL_DIR = BASE_DIR / "outputs" / "models"  # the model built for objects.txt is saved here
OBJECT_STATUS_PATH = BASE_DIR / "outputs" / "object_detector_status.json"  # which model monitoring loaded, for the Monitoring page
OBJECT_MIN_CONFIDENCE = 0.15  # open-vocabulary scores are lower than closed-set ones
OBJECT_SURE_CONFIDENCE = 0.45  # one sighting this confident is enough to count an object
OBJECT_IMGSZ = 640  # whole-picture search
OBJECT_HAND_IMGSZ = 320  # search around one person (small crops are enlarged to this size)
OBJECT_MAX_PER_PICTURE = 60
OBJECT_SCAN_INTERVAL_VIDEO_S = 3.0  # video seconds between whole-picture searches in uploaded videos
OBJECT_SCAN_INTERVAL_LIVE_S = 10.0  # the same for live cameras, where computing time is shared
OBJECT_HAND_CHECK_INTERVAL_S = 1.5  # per person, video seconds between searches of their hands
OBJECT_HAND_CHECKS_PER_FRAME = 1
OBJECT_CONFIRM_SIGHTINGS = 2  # searches an object must be seen in before it counts
OBJECT_FORGET_SCANS = 3  # searches without it (and nobody in front of it) before it is forgotten
OBJECT_MATCH_IOU = 0.35  # overlap at which a sighting is the same object as before
OBJECT_BOX_SMOOTHING = 0.3  # weight of a new sighting in the object's box
OBJECT_PERSON_IOU = 0.7  # a "sighting" overlapping a person this much is the person
OBJECT_HIDDEN_SHARE = 0.3  # part of an object behind a person at which not seeing it is no miss
OBJECT_MAX_REGION_SHARE = 0.35  # bigger objects are not used as work regions for the behaviour cues
OBJECT_WINDOW_S = 3.0  # seconds of cues looked at to start an interaction
OBJECT_START_SHARE = 0.5  # part of the window with the cue for an interaction to start
OBJECT_MIN_S = 1.0  # the cue must have lasted this long
OBJECT_START_GAP_S = 1.0  # a longer break before that splits off an earlier brush past the object
OBJECT_END_GAP_S = 2.0  # an interaction ends after its cue has been missing this long
OBJECT_TOUCH_MARGIN = 0.25  # torso lengths around an object's box that still count as touching it
OBJECT_BEHIND_MARGIN = 0.5  # torso lengths: a person whose box ends this far above an object's bottom is behind it
OBJECT_LOOK_ANGLE = 30.0  # degrees between where the face points and the object for "looking at"
OBJECT_LOOK_DISTANCE = 8.0  # torso lengths: further objects are not "looked at"
OBJECT_HAND_DISTANCE = 0.6  # torso lengths between a wrist and the centre of an object held in it
OBJECT_HOLD_CONFIRM = 2  # hand searches in a row with (or without) the object to start (or end) holding

# ---------- Ground truth (Phase A) ----------
DATASET_DIR = BASE_DIR / "datasets"  # one folder per labelled dataset; the videos stay outside git
EVAL_STEP_S = 0.5  # labelled periods are scored every this many seconds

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