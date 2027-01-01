# 🛡️ AI Sentinel

**Intelligent CCTV Surveillance & Activity Monitoring**

AI Sentinel is a hackathon prototype that analyses uploaded CCTV footage on an ordinary CPU-only laptop. It detects people and a few object types, tracks each person with a unique ID, measures the zones you draw on the video, and raises timestamped security events with snapshots in a Streamlit dashboard.

It uses **pretrained models only** (no training), runs **fully offline after the first model download**, and needs **no database server, no GPU and no external services** (results are stored in a local SQLite file).

---

## Features

| Area | What it does |
|---|---|
| **Video ingestion** | Upload MP4, AVI or MOV. Validates the file (empty, corrupt, unsupported codec) and shows resolution, FPS, frame count and duration. |
| **Detection** | YOLOv8n (COCO) detects people, bicycles, cars, motorcycles, buses, trucks, backpacks, handbags and suitcases, drawn with class labels and confidence. |
| **Tracking** | ByteTrack (built into Ultralytics) gives each person a unique ID that is kept across consecutive frames while they remain trackable. |
| **Zones** | Draw any number of polygons by clicking corners on the first frame, or type normalized coordinates. Each zone has a type: workstation, walkway, restricted or hazard. Zones can be saved per camera. |
| **Zone analytics** | For every zone: people inside now, peak, visits, total, average and longest time. Also counts movements between zones and offers a visit log as CSV. |
| **Activity analysis** | Estimates standing, walking, sitting or unknown for each tracked person from body keypoints (YOLOv8n-pose), plus time without movement. Shows a timeline, time per person and per zone, and a CSV log. |
| **Station crews** | For each workstation: how many of the expected workers are present, active, possibly idle or away, with attendance and worker time. Rules depend on the type of work (computer, machine, tools). |
| **Workers and shifts** | A page to list workers, set shifts with breaks, and assign a crew to each station. Breaks and off-shift time raise no alerts. |
| **Live cameras** | Any number of RTSP, HTTP or USB cameras, analysed by a background service that reconnects by itself and keeps running with the browser closed. Camera passwords are encrypted by Windows and stay on the PC. |
| **Live dashboard** | All stations of all cameras on one screen, the most urgent first, with today's alerts. |
| **Reports** | Daily and weekly attendance, active, possibly idle and away time per station and shift, with a CSV download. |
| **Event engine** | Raises `RESTRICTED_AREA_ENTRY`, `RESTRICTED_AREA_EXIT` and `LOITERING` events, each with track ID, zone name, **video** timestamp, description and a snapshot. |
| **Dashboard** | Live annotated video, progress, tracked-people count, people inside the zone, inference time, processing FPS, alert cards, event history table and CSV download. |

### Events

**Restricted** and **hazard** zones raise entry, exit and loitering events. **Workstations** raise only the three station events below. Walkways are measured without alerts.

| Event | When it is raised |
|---|---|
| `RESTRICTED_AREA_ENTRY` | A tracked person's bottom-center point moves from outside to inside the zone. Raised once per visit. |
| `RESTRICTED_AREA_EXIT` | The person leaves the zone, or their track is lost while inside (the description then says the exit was not observed). |
| `LOITERING` | A person stays continuously inside the zone longer than the threshold (default 10 s of **video time**). Raised once per visit; the timer resets when they leave. |
| `INACTIVITY` | A person is *possibly idle*: no movement for longer than the station's limit (default 10 min for machines, 3 min for tools, never for computer work). Needs *Analyse activity* and a visible arm. |
| `WORKSTATION_UNATTENDED` | A workstation has been empty for longer than its limit (default 5 min). |
| `WORKSTATION_UNDERSTAFFED` | Somebody is there, but fewer than the expected workers, for longer than the same limit. |

A person is "inside" when the **bottom-center of their bounding box** (an estimate of where their feet touch the ground) is inside the polygon.

---

## How it works

```
Uploaded video
     │
     ▼
OpenCV (read frames, metadata)
     │
     ▼
YOLOv8n detection  ──►  ByteTrack (persistent IDs)
                                │
                                ▼
                 Event engine (point-in-polygon, entry/exit/loitering,
                               snapshots, video timestamps)
                                │
                                ▼
                       Streamlit dashboard
```

---

## Project structure

```
ai-sentinel/
├── app.py                  # Streamlit dashboard (UI and processing loop)
├── config.py               # Default zones, zone types, thresholds, snapshot settings
├── pipeline.py             # Frame loop: read, track, evaluate zones, annotate
├── activity.py             # Standing/walking/sitting, inactivity, activity summaries
├── cameras.py              # Camera addresses, passwords, connection test, streaming
├── service.py              # Background service that analyses all live cameras
├── reports.py              # Report calculations
├── workforce.py            # Shifts, crews, work status and station alerts
├── ui_theme.py             # Shared page styling
├── pages/
│   ├── 0_Live_Dashboard.py
│   ├── 1_Workers_and_Shifts.py
│   ├── 2_Cameras.py
│   └── 3_Reports.py
├── zone_analytics.py       # Occupancy, time per zone, movement between zones
├── database.py             # SQLite storage: camera zones, runs, visits, events
├── detector.py             # YOLOv8n loading, detection, box drawing
├── tracker.py              # ByteTrack tracking via Ultralytics
├── event_engine.py         # Zone logic, events, snapshots, zone drawing
├── video_processor.py      # Upload saving, validation, metadata, first frame
├── test_event_engine.py    # Optional offline test of the event logic
├── requirements.txt
├── README.md
├── videos/                 # Uploaded videos are saved here
└── outputs/
    ├── sentinel.db         # Saved zones and run results
    └── alerts/             # Event snapshots, one sub-folder per run
```

`yolov8n.pt` (the model weights, about 6 MB) is downloaded automatically into the project folder the first time you run detection.

---

## Requirements

- **Windows 11** (developed and tested here). Other systems should work but are untested.
- **Python 3.11**
- About **2 GB** of free disk space (PyTorch and Ultralytics)
- **Internet access for the first run** (to install packages and download the model weights)
- No NVIDIA GPU needed. Everything runs on the CPU.

---

## Installation

Open **PowerShell** and run the commands below.

### 1. Go to the project folder

```powershell
cd path\to\ai-sentinel
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Your prompt should now start with `(.venv)`.

### 3. Install the CPU-only build of PyTorch first

Installing this first stops Ultralytics from pulling the large CUDA build.

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install the remaining dependencies

```powershell
pip install -r requirements.txt
```

`requirements.txt` contains:

```
streamlit>=1.40
opencv-python>=4.9
numpy>=1.26
pandas>=2.1
ultralytics>=8.3
streamlit-image-coordinates>=0.1.6
```

### 5. Verify the installation (optional but recommended)

```powershell
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); print('model classes:', len(m.names))"
python test_event_engine.py
```

Expected results:

- `CUDA available: False` (this is correct for a CPU-only setup)
- `model classes: 80` (this also downloads `yolov8n.pt` on the first run)
- `All event engine checks passed.`

---

## Running the application

Always run from inside the `ai-sentinel` folder with the virtual environment active:

```powershell
cd path\to\ai-sentinel
.venv\Scripts\Activate.ps1
streamlit run app.py
```

Your browser opens at **http://localhost:8501**. Press `Ctrl+C` in the terminal to stop the server.

Useful options:

```powershell
# Use another port if 8501 is busy
streamlit run app.py --server.port 8502

# Allow uploads larger than the 200 MB default (value in MB)
streamlit run app.py --server.maxUploadSize 500
```

---

## Using the dashboard

1. **Upload** an MP4, AVI or MOV file. The app shows a video preview, the first frame and the video details.
2. **Draw the restricted zone** in *Restricted Zone Preview*:
   - Click the image to add corners **in order around the shape** (at least 3). Each corner is numbered.
   - Use **Undo last point**, **Clear all points** or **Reset to default zone** to fix mistakes.
   - Or type corners in the sidebar box, one `x, y` pair per line (see [Zone coordinates](#zone-coordinates)).
3. **Adjust the sidebar settings** if needed:

   | Setting | Meaning |
   |---|---|
   | Confidence threshold | Boxes below this are hidden and not counted (default 0.35). |
   | Process every Nth frame | 1 analyses every frame (best for tracking). Higher is faster but IDs are less stable. |
   | Inference size | Smaller is faster on CPU but may miss small or distant objects. |
   | Analyse activity | On by default. Uses the pose model, which detects people only (no vehicles or bags). |
   | Track people only | Detects and tracks only people (faster, cleaner IDs). |
   | Camera name | Zones are saved and loaded per camera, and runs are stored under this name. |
   | Zone type | Restricted and hazard zones raise alerts; workstations and walkways are only measured. |
   | Zone name | Label shown on the video and in events (use plain English letters). |
   | Loitering threshold | Seconds of continuous presence in the zone before one `LOITERING` event (default 10). |

4. Click **▶ Start tracking**. Watch the annotated video, live metrics, alert cards and event history. Use **■ Stop** to halt, or **↺ Reset** to clear results.
5. When processing ends, review the **Run summary** (zone counts, person track log) and download the **event history as CSV**.

Settings and the zone editor are locked while a run is in progress, because changing them would restart processing. Press Stop first.

---

## Live monitoring

1. On the **Cameras** page, enter the name, RTSP address, user name and password, press **Test connection**, then **Save camera**. Prefer the camera's *sub stream*. For a test, use the path of a video file as the address; it plays in a loop.
2. Choose the saved camera and press **Record 10 s clip**.
3. On the main page, choose the clip, draw the zones and press **Save zones for this camera**.
4. Add shifts and crews on **Workers and Shifts**.
5. Back on **Cameras**, press **Start monitoring**. You can close the browser; the PC must stay on.
6. Follow the stations on **Live Dashboard** and see the results on **Reports**.

Changes to cameras, zones or shifts take effect within a few seconds. Each connection period is stored as one run; time without a signal is not counted as absence. The service writes `outputs/service.log`. It can also be started with `python service.py`. It does not start by itself after a restart of the PC.

---

## Worker zone time

Workers are identified by hand; there is no face recognition or automatic recognition. It needs database version 5.

1. Add workers on **Workers**, and assign them to their zones on **Zones**.
2. On **Monitoring**, open a session (live or uploaded video). Tracked people appear as *Person 7*, *Person 8* and so on.
3. Under **Who is who**, say which worker a person is: for the whole time they were tracked, or from a moment on when the tracker swapped people. *Not a worker* is also possible. Corrections can be made at any time, also after a video has finished, and the history is kept.
4. The session view's **Workers in zones** table then shows, for each identified worker and zone: worker name and ID, camera, zone, whether the worker was assigned to that zone when the session started, visits, first entry, last exit, time in the zone and status (*Inside zone*, *Outside zone*, *Session ended*, or *Unknown: exit not recorded* when monitoring stopped while the session was open). The **Zone visits** list shows every visit, split where the person's identity was changed during it.

How the time is worked out (`sentinel/monitoring/attribution.py`, recalculated whenever the page refreshes, nothing extra is stored):

- A visit belongs to a worker only for the part covered by a confirmed identity. Time before a person is identified, or after the identity is removed, stays with *Person N* and is never given to a worker.
- When the same worker's visits to a zone overlap in time (for example, lost under one tracker number and found under another), the overlap is counted once.
- A visit still in progress counts up to the moment analysed so far ("so far"). A visit left open by an interrupted session counts up to the last saved moment and says that no exit was recorded.
- An entry marked *already inside when first seen* may have started earlier than shown; one marked *identity changed here* is when the identity starts, not when the person walked in.

**Time in a zone is presence in the zone's area, not working time.** It does not show whether the person was working, and no productivity figure is derived from it.

### Telling people apart, and keeping a worker's identity

- **Pictures:** Who is who shows a picture of the selected person (their largest box so far), so you can check that *Person 5* is really the worker before assigning. The runner keeps these in `outputs/live/session_<id>_people/`; deleting a session deletes them.
- **No body, no person:** with the pose model, a box counts as a person only when at least 3 of the 17 body points are found clearly (`MIN_BODY_POINTS` in `sentinel/vision/tracker.py`). Objects at the picture edge, shadows and many reflections are no longer listed as people.
- **Short sightings hidden:** people seen for less than 1 s (`SHORT_TRACK_S`) are listed under Who is who only when you tick *Show people seen for less than 1 s*.
- **Steadier numbers:** monitoring sessions use their own tracker settings (`sentinel/vision/trackers/video.yaml` and `live.yaml`): a person hidden for up to about 5 s keeps their number, and only confident boxes start a new person.
- **Identity carried over:** when an identified worker is lost and found again under a new number within 5 s, close to where they were last seen (`HANDOVER_GAP_S`, `HANDOVER_MAX_DISTANCE`), the new number gets the same identity, marked *(carried over)*. It is never carried when the match is ambiguous, onto a number you have already corrected or unassigned, or when the worker was in view as someone else at the same time. Correct it like any other identity.

### Worker activity

The session view's **Worker activity** table shows, per identified worker over all the numbers they were tracked under: the camera, the numbers, the visible time, and the time walking, standing, sitting or in an unknown posture. Periods of two numbers that overlap are counted once. Posture is how the body looked; it is not working time.

---

## Several zones and work regions

A camera can have **any number of zones**, drawn on the **Zones** page. Choose *➕ New zone* to add one; each zone has its own name, colour, work profile (*Hands-on*, *Machine tending* or *Computer work*), assigned workers and work regions, and is saved, edited and deleted on its own. Zones may overlap: each counts its own visits. An uploaded video is analysed with **all** the zones of the camera chosen for it on **Monitoring**; to give a video its own zones, add a camera without an address (*uploads only*) for it.

**Work regions** (database version 6) mark where the hands or the eyes are when someone works in a zone: the machine control panel, the machine door or loading area, the bench, the keyboard, a screen, a material or packing area. A zone is the floor (judged by the feet); a work region is drawn on the panel, bench top or keyboard in the picture, so it may lie outside the zone. To add one: select a saved zone, then under **Work regions** choose *➕ New work region*, name it, pick its kind, keep *Clicks on the picture draw this work region* on, and click its corners. Saving a zone or a region starts a new live session within a few seconds, like other zone changes.

Department to work profile: CNC milling and injection moulding → *Machine tending*; tool room, manual work, cutting and packing → *Hands-on*; design and programming → *Computer work*.

---

## Behaviour cues (rule-based)

From database version 6, every monitoring session also records what each tracked person **appears to be doing** over a few seconds, not just their posture (`sentinel/behaviour/`):

| Behaviour | Judged from |
|---|---|
| On a call (hand at ear) | One wrist held at the ear, above the shoulders, for at least half of the last 4 s (6 s live). A phone seen there raises the evidence. |
| Using a phone | A phone found in the person's hands at least twice, or once with the head bowed and a free hand in front of the body. |
| Talking with someone | Close to another person of similar size, both faces pointing at each other (or face to face along the camera's view, the one with their back to the camera in front), heads up, both not walking and neither with hands in a work region, for most of the window. No sound is used. |
| Moving | Walking (from the posture analysis), unless the hands stay in a work region for longer. |
| Hands at work area | A wrist inside a work region for at least a third of the window (and at least as long as any walking). |
| Facing work area | The face pointing at a work region for half the window, hands free. |
| Idle (no work cues) | Hands visible, work regions drawn, none of the above. |
| Unclear | Body or hands not visible enough, or no work regions drawn. |

How it works: the pose model's 17 body points give, for each picture, the head direction (from the nose, eyes and ears), a hand at the ear, a bowed head with a hand in front of the body, and wrists inside work regions. The **phone detector** (the COCO model's *cell phone* class, `yolov8n.pt`) runs only on a crop around a person whose pose suggests a phone, at most once per second per person, so it adds little computing time. One picture is never enough: a behaviour is decided over a window of a few seconds and must last 1.5 s before it replaces the previous one. Thresholds are in `config.py` under *Behaviour cues*.

On **Monitoring**, the session view shows **Behaviour cues** per person (and per identified worker), a summary as *Work cues*, *No work cues*, *In transit* and *Cannot tell*, and every **behaviour period** with its details (work region, conversation partner, phone checks). The labelled picture shows the behaviour after the posture, for example `Person 3 STANDING | PHONE CALL`, and outlines the work regions with dashed lines.

Behaviour shorter than about 2-3 s (a quick step back, a glance at a phone) is smoothed away by the window; a radio or phone held at the **mouth** is not recognised as a call (only a hand at the ear is), and a tablet is not recognised as a phone.

**These rules have not been validated on manufacturing-floor footage.** They describe what the body looked like, not output or productivity, and they can be wrong: a hand at the ear may be a scratch, two people at one bench may be working together, a phone held edge-on is often missed. Use them as pointers to check, and measure them on your own labelled footage (next section) before relying on them.

---

## Automatic objects and interactions

From database version 7, monitoring **finds objects by itself** and records **who interacts with which object, for how long, and what that looked like** (`sentinel/objects/`). No work regions or per-object rules are needed; drawn work regions still work, for things a detector does not find (a flat machine panel).

**Which objects:** the names in `sentinel/objects/objects.txt`, one per line (machines, hand tools, measuring instruments, benches and fixtures, material handling equipment, containers, materials and parts, computers, control panels, plant equipment, safety equipment, chairs). Edit the list freely; each name gets a category from keyword rules in `sentinel/objects/vocabulary.py`, and the category decides how an interaction is recognised and put into words.

**How objects are found:** YOLO-World (`yolov8s-worldv2.pt`), an open-vocabulary detector that looks for whatever names it is given, with no training. The whole picture is searched every 3 video seconds for uploaded videos and every 10 s for live cameras (machines and benches do not move), and the area around each person every 1.5 s for small objects in their hands. Sightings are merged into numbered objects (`CNC lathe machine #2`); an object counts once it is seen twice (or once with high confidence) and is forgotten after three searches without it, unless someone stands in front of it.

**How interactions are recognised** (one rule per kind of contact, for every object):

| Interaction | Judged from | Example |
|---|---|---|
| Hands on | A wrist on the object's box (the smallest one, so the keyboard and not the desk under it), for half of the last 3 s and at least 1 s. Not for things that are only watched (monitors, indicator lights, signs), and not when the person stands behind the object (their box ends above its bottom). | operating the CNC lathe machine, working at the workbench, typing on the keyboard |
| Holding | A small object (tool, instrument, part, box) found at a wrist in two hand searches in a row. | using the torque wrench, measuring with the vernier caliper, carrying the cardboard box |
| Sitting | A hip on a chair. | sitting on the chair |
| Looking at | The face pointing at a machine, control panel or computer, not walking. | looking at the computer monitor, watching the CNC milling machine |

An interaction ends 2 s after its cue was last seen. Thresholds are in `config.py` under *Automatic objects and interactions*.

**Where to see it:** the labelled picture outlines the objects (green while someone has their hands on them) and adds the interaction to the person's label, for example `Ravi STANDING | OPERATING THE CNC LATHE MACHINE` (a phone call or a conversation is shown instead when there is one). On **Monitoring**, the session view shows **What people did with objects** (each activity, how often, total time) per person and per identified worker, every **interaction period**, and every **object found** with how long it was in use and by whom. Detected objects also act as work regions for the behaviour cues, so *Hands at work area* and *Facing work area* work without drawing anything.

**Setting it up:**

1. Update the database to version 7 (stop the app and monitoring first; the command backs up the database):
   ```powershell
   python -m sentinel.storage.migrate "outputs\sentinel.db" --confirm-real
   ```
2. Build the object model for the list once (needs internet and `git`: ultralytics installs the CLIP package from GitHub and downloads the YOLO-World weights and the CLIP text model, about 400 MB together):
   ```powershell
   python -m sentinel.objects.prepare
   python -m sentinel.objects.prepare --test test.jpg   # optional: list what it finds in a picture
   ```
   The model is saved under `outputs/models/` and rebuilt when `objects.txt` changes. Copy that folder with the project to run on a PC without internet. Without this step, monitoring builds the model on its first search; if that fails, it falls back to the few objects the COCO model knows (keyboard, laptop, mouse, monitor, chair, scissors, knife, bottle, cup, book) and logs why.

   CLIP is listed in `requirements.txt` (installed from GitHub, so `git` must be installed before `pip install -r requirements.txt`). Model weights (`*.pt`) and `outputs/` are not in git: a fresh clone downloads the weights and builds the object model on the first run.

**Which detection is active:** the Monitoring page shows it under *Monitoring service*: green when YOLO-World is active, and a **warning that specialised manufacturing object detection is NOT active** when monitoring fell back to the COCO objects, with the reason and the command to fix it. The same warning is in `outputs/service.log`; the page reads `outputs/object_detector_status.json`, which monitoring writes when it loads the object model.

**Computing time:** a whole-picture search with YOLO-World takes much longer than the pose model on a CPU, which is why it runs only every few seconds; expect a short stall in the picture rate at each search on slow PCs. `yolov8s-worldv2.pt` is the smallest model; `-m-` or `-l-` find more but are slower. Lower `OBJECT_IMGSZ` or raise the search intervals in `config.py` if a live camera falls behind.

**Limits (read before relying on it):**
- **Not validated on manufacturing-floor footage.** Open-vocabulary detectors are weaker on rare industrial names than on everyday ones, and confuse similar names (MIG and TIG welding machine, ring spanner and socket wrench); the name shown is the model's best guess. Tiny items (washers, rivets, feeler gauges, sensors) are rarely found from a ceiling camera.
- The words describe the **kind of object and the kind of contact**, not the task: "operating the CNC lathe machine" means hands on the machine, not that a part was machined. Recognising actual tasks (loading a part, tightening a bolt) needs a model trained on labelled clips of your own work (Phase C's review labels are meant for that).
- Everything is judged in the 2-D picture: a hand in front of an object can look like a hand on it. The "behind it" check catches the common case, not every case.
- An object that is not in the list is never found (a tablet held in the hands is not; add "tablet" to the list if it matters).

---

## Ground truth and evaluation

The **Ground truth** page (`pages/5_Ground_Truth.py`, code in `sentinel/groundtruth/`) is where behaviour cues are checked against what people were really doing.

- A **dataset** is a folder under `datasets/` with a `dataset.json` (format described in `sentinel/groundtruth/dataset.py`). Video files are never put in git; uploaded ones go to the dataset's `videos/` folder.
- Every video must say **where it comes from**: *sample* (stock or demo clips), *public dataset* (research data; check its licence), or *manufacturing* (real footage from the plant). There is no default.
- For each video you can record the source, licence or permission, department, camera view and notes, draw its work regions, and add **labelled periods**: who (a name per person), what they were doing (*working, attending, moving, phone call, phone use, chatting, idle*; *other* and *not visible* are not scored), from and to, with a click on the person at the start time.
- **Evaluation** (button on the page, or `python -m sentinel.groundtruth.evaluate datasets/<name> [--frame-step 2]`) runs each video through the same pipeline as a monitoring session and compares the result with the labels every 0.5 s. It reports, **separately for each source kind**: accuracy when the system judged, coverage (how often it judged instead of saying *unclear*), the person not found by the tracker, recall and precision per label. Reports are written to `datasets/<name>/reports/` (not in git). A report without manufacturing footage says so at the top: *its results are not a validation on manufacturing activities*.

`datasets/samples/` holds a small development set: three short stock clips already in the project folder (a CNC operator, a control room, a staged corridor break-in), labelled by the AI assistant from inspected frames. It contains **no manufacturing footage**; it exists to exercise the pipeline. The rules were debugged on these same clips (a too-generous conversation rule and a misplaced work region were fixed after looking at them), so their results there are optimistic even as sample results. For real numbers, record footage at your stations (with the workers informed), add it as *manufacturing*, label at least a few minutes per department and behaviour, and run the evaluation.

Public datasets with related actions, as candidates (none were downloaded or checked here; confirm the exact class lists and licences first, several allow research use only): NTU RGB+D 120 (phone call, playing with a phone, typing on a keyboard), Kinetics (texting, talking on a phone), Charades (talking on a phone) and HMDB51 (talking). None of them show factory work, so they can help test the phone and conversation rules but not the work rules.

---

## Zone coordinates

Zone corners are stored as **normalized** coordinates, so they work for any video resolution:

- `x`: **0.0** = left edge, **1.0** = right edge
- `y`: **0.0** = **top** edge, **1.0** = **bottom** edge

Examples (one corner per line in the sidebar box):

```
# Right half of the frame
0.5, 0.0
1.0, 0.0
1.0, 1.0
0.5, 1.0
```

```
# Centre doorway
0.40, 0.30
0.60, 0.30
0.60, 0.90
0.40, 0.90
```

To change the **defaults** that load when the app starts, edit `config.py`.

---

## Configuration (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `DEFAULT_ZONES` | one restricted zone | Zones loaded when none are saved for the default camera. |
| `ALERT_ZONE_TYPES` | restricted, hazard | Zone types that raise events. |
| `DEFAULT_CAMERA` | `"Camera 1"` | Camera name used at start-up. |
| `DB_PATH` | `outputs/sentinel.db` | SQLite database file. |
| `LOITERING_THRESHOLD_S` | `10.0` | Default loitering threshold (video seconds). |
| `TRANSITION_FRAMES` | `3` | Consecutive processed frames needed to confirm entering or leaving. Filters jitter at the zone edge. Use `1` to react to every frame. |
| `LOST_TRACK_TIMEOUT_S` | `2.0` | A person inside the zone whose ID is not seen for this long is closed with an exit event (exit not observed). |
| `FALLBACK_FPS` | `25.0` | Used for timestamps only if a video does not report its FPS. |
| `SNAPSHOT_MAX_WIDTH` | `1280` | Snapshots wider than this are downscaled. |
| `SNAPSHOT_JPEG_QUALITY` | `85` | JPEG quality of snapshots. |
| `ALERT_DIR` | `outputs/alerts` | Where snapshots are saved. |

Restart the app after editing `config.py`.

---

## Outputs

- **Snapshots:** `outputs/alerts/run_<date>_<time>_<tag>/`, one JPEG per event, named like `EV-0001_RESTRICTED_AREA_ENTRY_id3_t12.4s.jpg`. Each image shows the annotated frame with a header bar (event type, ID, zone, video time). Each run uses a new folder.
- **Event history:** shown in the dashboard and downloadable as `ai_sentinel_events.csv`.
- **Uploaded videos:** saved in `videos/`.

The monitoring service deletes alert pictures older than 30 days (`SNAPSHOT_KEEP_DAYS` in `config.py`, 0 keeps all). The alerts themselves stay in the database. Uploaded videos are not deleted automatically.

---

## Testing

### Automated logic test (no video or model needed)

```powershell
python test_event_engine.py
```

This feeds simulated tracked people through the event engine and checks: one entry per visit, exit on leaving, re-entry, a single loitering event, timer reset, edge jitter, lost tracks, no-person frames and ignored detections.

```powershell
python tests/test_attribution.py
```

This checks worker zone time: identity splits within a visit, unidentified time never given to a worker, overlapping visits counted once, overlapping zones, and open, finished and interrupted sessions.

```powershell
python tests/test_people.py
```

This checks identity carry-over: which later tracker number continues an earlier one, and that a carried identity never overrides the operator, never carries "not a worker" and never makes one worker two people at once.

```powershell
python tests/test_behaviour.py
python tests/test_multizone.py
python tests/test_groundtruth.py
python tests/test_objects.py
```

These check the behaviour cue rules on synthetic body points (they pin the rules, not their accuracy on real footage); several independent zones with their own settings and work regions through storage, session copies and the zone engine, plus the version 6 migration; the ground-truth dataset format, person matching and scoring; and automatic objects and interactions with a fake detector (object categories and wording, merging sightings into objects, when an interaction starts and ends, holding, the version 7 migration and storage).

### Suggested manual checks

1. Use a fixed-camera clip where a person walks into an area, stays, leaves and returns.
2. Draw the zone over that area and start tracking.
3. Confirm: one entry alert with the correct ID, timestamp and snapshot; no duplicates while inside; an exit alert on leaving; a second entry on return.
4. Set the loitering threshold below the person's stay time and confirm exactly one `LOITERING` alert per visit.
5. Test a clip or section with nobody in view (no errors expected).
6. Compare event timestamps with your video player.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| `py -3.11` not found | Install Python 3.11 from python.org (tick *Add to PATH*) or check `py -0` for installed versions. |
| `ModuleNotFoundError` | The virtual environment is not active or the install is incomplete. Run `.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt`. |
| Very large download or CUDA packages being installed | Install PyTorch with the CPU command in step 3 **before** `requirements.txt`. |
| "Could not load the YOLO model" | The first run needs internet to download `yolov8n.pt`. Run the verification command in step 5 and check your connection or proxy. |
| Video won't play in the preview | Browsers support few codecs (AVI and some MOV often fail). Analysis still works because OpenCV reads the file. Converting to H.264 MP4 fixes playback. |
| "Invalid video" / "could not open" | The file is corrupt or uses an unsupported codec. Re-export it as H.264 MP4. |
| Clicking the zone image does nothing, or a note about `streamlit-image-coordinates` appears | Run `pip install -r requirements.txt` and restart the app. Meanwhile, edit the zone as text in the sidebar. |
| Start button is disabled | The zone polygon is invalid (needs at least 3 corners with values from 0 to 1). The sidebar explains the problem. |
| Processing is slow | Lower *Inference size*, raise *Process every Nth frame* (IDs become less stable), tick *Track people only*, or use a shorter or lower-resolution clip. |
| Changes to `config.py` or code are ignored | Stop the app with `Ctrl+C` and start it again. |
| Port already in use | Start with `streamlit run app.py --server.port 8502`. |

---

## Known limitations

- **CPU speed:** YOLOv8n on a laptop CPU is far slower than real time for high-resolution video. Expect a few to a few dozen processed frames per second, depending on the machine.
- **Tracking:** ByteTrack uses motion and box overlap only, with no appearance matching. IDs can switch when people cross or are hidden, and a person lost for longer than the tracker's buffer (about one second at 30 FPS) gets a **new ID**. The system does not re-identify people who leave and return, and "Unique IDs seen" is not a verified head count.
- **Detection:** YOLOv8n is the smallest model. It can miss small or distant people and produce false positives, especially for handbags and backpacks. Only the 9 COCO classes listed above are reported.
- **Zone logic:**
  - The feet position is estimated from the bounding box, and is less accurate when legs are hidden or the camera looks steeply down.
  - The zone is fixed in image coordinates, so it is meant for **fixed cameras**.
  - An ID switch inside the zone ends one visit and starts another, which resets the loitering timer.
  - A person first seen already inside the zone gets an entry event worded "first observed inside".
  - People still inside when the video ends do not get an exit event.
  - The app does not check for self-crossing polygons.
  - Time and movement are per track ID, so an ID switch splits a person's time and hides a movement.
- **Timestamps** are `frame index ÷ FPS`. They are accurate for constant-frame-rate CCTV footage but can drift on variable-frame-rate videos.
- **Zone editor:** corners are added by clicking, and you cannot drag existing corners. Use Undo or edit the numbers.
- **One browser session at a time:** the model and tracker are shared across sessions.
- **Activity:** posture comes from geometric rules, not a trained classifier. It is less reliable when legs are hidden, when the camera looks steeply down, or when it moves. Walking straight towards or away from the camera can be read as standing. The settings are in `config.py`.
- **Crews:** the camera cannot tell workers apart. Station figures belong to the assigned crew, and to a named person only where one worker is expected. Anyone standing in the zone is counted. "Active" describes presence and movement, not productivity.
- **Worker zone time:** identities are given per session. Every new live session (after a reconnection, at midnight or after a zone change) needs the workers identified again. Within a session, an identity is carried over only when the person is found again within a few seconds close to where they were lost; a person who comes back later or elsewhere gets a new number that stays unidentified until assigned. A carried-over identity can be wrong when another person steps into the same place at that moment: check *(carried over)* entries.
- **Behaviour cues:** rule-based and judged in the 2-D picture, so "facing" is only a rough estimate of where someone looks, poor from straight above. They need the wrists visible and work regions drawn; a moving camera makes the regions wrong. The phone detector was trained on everyday photos (COCO) and misses small or edge-on phones; it has no tablet class. Not validated on manufacturing-floor footage.
- **Scope:** AI Sentinel does **not** perform fall detection, unattended-object detection or face recognition. Loitering means continuous presence inside the zone, nothing more.

---

## Tech stack

Python 3.11 · OpenCV · Ultralytics YOLOv8n · ByteTrack · Streamlit · NumPy · Pandas · Pillow · streamlit-image-coordinates · PyTorch (CPU)
