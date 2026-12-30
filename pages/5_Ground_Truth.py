"""AI Sentinel: ground truth. Label what people in a video were really doing, and score the behaviour
cues against those labels (sentinel/groundtruth).

Every video says where it came from: a SAMPLE clip, a PUBLIC dataset, or real MANUFACTURING footage.
The evaluation reports each kind separately and states plainly when no manufacturing footage was used.
Datasets are folders under datasets/ (dataset.json); the video files themselves stay out of git.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    from streamlit_image_coordinates import streamlit_image_coordinates

    HAS_CLICK_CANVAS = True
except ImportError:
    streamlit_image_coordinates = None
    HAS_CLICK_CANVAS = False

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sentinel import config  # noqa: E402
from sentinel.groundtruth import dataset as gt  # noqa: E402
from sentinel.groundtruth.evaluate import latest_report, report_markdown  # noqa: E402
from sentinel.ui.theme import CUSTOM_CSS  # noqa: E402
from sentinel.ui.zone_editor import click_id, click_point, draw_region_editor  # noqa: E402
from sentinel.zones.geometry import polygon_to_pixels  # noqa: E402

CANVAS_WIDTH = 640
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "m4v"]
NEW_SUBJECT = "➕ New person"
REGION_COLOR = "#00E5E5"
SEGMENT_COLOR = (61, 220, 151)  # BGR

st.set_page_config(page_title="AI Sentinel: Ground truth", page_icon="🛡️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
st.title("Ground truth")
st.caption(
    "Label what people in a video were really doing, then measure how often the behaviour cues agree. "
    "Labels are your judgement from watching the video; the system never sees them while it analyses."
)
st.info(
    "**Where the footage comes from matters.** Mark each video as a *sample* clip (stock or demo footage), a "
    "*public dataset*, or real *manufacturing* footage from the plant. Results are reported separately for each, "
    "and results on sample or public clips are **not** a validation on manufacturing work."
)

state = st.session_state
state.setdefault("gt_version", 0)
state.setdefault("gt_anchor", None)
state.setdefault("gt_region_points", [])
state.setdefault("gt_last_click", None)
state.setdefault("gt_labelled_by", "")
if state.get("gt_notice"):
    level, text = state.gt_notice
    getattr(st, level)(text)
    state.gt_notice = None


def changed(level: str, text: str) -> None:
    state.gt_notice = (level, text)
    state.gt_version += 1
    st.rerun()


@st.cache_data(max_entries=64, show_spinner=False)
def video_info(path: str, mtime: float) -> dict | None:
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            return None
        fps = capture.get(cv2.CAP_PROP_FPS) or config.FALLBACK_FPS
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        return {"fps": fps, "duration": frames / fps if frames > 0 else 0.0,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        capture.release()


@st.cache_data(max_entries=48, show_spinner=False)
def video_frame(path: str, mtime: float, t: float) -> np.ndarray | None:
    capture = cv2.VideoCapture(path)
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = capture.read()
    finally:
        capture.release()
    return frame if ok and frame is not None else None


def known_videos() -> list[Path]:
    """Video files already on this PC that can be added without uploading."""
    found = []
    for folder in (BASE_DIR, BASE_DIR / "videos", config.UPLOAD_DIR):
        if folder.is_dir():
            found += [p for p in sorted(folder.iterdir()) if p.suffix.lower().lstrip(".") in VIDEO_TYPES]
    return found


def stored_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def fmt(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


# ---------- dataset ----------
folders = gt.list_datasets()
with st.expander("New dataset", expanded=not folders):
    with st.form(f"gt_new_dataset_{state.gt_version}"):
        new_name = st.text_input("Name", placeholder="plant_cnc_week1", help="Lower-case letters, digits, '-' or '_'.")
        new_description = st.text_area("Description", placeholder="What this set is for and where its videos come from.")
        if st.form_submit_button("Create dataset", type="primary"):
            try:
                created = gt.create_dataset(new_name, new_description)
            except (gt.DatasetError, OSError) as exc:
                st.error(str(exc))
            else:
                state.gt_dataset = created.name
                changed("success", f"Created dataset {created.name} in {created.folder}.")
if not folders:
    st.stop()

names = [folder.name for folder in folders]
if state.get("gt_dataset") not in names:
    state.gt_dataset = names[0]
dataset_name = st.selectbox("Dataset", names, key="gt_dataset")
try:
    dataset = gt.load_dataset(folders[names.index(dataset_name)])
except gt.DatasetError as exc:
    st.error(str(exc))
    st.stop()
if dataset.description:
    st.caption(dataset.description)

kinds = [v.source_kind for v in dataset.videos]
summary = " · ".join(f"{kinds.count(k)} {gt.SOURCE_SHORT[k].lower()}" for k in gt.SOURCE_KINDS if kinds.count(k))
if dataset.videos and gt.SOURCE_MANUFACTURING not in kinds:
    st.warning(f"{len(dataset.videos)} video(s): {summary}. This dataset has **no manufacturing footage**; its results "
               "cannot show how well the cues work on the factory floor.")
elif dataset.videos:
    st.caption(f"{len(dataset.videos)} video(s): {summary}.")


def save(message: str) -> None:
    try:
        gt.save_dataset(dataset)
    except (gt.DatasetError, OSError) as exc:
        st.error(str(exc))
    else:
        changed("success", message)


# ---------- videos ----------
if dataset.videos:
    st.dataframe(
        pd.DataFrame([
            {
                "Video": v.id,
                "Source": gt.SOURCE_SHORT.get(v.source_kind, v.source_kind),
                "Department": gt.DEPARTMENTS.get(v.department, v.department),
                "File found": "yes" if dataset.resolve(v).is_file() else "NO",
                "Labelled periods": len(v.segments),
                "Labelled time": fmt(sum(s.end_s - s.start_s for s in v.segments)),
                "People": len(v.subjects),
                "Work regions": len(v.work_regions),
            }
            for v in dataset.videos
        ]),
        hide_index=True, width="stretch",
    )

with st.expander("Add a video", expanded=not dataset.videos):
    with st.form(f"gt_add_video_{state.gt_version}"):
        files = known_videos()
        existing = st.selectbox("A video already on this PC", [None, *files],
                                format_func=lambda p: "—" if p is None else stored_path(p))
        upload = st.file_uploader("Or upload one (saved in the dataset's videos folder, not in git)", type=VIDEO_TYPES)
        video_id = st.text_input("Video id", help="Short and unique in the dataset: lower-case letters, digits, '-' or '_'.")
        source_kind = st.radio("Where does this footage come from?", list(gt.SOURCE_KINDS), index=None,
                               format_func=gt.SOURCE_KINDS.get)
        source = st.text_input("Source", placeholder="Camera 3 at the moulding hall, 2027-01-12 morning shift / stock site / dataset name")
        licence = st.text_input("Licence or permission", placeholder="Own footage, workers informed / CC BY 4.0 / unknown")
        department = st.selectbox("Department", list(gt.DEPARTMENTS), index=len(gt.DEPARTMENTS) - 1, format_func=gt.DEPARTMENTS.get)
        camera_view = st.text_input("Camera view", placeholder="High angle from the left of the machine, 4 m away")
        notes = st.text_area("Notes")
        if st.form_submit_button("Add video", type="primary"):
            if source_kind is None:
                st.error("Say where the footage comes from: sample, public dataset or manufacturing.")
            elif upload is None and existing is None:
                st.error("Choose a video on this PC or upload one.")
            else:
                try:
                    if upload is not None:
                        folder = dataset.folder / "videos"
                        folder.mkdir(parents=True, exist_ok=True)
                        target = folder / (re.sub(r"[^A-Za-z0-9._-]+", "_", Path(upload.name).name).strip("._") or "video.mp4")
                        target.write_bytes(upload.getbuffer())
                        path_text = stored_path(target)
                    else:
                        path_text = stored_path(existing)
                    dataset.videos.append(gt.Video(
                        id=video_id.strip().lower(), path=path_text, source_kind=source_kind, source=source.strip(),
                        licence=licence.strip(), department=department, camera_view=camera_view.strip(),
                        notes=notes.strip(), added_at=gt.now_text(),
                    ))
                except OSError as exc:
                    st.error(f"Could not store the video: {exc}")
                else:
                    state.gt_video = video_id.strip().lower()
                    save(f"Added video {video_id.strip().lower()}.")

if not dataset.videos:
    st.stop()

# ---------- one video ----------
st.divider()
ids = [v.id for v in dataset.videos]
if state.get("gt_video") not in ids:
    state.gt_video = ids[0]
video_id = st.selectbox("Video to label", ids, key="gt_video",
                        format_func=lambda i: f"{i} ({gt.SOURCE_SHORT.get(dataset.video(i).source_kind, '?')})")
video = dataset.video(video_id)
path = dataset.resolve(video)
st.caption(f"{gt.SOURCE_KINDS.get(video.source_kind, '')} · {video.source or 'source not given'} · "
           f"licence: {video.licence or 'not given'} · {video.path}")

info = video_info(str(path), path.stat().st_mtime) if path.is_file() else None
if info is None:
    st.warning(f"The video file {path} is not on this PC (video files are not kept in git). Labels can be read "
               "and deleted, but not added, until the file is there.")

anchor_key = (dataset.name, video.id)
if state.get("gt_anchor_for") != anchor_key:  # another video: forget the clicked point and corners
    state.gt_anchor_for, state.gt_anchor, state.gt_region_points = anchor_key, None, []

if info is not None:
    left, right = st.columns([3, 2], gap="large")
    with right:
        mode = st.radio("Clicks on the picture", ["Mark the person", "Draw a work region"], horizontal=True,
                        key=f"gt_mode_{video.id}")
        t = st.slider("Time in the video (s)", 0.0, max(0.1, round(info["duration"] - 0.05, 1)), 0.0, 0.1,
                      key=f"gt_time_{video.id}")
        if mode == "Mark the person":
            st.markdown("**Add a labelled period**")
            subjects = video.subjects
            pick = st.selectbox("Person", [*subjects, NEW_SUBJECT], key=f"gt_subject_{video.id}_{state.gt_version}",
                                help="One name per person in this video, e.g. operator, helper, visitor_1.")
            subject = st.text_input("New person's name", key=f"gt_subject_new_{video.id}") if pick == NEW_SUBJECT else pick
            label = st.selectbox("What they were doing", list(gt.TRUTH_LABELS), format_func=gt.TRUTH_LABELS.get,
                                 key=f"gt_label_{video.id}")
            start_key, end_key = f"gt_start_{video.id}", f"gt_end_{video.id}"
            state.setdefault(start_key, 0.0)
            state.setdefault(end_key, round(min(info["duration"], 5.0), 1))
            b1, b2 = st.columns(2)
            if b1.button("Start = current time", width="stretch", key=f"gt_set_start_{video.id}"):
                state[start_key] = t
                st.rerun()
            if b2.button("End = current time", width="stretch", key=f"gt_set_end_{video.id}"):
                state[end_key] = t
                st.rerun()
            c1, c2 = st.columns(2)
            start = c1.number_input("From (s)", min_value=0.0, step=0.1, format="%.1f", key=start_key)
            end = c2.number_input("To (s)", min_value=0.0, step=0.1, format="%.1f", key=end_key)
            anchor = state.gt_anchor
            st.caption(
                f"Person marked at ({anchor[0]:.3f}, {anchor[1]:.3f})." if anchor else
                "Move the slider to the start time and click the person in the picture, so the evaluation knows "
                "who is meant. Without a mark, the video must show only one person then."
            )
            labelled_by = st.text_input("Labelled by", key="gt_labelled_by")
            note = st.text_input("Note", key=f"gt_note_{video.id}_{state.gt_version}")
            if st.button("Add period", type="primary", width="stretch", key=f"gt_add_{video.id}"):
                if not (subject or "").strip():
                    st.error("Name the person.")
                elif anchor is not None and abs(t - start) > 0.6:
                    st.error("The person was marked at another time than the start. Move the slider to the start "
                             "time and click the person again.")
                else:
                    video.segments.append(gt.Segment(
                        re.sub(r"\s+", "_", subject.strip().lower()), label, round(start, 2), round(end, 2),
                        anchor, labelled_by.strip(), note.strip(),
                    ))
                    video.segments.sort(key=lambda s: (s.subject, s.start_s))
                    state.gt_anchor = None
                    save(f"Added {label} for {subject.strip()} from {start:.1f} to {end:.1f} s.")
        else:
            st.markdown("**Work regions of this video**")
            st.caption("Draw where the hands or eyes are during the work (panel, bench, keyboard), as on the Zones page. "
                       "They are used only when this video is evaluated.")
            r_name = st.text_input("Region name", key=f"gt_region_name_{video.id}_{state.gt_version}")
            r_kind = st.selectbox("Kind", list(config.WORK_REGION_KINDS), format_func=config.WORK_REGION_KINDS.get,
                                  key=f"gt_region_kind_{video.id}")
            points = state.gt_region_points
            st.caption(f"{len(points)} corner(s). Click the picture to add corners in order (at least 3).")
            u, c = st.columns(2)
            if u.button("↩ Undo corner", disabled=not points, width="stretch", key=f"gt_region_undo_{video.id}"):
                state.gt_region_points = points[:-1]
                st.rerun()
            if c.button("✖ Clear corners", disabled=not points, width="stretch", key=f"gt_region_clear_{video.id}"):
                state.gt_region_points = []
                st.rerun()
            if st.button("Save work region", type="primary", width="stretch", disabled=len(points) < 3,
                         key=f"gt_region_save_{video.id}"):
                if not r_name.strip():
                    st.error("Name the work region.")
                else:
                    video.work_regions.append(gt.Region(" ".join(r_name.split()), r_kind, list(points)))
                    state.gt_region_points = []
                    save(f"Saved work region {r_name.strip()}.")
            if video.work_regions:
                gone = st.selectbox("Delete a work region", [None, *range(len(video.work_regions))],
                                    format_func=lambda i: "—" if i is None else video.work_regions[i].name,
                                    key=f"gt_region_del_pick_{video.id}_{state.gt_version}")
                if gone is not None and st.button("Delete work region", key=f"gt_region_del_{video.id}"):
                    removed = video.work_regions.pop(gone)
                    save(f"Deleted work region {removed.name}.")

    with left:
        frame = video_frame(str(path), path.stat().st_mtime, t)
        if frame is None:
            st.warning("No picture at this time.")
        else:
            canvas_w = min(CANVAS_WIDTH, frame.shape[1])
            canvas_h = max(1, round(frame.shape[0] * canvas_w / frame.shape[1]))
            canvas = cv2.resize(frame, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)
            regions = [{"id": i, "name": r.name, "color": REGION_COLOR, "points": r.points}
                       for i, r in enumerate(video.work_regions)]
            drawing = mode == "Draw a work region"
            if drawing:
                regions.append({"id": "draft", "name": "new region", "color": "#FFC800", "points": state.gt_region_points})
            draw_region_editor(canvas, regions, "draft" if drawing else None, show_corners=drawing)
            for segment in video.segments:  # who is labelled at this moment, marked where they started
                if segment.anchor is not None and segment.start_s <= t < segment.end_s:
                    x, y = polygon_to_pixels([segment.anchor], canvas_w, canvas_h)[0]
                    cv2.circle(canvas, (int(x), int(y)), 7, SEGMENT_COLOR, 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"{segment.subject}: {segment.label}", (int(x) + 10, int(y) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, SEGMENT_COLOR, 2, cv2.LINE_AA)
            if state.gt_anchor is not None and not drawing:
                x, y = polygon_to_pixels([state.gt_anchor], canvas_w, canvas_h)[0]
                cv2.drawMarker(canvas, (int(x), int(y)), (0, 200, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            picture = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            if HAS_CLICK_CANVAS:
                click = streamlit_image_coordinates(picture, width=canvas_w, key=f"gt_canvas_{video.id}")
                if click is not None and click_id(click) != state.gt_last_click:
                    state.gt_last_click = click_id(click)
                    point = click_point(click, canvas_w, canvas_h)
                    if drawing:
                        state.gt_region_points = [*state.gt_region_points, point]
                    else:
                        state.gt_anchor = point
                    st.rerun()
            else:
                st.image(picture)
                st.info("Clicking needs the 'streamlit-image-coordinates' package.")
            st.caption(f"{fmt(t)} of {fmt(info['duration'])}. Green circles: people labelled at this moment "
                       "(where they were at the start of their period).")

# ---------- labelled periods ----------
st.markdown("**Labelled periods**")
if not video.segments:
    st.caption("None yet.")
else:
    st.dataframe(
        pd.DataFrame([
            {"#": i, "Person": s.subject, "Label": s.label, "From": fmt(s.start_s), "To": fmt(s.end_s),
             "Marked": "yes" if s.anchor else "no", "By": s.labelled_by, "Note": s.note}
            for i, s in enumerate(video.segments)
        ]),
        hide_index=True, width="stretch",
    )
    doomed = st.multiselect("Delete periods", list(range(len(video.segments))), key=f"gt_del_{video.id}_{state.gt_version}",
                            format_func=lambda i: f"#{i} {video.segments[i].subject} {video.segments[i].label} "
                                                  f"{fmt(video.segments[i].start_s)}")
    if doomed and st.button(f"Delete {len(doomed)} period(s)", key=f"gt_del_btn_{video.id}"):
        video.segments = [s for i, s in enumerate(video.segments) if i not in set(doomed)]
        save(f"Deleted {len(doomed)} period(s).")

with st.expander("Video details"):
    with st.form(f"gt_details_{video.id}_{state.gt_version}"):
        kind = st.radio("Where does this footage come from?", list(gt.SOURCE_KINDS),
                        index=list(gt.SOURCE_KINDS).index(video.source_kind) if video.source_kind in gt.SOURCE_KINDS else None,
                        format_func=gt.SOURCE_KINDS.get)
        source = st.text_input("Source", value=video.source)
        licence = st.text_input("Licence or permission", value=video.licence)
        department = st.selectbox("Department", list(gt.DEPARTMENTS), index=list(gt.DEPARTMENTS).index(video.department),
                                  format_func=gt.DEPARTMENTS.get)
        camera_view = st.text_input("Camera view", value=video.camera_view)
        notes = st.text_area("Notes", value=video.notes)
        if st.form_submit_button("Save details"):
            video.source_kind, video.source, video.licence = kind or "", source.strip(), licence.strip()
            video.department, video.camera_view, video.notes = department, camera_view.strip(), notes.strip()
            save(f"Saved the details of {video.id}.")
    sure = st.checkbox(f"Remove {video.id} and its labels from the dataset (the video file is kept)",
                       key=f"gt_remove_sure_{video.id}")
    if st.button("Remove video", disabled=not sure, key=f"gt_remove_{video.id}"):
        dataset.videos = [v for v in dataset.videos if v.id != video.id]
        save(f"Removed {video.id} from the dataset.")

# ---------- evaluation ----------
st.divider()
st.subheader("Evaluation")
st.caption("Runs every labelled video through the monitoring pipeline (pose, behaviour cues, phone checks) and compares "
           "the result with the labels every 0.5 s. On this PC that takes about as long as analysing the videos. "
           f"From a terminal: `python -m sentinel.groundtruth.evaluate {stored_path(dataset.folder)}`")
step_col, run_col = st.columns([1, 2])
frame_step = step_col.number_input("Analyse every Nth frame", 1, 10, 2, key="gt_eval_step")
process = state.get("gt_eval_process")
running = process is not None and process.poll() is None
if running:
    run_col.info("The evaluation is running. Refresh the page in a minute to see the report.")
elif run_col.button("Run the evaluation", type="primary"):
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    state.gt_eval_process = subprocess.Popen(
        [sys.executable, "-m", "sentinel.groundtruth.evaluate", str(dataset.folder), "--frame-step", str(int(frame_step))],
        cwd=BASE_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
    )
    st.rerun()
elif process is not None and process.returncode:
    run_col.error("The last evaluation stopped with an error. Run it from a terminal to see why.")

report_file = latest_report(dataset.folder)
if report_file is None:
    st.caption("No report yet.")
else:
    report = json.loads(report_file.read_text(encoding="utf-8"))
    (st.success if report["contains_manufacturing_footage"] else st.warning)(report["validation_statement"])
    with st.expander(f"Latest report ({report_file.stem})", expanded=True):
        st.markdown(report_markdown(report))
        if report.get("skipped_videos"):
            st.caption("Skipped: " + ", ".join(f"{v['id']} ({v['skipped']})" for v in report["skipped_videos"]))
