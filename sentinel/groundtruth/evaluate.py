"""Score the behaviour cues against a labelled dataset.

    python -m sentinel.groundtruth.evaluate datasets/samples            every video of the dataset
    python -m sentinel.groundtruth.evaluate datasets/samples --video cnc_operator --frame-step 2

Each video runs through the same pipeline as a monitoring session (pose tracking, posture, behaviour
cues with the video's work regions, phone checks). Every labelled period is then sampled every
config.EVAL_STEP_S seconds: the labelled person is found among the tracked people (by the anchor at the
start of the period, then by following the track), and the system's behaviour at that moment is
compared with the label. "The system's behaviour" is the recorded behaviour period covering that moment,
which is what the Monitoring page shows (a period starts when its cue first appeared, so it is dated
back over the confirmation delay). Results:
- missed: the person was not found among the tracked people;
- unclear: the system declined to judge (not right, not wrong; it lowers coverage);
- right or wrong otherwise (dataset.SYSTEM_TO_TRUTH says which behaviour matches which label).

Results are reported per source kind (sample, public, manufacturing) and never pooled across kinds. A
report says plainly when it contains no manufacturing footage. Writes reports/<time>.json and .md into
the dataset folder.

A pipeline run is cached in reports/cache/ and reused while the video, its work regions, the frame step,
the behaviour settings and the analysis code are unchanged, so relabelling does not mean re-analysing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from sentinel import config
from sentinel.groundtruth.dataset import (
    SOURCE_KINDS,
    SOURCE_MANUFACTURING,
    SOURCE_SHORT,
    SYSTEM_TO_TRUTH,
    TRUTH_LABELS,
    UNSCORED,
    Dataset,
    DatasetError,
    Segment,
    Video,
    check_dataset,
    load_dataset,
)

MISSED = "missed"
UNCLEAR = "unclear"


@dataclass(frozen=True)
class Observation:
    """The tracked people in one analysed picture: track_id -> (box, behaviour)."""

    t: float
    tracks: dict[int, tuple[tuple[int, int, int, int], str | None]]


@dataclass(frozen=True)
class Run:
    """One pipeline run over a video: what was tracked, and the recorded behaviour periods."""

    observations: list[Observation]
    segments: dict[int, list[tuple[float, float, str]]]  # track_id -> (start_s, end_s, behaviour), in order
    width: int
    height: int

    def behaviour_at(self, track_id: int, t: float) -> str | None:
        """The behaviour period of the track covering t (the latest one at a boundary)."""
        found = None
        for start, end, behaviour in self.segments.get(track_id, []):
            if start <= t + 1e-6 and t <= end + 1e-6:
                found = behaviour
        return found


@dataclass(frozen=True)
class Scored:
    video_id: str
    source_kind: str
    subject: str
    t: float
    truth: str
    predicted: str  # a system behaviour, UNCLEAR or MISSED


# ---------- running the pipeline ----------
def observe_video(dataset: Dataset, video: Video, model, frame_step: int = 1, progress=None) -> Run:
    """Run the monitoring pipeline over one video."""
    import cv2

    from sentinel.activity.monitor import ActivityMonitor
    from sentinel.behaviour.monitor import BehaviourMonitor
    from sentinel.behaviour.phone import PhoneDetector
    from sentinel.behaviour.regions import WorkRegion
    from sentinel.monitoring.pipeline import process_frame
    from sentinel.vision.tracker import VIDEO_TRACKER_CONFIG, reset_tracking
    from sentinel.zones.engine import EventEngine

    path = dataset.resolve(video)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise DatasetError(f"{video.id}: the video {path} cannot be opened.")
    fps = capture.get(cv2.CAP_PROP_FPS) or config.FALLBACK_FPS
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    regions = [WorkRegion(f"r{i}", "", r.name, r.kind, tuple(r.points)) for i, r in enumerate(video.work_regions)]
    reset_tracking(model)
    engine = EventEngine([])
    monitor = ActivityMonitor()
    behaviour = BehaviourMonitor(regions, config.BEHAVIOUR_WINDOW_S, config.LOST_TRACK_TIMEOUT_S,
                                 PhoneDetector() if config.PHONE_DETECTION else None)
    observations: list[Observation] = []
    index = -1
    try:
        while capture.grab():
            index += 1
            if index % frame_step:
                continue
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                continue
            t = index / fps
            result = process_frame(frame, index, t, model, engine, monitor=monitor, tracker=VIDEO_TRACKER_CONFIG,
                                   behaviour=behaviour)
            current = behaviour.current()
            observations.append(Observation(t, {
                d["track_id"]: (tuple(d["bbox"]), current.get(d["track_id"]))
                for d in result.detections if d.get("track_id") is not None
            }))
            if progress is not None and frames > 0:
                progress(index / frames)
    finally:
        capture.release()
    segments: dict[int, list[tuple[float, float, str]]] = {}
    for segment in behaviour.segments:
        segments.setdefault(segment.track_id, []).append((segment.start_s, segment.end_s, segment.behaviour))
    return Run(observations, segments, width, height)


# ---------- run cache ----------
_CODE = ("behaviour", "activity", "monitoring/pipeline.py", "vision/tracker.py", "vision/trackers", "vision/detector.py")


def run_key(dataset: Dataset, video: Video, frame_step: int) -> str:
    """Changes whenever the result of observe_video could change."""
    path = dataset.resolve(video)
    stat = path.stat()
    code = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent
    for item in _CODE:
        target = root / item
        for file in sorted(target.rglob("*") if target.is_dir() else [target]):
            if file.is_file() and file.suffix in (".py", ".yaml"):
                code.update(file.read_bytes())
    settings = {name: getattr(config, name) for name in dir(config)
                if name.isupper() and isinstance(getattr(config, name), (int, float, str, bool))}
    material = json.dumps({
        "file": [stat.st_size, int(stat.st_mtime)],
        "regions": [[r.name, r.kind, r.points] for r in video.work_regions],
        "frame_step": frame_step,
        "settings": {k: v for k, v in settings.items() if not k.endswith(("_DIR", "_PATH", "LOG", "LOCK"))},
        "code": code.hexdigest(),
    }, sort_keys=True, default=str)
    return hashlib.sha256(material.encode()).hexdigest()[:20]


def _cache_file(dataset: Dataset, video: Video) -> Path:
    return dataset.folder / "reports" / "cache" / f"{video.id}.json"


def load_run(dataset: Dataset, video: Video, key: str) -> Run | None:
    try:
        data = json.loads(_cache_file(dataset, video).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("key") != key:
        return None
    observations = [Observation(t, {int(tid): (tuple(box), beh) for tid, box, beh in tracks}) for t, tracks in data["observations"]]
    segments = {int(tid): [tuple(item) for item in items] for tid, items in data["segments"].items()}
    return Run(observations, segments, data["width"], data["height"])


def save_run(dataset: Dataset, video: Video, key: str, run: Run) -> None:
    path = _cache_file(dataset, video)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "key": key, "width": run.width, "height": run.height,
        "observations": [[o.t, [[tid, list(box), beh] for tid, (box, beh) in o.tracks.items()]] for o in run.observations],
        "segments": {str(tid): items for tid, items in run.segments.items()},
    }), encoding="utf-8")


# ---------- matching and scoring (pure) ----------
def _nearest(observations: list[Observation], t: float, tolerance: float) -> Observation | None:
    if not observations:
        return None
    lo, hi = 0, len(observations) - 1
    while lo < hi:  # first observation at or after t
        mid = (lo + hi) // 2
        if observations[mid].t < t:
            lo = mid + 1
        else:
            hi = mid
    candidates = [observations[i] for i in (lo - 1, lo) if 0 <= i < len(observations)]
    best = min(candidates, key=lambda o: abs(o.t - t))
    return best if abs(best.t - t) <= tolerance else None


def _contains(box, x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _centre(box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def find_subject(observation: Observation, anchor: tuple[float, float] | None, width: int, height: int) -> int | None:
    """The track the anchor points at (the smallest box containing it, else the nearest box centre within
    half a box height). Without an anchor, the only person in the picture."""
    if anchor is None:
        return next(iter(observation.tracks)) if len(observation.tracks) == 1 else None
    x, y = anchor[0] * width, anchor[1] * height
    inside = [(tid, box) for tid, (box, _) in observation.tracks.items() if _contains(box, x, y)]
    if inside:
        return min(inside, key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]))[0]
    best, best_distance = None, float("inf")
    for tid, (box, _) in observation.tracks.items():
        cx, cy = _centre(box)
        distance = ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5
        if distance <= 0.5 * (box[3] - box[1]) and distance < best_distance:
            best, best_distance = tid, distance
    return best


def score_segment(
    video: Video, segment: Segment, run: Run, step_s: float = config.EVAL_STEP_S, tolerance_s: float = 0.5,
) -> list[Scored]:
    """Compare the system with one labelled period, every step_s seconds."""
    observations, width, height = run.observations, run.width, run.height
    scored: list[Scored] = []
    track: int | None = None
    last_box = None
    t = segment.start_s
    first = True
    while t < segment.end_s - 1e-9:
        observation = _nearest(observations, t, tolerance_s)
        predicted = MISSED
        if observation is not None:
            if first:
                track = find_subject(observation, segment.anchor, width, height)
            elif track not in observation.tracks and last_box is not None:
                cx, cy = _centre(last_box)  # lost: the person nearest to where they were last seen
                track = find_subject(observation, (cx / width, cy / height), width, height)
            if track in observation.tracks:
                last_box, live = observation.tracks[track]
                predicted = run.behaviour_at(track, t) or live or UNCLEAR
            first = False
        scored.append(Scored(video.id, video.source_kind, segment.subject, round(t, 3), segment.label, predicted))
        t += step_s
    return scored


def metrics(samples: list[Scored]) -> dict:
    """Counts, accuracy on judged samples, coverage, per-label recall and precision, confusion matrix.
    Labels 'other' and 'not visible' are not scored."""
    scored = [s for s in samples if s.truth not in UNSCORED]
    missed = [s for s in scored if s.predicted == MISSED]
    unclear = [s for s in scored if s.predicted == UNCLEAR]
    judged = [s for s in scored if s.predicted not in (MISSED, UNCLEAR)]
    right = [s for s in judged if SYSTEM_TO_TRUTH.get(s.predicted) == s.truth]
    per_label = {}
    for label in TRUTH_LABELS:
        if label in UNSCORED:
            continue
        mine = [s for s in scored if s.truth == label]
        if not mine:
            continue
        mine_judged = [s for s in mine if s.predicted not in (MISSED, UNCLEAR)]
        per_label[label] = {
            "samples": len(mine),
            "right": sum(1 for s in mine_judged if SYSTEM_TO_TRUTH.get(s.predicted) == label),
            "unclear": sum(1 for s in mine if s.predicted == UNCLEAR),
            "missed": sum(1 for s in mine if s.predicted == MISSED),
            "recall": _ratio(sum(1 for s in mine_judged if SYSTEM_TO_TRUTH.get(s.predicted) == label), len(mine)),
        }
    per_prediction = {}
    for behaviour in sorted({s.predicted for s in judged}):
        mine = [s for s in judged if s.predicted == behaviour]
        per_prediction[behaviour] = {
            "samples": len(mine),
            "precision": _ratio(sum(1 for s in mine if SYSTEM_TO_TRUTH.get(behaviour) == s.truth), len(mine)),
        }
    confusion: dict[str, dict[str, int]] = {}
    for s in scored:
        row = confusion.setdefault(s.truth, {})
        row[s.predicted] = row.get(s.predicted, 0) + 1
    return {
        "samples": len(scored),
        "not_scored": len(samples) - len(scored),
        "missed": len(missed),
        "unclear": len(unclear),
        "judged": len(judged),
        "right": len(right),
        "accuracy_when_judged": _ratio(len(right), len(judged)),
        "coverage": _ratio(len(judged), len(scored)),
        "per_label": per_label,
        "per_prediction": per_prediction,
        "confusion": confusion,
    }


def _ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def build_report(dataset: Dataset, samples: list[Scored], videos: list[dict], settings: dict) -> dict:
    kinds = sorted({s.source_kind for s in samples})
    has_manufacturing = SOURCE_MANUFACTURING in kinds
    return {
        "dataset": dataset.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_kinds": kinds,
        "contains_manufacturing_footage": has_manufacturing,
        "validation_statement": (
            "Includes manufacturing-floor footage; see the manufacturing results, which are reported separately."
            if has_manufacturing else
            "No manufacturing-floor footage was used. These results are NOT a validation of the behaviour cues on "
            "manufacturing activities; they only show how the rules behave on the sample or public clips listed."
        ),
        "settings": settings,
        "videos": videos,
        "by_source_kind": {kind: metrics([s for s in samples if s.source_kind == kind]) for kind in kinds},
        "by_video": {v["id"]: metrics([s for s in samples if s.video_id == v["id"]]) for v in videos},
        "samples": [asdict(s) for s in samples],
    }


def report_markdown(report: dict) -> str:
    def pct(value) -> str:
        return "—" if value is None else f"{value:.0%}"

    lines = [f"# Behaviour cue evaluation: dataset `{report['dataset']}`", "", f"Created {report['created']}.", ""]
    lines += [f"> **{report['validation_statement']}**", ""]
    lines += ["## Videos", "", "| Video | Source | Department | Labelled periods | Frames analysed |", "|---|---|---|---|---|"]
    for v in report["videos"]:
        lines.append(f"| {v['id']} | {SOURCE_SHORT.get(v['source_kind'], v['source_kind'])} | {v['department']} | "
                     f"{v['segments']} | {v.get('frames', '—')} |")
    for kind, m in report["by_source_kind"].items():
        lines += ["", f"## {SOURCE_SHORT.get(kind, kind)} footage", "", SOURCE_KINDS.get(kind, ""), ""]
        lines += [
            f"- Samples scored: {m['samples']} (every {report['settings']['step_s']:g} s of labelled time)",
            f"- Judged: {m['judged']} · unclear (declined): {m['unclear']} · person not found: {m['missed']}",
            f"- Right when judged: **{pct(m['accuracy_when_judged'])}** · coverage (judged / scored): {pct(m['coverage'])}",
            "",
            "| Label | Samples | Recall | Unclear | Not found |",
            "|---|---|---|---|---|",
        ]
        for label, row in m["per_label"].items():
            lines.append(f"| {label} | {row['samples']} | {pct(row['recall'])} | {row['unclear']} | {row['missed']} |")
        if m["per_prediction"]:
            lines += ["", "| System said | Samples | Precision |", "|---|---|---|"]
            for behaviour, row in m["per_prediction"].items():
                lines.append(f"| {behaviour} | {row['samples']} | {pct(row['precision'])} |")
    lines += ["", "Small sample counts make every percentage above very uncertain.", ""]
    return "\n".join(lines)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.BASE_DIR, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def evaluate(
    dataset: Dataset, video_ids: list[str] | None = None, frame_step: int = 1, model=None, log=print, use_cache: bool = True,
) -> dict:
    problems = check_dataset(dataset)
    if problems:
        raise DatasetError(" ".join(problems))
    chosen = [v for v in dataset.videos if not video_ids or v.id in video_ids]
    if not chosen:
        raise DatasetError("No videos to evaluate.")

    def pose_model():
        nonlocal model
        if model is None:
            from sentinel.vision.detector import POSE_MODEL_NAME, load_model

            local = config.BASE_DIR / POSE_MODEL_NAME
            model = load_model(str(local) if local.is_file() else POSE_MODEL_NAME)
        return model

    samples: list[Scored] = []
    videos: list[dict] = []
    for video in chosen:
        info = {"id": video.id, "source_kind": video.source_kind, "department": video.department,
                "segments": len(video.segments), "path": video.path}
        if not video.segments:
            log(f"{video.id}: no labelled periods, skipped")
            continue
        if not dataset.resolve(video).is_file():
            log(f"{video.id}: video file not found ({video.path}), skipped")
            info["skipped"] = "video file not found"
            videos.append(info)
            continue
        started = time.perf_counter()
        key = run_key(dataset, video, frame_step)
        run = load_run(dataset, video, key) if use_cache else None
        info["cached"] = run is not None
        if run is None:
            run = observe_video(dataset, video, pose_model(), frame_step)
            save_run(dataset, video, key, run)
        info["frames"] = len(run.observations)
        info["seconds"] = round(time.perf_counter() - started, 1)
        for segment in video.segments:
            samples += score_segment(video, segment, run)
        log(f"{video.id}: {len(run.observations)} pictures " + ("(cached run)" if info["cached"] else f"analysed in {info['seconds']:.0f} s"))
        videos.append(info)
    settings = {
        "frame_step": frame_step,
        "step_s": config.EVAL_STEP_S,
        "behaviour_window_s": config.BEHAVIOUR_WINDOW_S,
        "phone_detection": config.PHONE_DETECTION,
        "git_commit": _git_commit(),
    }
    return build_report(dataset, samples, [v for v in videos if "skipped" not in v], settings) | {
        "skipped_videos": [v for v in videos if "skipped" in v]
    }


def write_report(dataset: Dataset, report: dict) -> Path:
    folder = dataset.folder / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / datetime.now().strftime("%Y%m%d_%H%M%S")
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    stem.with_suffix(".md").write_text(report_markdown(report), encoding="utf-8")
    return stem.with_suffix(".md")


def latest_report(dataset_folder: Path) -> Path | None:
    """The newest report's JSON file."""
    reports = sorted((dataset_folder / "reports").glob("*.json"))
    return reports[-1] if reports else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="the dataset folder (with dataset.json)")
    parser.add_argument("--video", action="append", help="only this video id (may be repeated)")
    parser.add_argument("--frame-step", type=int, default=1, help="analyse every Nth frame (default 1)")
    parser.add_argument("--no-cache", action="store_true", help="analyse every video again, ignoring cached runs")
    args = parser.parse_args(argv)
    try:
        dataset = load_dataset(args.dataset)
        report = evaluate(dataset, args.video, max(1, args.frame_step), use_cache=not args.no_cache)
    except DatasetError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    path = write_report(dataset, report)
    print(report_markdown(report))
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
