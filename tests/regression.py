"""Regression check for the analysis pipeline.

Runs sample videos through detection, tracking, zones, activity and station logic without the web
app, and compares the results with a stored baseline. Every refactoring step must reproduce the
baseline, except for sections that the step is meant to change.

Usage (from the project folder, with the virtual environment):
    python tests/regression.py record            store the current results as the baseline
    python tests/regression.py check             compare with the baseline; exit code 1 on differences
    python tests/regression.py check --skip events,stations
                                                 ignore sections a step is expected to change
    python tests/regression.py check --case factory_pose
                                                 run one case only

Results are written to tests/baseline/<case>.json (record) or tests/baseline/current/<case>.json (check).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

# ---- project imports (the only part to adjust when modules move) ----
from sentinel import config  # noqa: E402
from sentinel.activity.posture import ActivityMonitor, summarize_people, summarize_zone_activity  # noqa: E402
from sentinel.vision.detector import MODEL_NAME, POSE_MODEL_NAME, load_model  # noqa: E402
from sentinel.zones.engine import EventEngine, ZoneDef  # noqa: E402
from sentinel.monitoring.pipeline import process_video  # noqa: E402
from sentinel.vision.video import get_video_metadata  # noqa: E402
from sentinel.workforce import Schedule, StationMonitor, join_visits  # noqa: E402
from sentinel.zones.analytics import find_movements, summarize_zones  # noqa: E402

BASELINE_DIR = ROOT / "tests" / "baseline"
VIDEOS = ROOT / "videos"

# Zones that make every code path run on the sample videos: they overlap, and they cover a
# workstation (station rules), a restricted area (entry, exit, loitering) and a walkway.
ZONES = [
    {
        "name": "Bench",
        "type": "workstation",
        "points": [(0.0, 0.35), (0.55, 0.35), (0.55, 1.0), (0.0, 1.0)],
        "color": "#3DDC97",
        "loiter_s": 10.0,
        "inactive_s": 4.0,
        "unattended_s": 3.0,
        "work_type": "machine",
        "crew_size": 2,
    },
    {
        "name": "Restricted A",
        "type": "restricted",
        "points": [(0.45, 0.30), (1.0, 0.30), (1.0, 1.0), (0.45, 1.0)],
        "color": "#FF4D6A",
        "loiter_s": 3.0,
        "inactive_s": 0.0,
        "unattended_s": 0.0,
        "work_type": "machine",
        "crew_size": 1,
    },
    {
        "name": "Walkway",
        "type": "walkway",
        "points": [(0.0, 0.75), (1.0, 0.75), (1.0, 1.0), (0.0, 1.0)],
        "color": "#00B4FF",
        "loiter_s": 10.0,
        "inactive_s": 0.0,
        "unattended_s": 0.0,
        "work_type": "tools",
        "crew_size": 1,
    },
]

CASES = {
    "factory_pose": {"video": "ba8cc39882_factory_video.mp4", "model": "pose", "frame_step": 1},
    "test1_pose": {"video": "93c806b844_test1.mp4", "model": "pose", "frame_step": 2},
    "mall_pose": {"video": "bcea90e353_mall_video.mp4", "model": "pose", "frame_step": 3},
    "mall_detect": {"video": "bcea90e353_mall_video.mp4", "model": "detect", "frame_step": 3},
}
CONFIDENCE = 0.35
IMGSZ = 640

SECTIONS = ("frames", "visits", "events", "snapshots", "activity", "stations", "summaries")


def _r(value, digits: int = 4):
    """Round floats (recursively) so tiny numerical noise cannot hide real differences."""
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, digits)
    if isinstance(value, dict):
        return {str(k): _r(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_r(v, digits) for v in value]
    if isinstance(value, np.generic):
        return _r(value.item(), digits)
    return value


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def run_case(name: str, spec: dict, models: dict) -> dict:
    video = VIDEOS / spec["video"]
    meta = get_video_metadata(video)
    fps = meta["fps"] or config.FALLBACK_FPS
    model = models[spec["model"]]
    zones = [ZoneDef.from_settings(f"z{i}", zone) for i, zone in enumerate(ZONES)]
    with tempfile.TemporaryDirectory() as snapshot_dir:
        engine = EventEngine(zones, config.TRANSITION_FRAMES, config.LOST_TRACK_TIMEOUT_S, snapshot_dir)
        monitor = ActivityMonitor() if spec["model"] == "pose" else None
        stations = StationMonitor(engine, monitor, Schedule())
        frames = []
        started = time.perf_counter()
        last_t = 0.0
        results = process_video(
            video, model, engine, fps, CONFIDENCE, IMGSZ, False, spec["frame_step"], monitor, stations
        )
        with closing(results):
            for result in results:
                detections = [
                    [d["label"], d["track_id"], list(d["bbox"]), round(d["confidence"], 4), d.get("activity")]
                    for d in result.detections
                ]
                frames.append(
                    [
                        result.frame_idx,
                        round(result.timestamp_s, 4),
                        len(result.detections),
                        _digest(json.dumps(detections).encode()),
                        _digest(result.annotated_bgr.tobytes()),
                        [e.event_id for e in result.new_events],
                    ]
                )
                last_t = result.timestamp_s
        elapsed = time.perf_counter() - started
        engine.finalize(last_t)

        snapshots = []
        for event in engine.events:
            if event.snapshot_path:
                path = Path(event.snapshot_path)
                snapshots.append([path.name, _digest(path.read_bytes())])

        names = {zone.zone_id: zone.name for zone in engine.zones}
        output = {
            "case": name,
            "spec": spec,
            "video": {"fps": fps, "frames": meta["frame_count"], "size": [meta["width"], meta["height"]]},
            "frames": frames,
            "visits": [
                [
                    v.visit_no, v.track_id, v.zone_name, v.zone_type, v.entry_s, v.exit_s, v.end_reason,
                    v.appeared_inside, v.first_box and list(v.first_box), v.last_box and list(v.last_box),
                ]
                for v in engine.visits
            ],
            "events": [
                [e.event_id, e.event_type, e.track_id, e.zone_name, e.timestamp_s, e.description]
                for e in engine.events
            ],
            "snapshots": snapshots,
            "activity": {
                "segments": [
                    [s.segment_no, s.track_id, s.activity, s.start_s, s.end_s, s.inactive_s]
                    for s in (monitor.segments if monitor else [])
                ],
                "motion": [[m.track_id, m.state, m.start_s, m.end_s] for m in (monitor.motion if monitor else [])],
            },
            "stations": [
                {
                    "zone": s.zone.name,
                    "period": s.period,
                    "present": s.present,
                    "active": s.active,
                    "idle": s.idle,
                    "unclear": s.unclear,
                    "active_s": s.active_s,
                    "idle_s": s.idle_s,
                    "unclear_s": s.unclear_s,
                    "away_s": s.away_s,
                    "expected_s": s.expected_s,
                }
                for s in stations.status(last_t)
            ],
            "summaries": {
                "zones": summarize_zones(engine.zones, engine.visits, last_t),
                "presences": [
                    [p.visit_no, p.track_ids, p.zone_name, p.entry_s, p.exit_s, p.end_reason]
                    for p in join_visits(engine.visits)
                ],
                "movements": [
                    [m.track_id, names[m.from_zone_id], names[m.to_zone_id], m.left_s, m.arrived_s]
                    for m in find_movements(engine.visits)
                ],
                "people": summarize_people(monitor.segments) if monitor else [],
                "zone_activity": summarize_zone_activity(monitor.segments, engine.visits, last_t) if monitor else {},
            },
        }
    output = _r(output)
    output["elapsed_s"] = round(elapsed, 1)  # informative only, never compared
    return output


def compare(name: str, old, new, skip: set[str]) -> list[str]:
    problems = []
    for section in SECTIONS:
        if section in skip:
            continue
        if old.get(section) != new.get(section):
            problems.append(f"{name}: section '{section}' differs ({_first_difference(old.get(section), new.get(section))})")
    return problems


def _first_difference(old, new, path: str = "") -> str:
    if type(old) is not type(new):
        return f"{path or 'value'}: {type(old).__name__} -> {type(new).__name__}"
    if isinstance(old, dict):
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                return _first_difference(old.get(key), new.get(key), f"{path}.{key}")
    elif isinstance(old, list):
        if len(old) != len(new):
            return f"{path or 'list'}: length {len(old)} -> {len(new)}"
        for index, (a, b) in enumerate(zip(old, new)):
            if a != b:
                return _first_difference(a, b, f"{path}[{index}]")
    return f"{path or 'value'}: {str(old)[:120]} -> {str(new)[:120]}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("record", "check"))
    parser.add_argument("--case", action="append", choices=sorted(CASES), help="run only this case (repeatable)")
    parser.add_argument("--skip", default="", help="comma-separated sections to ignore when checking")
    args = parser.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    unknown = skip - set(SECTIONS)
    if unknown:
        parser.error(f"unknown sections: {', '.join(sorted(unknown))}")

    names = args.case or list(CASES)
    needed = {CASES[name]["model"] for name in names}
    models = {}
    if "pose" in needed:
        models["pose"] = load_model(POSE_MODEL_NAME)
    if "detect" in needed:
        models["detect"] = load_model(MODEL_NAME)

    out_dir = BASELINE_DIR if args.mode == "record" else BASELINE_DIR / "current"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for name in names:
        result = run_case(name, CASES[name], models)
        (out_dir / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(
            f"{name}: {len(result['frames'])} frames, {len(result['visits'])} visits, "
            f"{len(result['events'])} events, {len(result['activity']['segments'])} activity segments "
            f"({result['elapsed_s']} s)"
        )
        if args.mode == "check":
            baseline_file = BASELINE_DIR / f"{name}.json"
            if not baseline_file.is_file():
                problems.append(f"{name}: no baseline; run 'record' first")
                continue
            problems += compare(name, json.loads(baseline_file.read_text(encoding="utf-8")), result, skip)

    if args.mode == "record":
        print(f"Baseline stored in {out_dir}")
        return 0
    if problems:
        print("REGRESSION CHECK FAILED")
        for problem in problems:
            print(" -", problem)
        return 1
    print("Regression check passed" + (f" (ignored: {', '.join(sorted(skip))})" if skip else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
