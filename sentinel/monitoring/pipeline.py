"""Frame-processing pipeline for AI Sentinel: read, track, evaluate zones, annotate.

No Streamlit imports: process_video() serves the web app, process_frame() also the live service.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from sentinel.activity.monitor import ActivityMonitor
from sentinel.activity.posture import WALKING
from sentinel.behaviour.monitor import BehaviourMonitor
from sentinel.behaviour.regions import draw_regions
from sentinel.vision.detector import DEFAULT_CONFIDENCE, DEFAULT_IMGSZ, draw_detections
from sentinel.zones.engine import EventEngine, SecurityEvent
from sentinel.vision.tracker import TRACKER_CONFIG, reset_tracking, track_objects
from sentinel.vision.video import VideoProcessingError

if TYPE_CHECKING:  # pragma: no cover
    from ultralytics import YOLO

    from sentinel.objects.watcher import ObjectWatcher


@dataclass
class FrameResult:
    """Everything produced by one processed frame."""

    frame_idx: int
    timestamp_s: float  # VIDEO time (frame index / fps), not processing time
    annotated_bgr: np.ndarray
    detections: list[dict]
    new_events: list[SecurityEvent]
    infer_ms: float


def process_frame(
    frame: np.ndarray,
    frame_idx: int,
    timestamp_s: float,
    model: "YOLO",
    engine: EventEngine,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
    monitor: ActivityMonitor | None = None,
    labels: dict[int, str] | None = None,
    tracker: str = TRACKER_CONFIG,
    behaviour: BehaviourMonitor | None = None,
    objects: "ObjectWatcher | None" = None,
) -> FrameResult:
    """Track, evaluate and annotate one picture. Call in time order for each camera or video.
    labels: track_id -> the assigned worker's name, drawn instead of the track number.
    behaviour: judges behaviour cues (phone, talking, hands at work); it needs a pose model and sees
    the picture before anything is drawn on it.
    objects: finds objects and who interacts with them; it also sees the clean picture, and its objects
    become work regions for behaviour."""
    started = time.perf_counter()
    detections = track_objects(model, frame, conf, imgsz, tracker)
    infer_ms = (time.perf_counter() - started) * 1000.0

    if labels:
        for det in detections:
            if det.get("track_id") in labels:
                det["name"] = labels[det["track_id"]]

    if monitor is not None:  # like the zone counts, labels show the previous frame's state
        activities = monitor.current()
        for det in detections:
            if det["track_id"] in activities:
                det["activity"] = activities[det["track_id"]][0]

    walking = None
    if monitor is not None:
        walking = {tid: state[0] == WALKING for tid, state in monitor.current().items()}
    if objects is not None:  # before drawing: object searches look at the clean picture
        objects.update(frame, detections, timestamp_s, walking)
        interactions = objects.picture_labels()
        for det in detections:
            if det.get("track_id") in interactions:
                det["interaction"] = interactions[det["track_id"]]
        if behaviour is not None:
            behaviour.set_object_regions(objects.work_regions())

    if behaviour is not None:  # before drawing: phone checks look at the clean picture
        behaviour.update(frame, detections, timestamp_s, monitor.current() if monitor is not None else None)
        behaviours = behaviour.current()
        for det in detections:
            if det.get("track_id") in behaviours:
                det["behaviour"] = behaviours[det["track_id"]]

    background = engine.draw_zones(frame)
    if behaviour is not None and behaviour.regions:
        draw_regions(background, behaviour.regions)  # the drawn ones; objects are drawn by the watcher
    if objects is not None:
        objects.draw(background)
    annotated = draw_detections(background, detections)  # labels stay on top
    new_events = engine.update(detections, timestamp_s, annotated)
    if monitor is not None:
        monitor.update(detections, timestamp_s, frame.shape[0])
    return FrameResult(frame_idx, timestamp_s, annotated, detections, new_events, infer_ms)


def process_video(
    video_path: str | Path,
    model: "YOLO",
    engine: EventEngine,
    fps: float,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
    frame_step: int = 1,
    monitor: ActivityMonitor | None = None,
) -> Iterator[FrameResult]:
    """Yield one FrameResult per processed frame. A monitor needs a pose model.

    Wrap the generator in contextlib.closing() so the video is released at once when the
    caller stops early.
    """
    reset_tracking(model)  # every run starts with a clean tracker (IDs restart at 1)
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError("Could not open the video for processing.")
        frame_idx = -1
        while cap.grab():  # False at the end of the video or on a read failure
            frame_idx += 1
            if frame_idx % frame_step:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue

            yield process_frame(
                frame, frame_idx, frame_idx / fps, model, engine, conf, imgsz, monitor
            )
    finally:
        cap.release()
