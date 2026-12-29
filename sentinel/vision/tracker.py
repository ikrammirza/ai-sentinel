"""ByteTrack person tracking for AI Sentinel (Phase 3).

Wraps Ultralytics' built-in tracking: model.track(..., persist=True, tracker=...). Monitoring sessions use
AI Sentinel's ByteTrack settings in trackers/video.yaml and trackers/live.yaml.
No Streamlit imports, so it can be reused by later phases.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sentinel.vision.detector import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    DEVICE,
    TARGET_CLASSES,
    DetectorError,
)

if TYPE_CHECKING:  # pragma: no cover
    from ultralytics import YOLO

TRACKER_CONFIG = "bytetrack.yaml"  # Ultralytics' default settings
# AI Sentinel's settings for monitoring sessions (see the files for what differs from the default).
VIDEO_TRACKER_CONFIG = str(Path(__file__).resolve().parent / "trackers" / "video.yaml")
LIVE_TRACKER_CONFIG = str(Path(__file__).resolve().parent / "trackers" / "live.yaml")
PERSON_CLASS_ID = 0

# ByteTrack needs low-confidence boxes for its second association stage (this is how
# it keeps an ID alive when a person's score dips during partial occlusion). The model
# therefore runs at this low threshold, and the user's confidence threshold is applied
# afterwards as a display/counting filter.
TRACK_MIN_CONFIDENCE = 0.10

# With the pose model, a box counts as a person only when at least MIN_BODY_POINTS of the 17 body
# points are found with BODY_POINT_CONF or more. Objects at the picture edge and reflections that the
# detector takes for people have none (measured: 0 points for such boxes, 6 or more for real people,
# also when sitting or half hidden). The tracker still sees these boxes; they are only not reported.
MIN_BODY_POINTS = 3
BODY_POINT_CONF = 0.5


class TrackingError(DetectorError):
    """Raised when tracking inference fails."""


def _id_counter():
    """Ultralytics keeps ONE person-ID counter for all trackers in the process."""
    from ultralytics.trackers.basetrack import BaseTrack

    return BaseTrack


def reset_tracking(model: "YOLO", restart_ids: bool = True) -> None:
    """Forget all existing tracks so the next run starts again from ID 1. Use restart_ids=False
    when other cameras are being tracked in the same process.

    Best effort and safe to call before the first track() call. The tracker object is
    reset in place: rebuilding the predictor would register Ultralytics' tracking
    callbacks a second time and make the tracker update twice per frame.
    """
    last_id = _id_counter()._count
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None) or []
    for index, tracker in enumerate(trackers):
        if hasattr(tracker, "reset"):
            tracker.reset()
        else:  # very old Ultralytics: build a fresh tracker with the same settings
            trackers[index] = type(tracker)(args=tracker.args, frame_rate=30)

    _id_counter()._count = 0 if restart_ids else last_id


def track_objects(
    model: "YOLO",
    frame_bgr: np.ndarray,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
    tracker: str = TRACKER_CONFIG,
) -> list[dict]:
    """Detect and track people in one BGR frame (call once per frame, in order). tracker: the
    tracker settings file; keep it the same for all frames of one model.

    Returns person detections whose confidence >= conf. Each detection is a dict with: class_id, label (upper-case),
    confidence (0-1), bbox (x1, y1, x2, y2) and track_id (int, or None when the
    tracker has not confirmed a track for that box yet). With a pose model only people are
    returned, each with 'keypoints': a 17x3 array of x, y (pixels) and confidence.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    classes = [PERSON_CLASS_ID]  # people only, with the detection and the pose model alike

    last_id = _id_counter()._count
    try:
        results = model.track(
            frame_bgr,
            persist=True,  # keep tracker state between consecutive frames
            tracker=tracker,
            conf=min(conf, TRACK_MIN_CONFIDENCE),
            imgsz=imgsz,
            classes=classes,
            device=DEVICE,
            verbose=False,
        )
    except Exception as exc:
        raise TrackingError(f"YOLO tracking failed: {exc}") from exc
    finally:
        # Creating a tracker restarts the shared counter, which could give a new person on another
        # camera an ID that is still in use there.
        _id_counter()._count = max(_id_counter()._count, last_id)

    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    # boxes.id is None when the tracker produced no confirmed tracks for this frame.
    track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

    keypoints = results[0].keypoints.data.cpu().numpy() if results[0].keypoints is not None else None

    height, width = frame_bgr.shape[:2]
    detections: list[dict] = []
    for i in range(len(xyxy)):
        score = float(confidences[i])
        if score < conf:  # user's display threshold
            continue
        if keypoints is not None and int((keypoints[i, :, 2] >= BODY_POINT_CONF).sum()) < MIN_BODY_POINTS:
            continue  # no body found in the box: an object, a shadow or a reflection, not a person
        name = TARGET_CLASSES.get(int(class_ids[i]))
        if name is None:
            continue
        x1, y1, x2, y2 = xyxy[i]
        detections.append(
            {
                "class_id": int(class_ids[i]),
                "label": name.upper(),
                "confidence": score,
                "bbox": (
                    int(max(0, min(width - 1, x1))),
                    int(max(0, min(height - 1, y1))),
                    int(max(0, min(width - 1, x2))),
                    int(max(0, min(height - 1, y2))),
                ),
                "track_id": int(track_ids[i]) if track_ids is not None else None,
                "keypoints": keypoints[i] if keypoints is not None else None,
            }
        )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections