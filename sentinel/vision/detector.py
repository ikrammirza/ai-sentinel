"""YOLOv8n detection utilities for AI Sentinel (Phase 2, extended in Phase 3).

Pure detection logic. No Streamlit imports, so it can be reused by later phases.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from sentinel.behaviour.labels import PICTURE_LABELS

if TYPE_CHECKING:  # pragma: no cover
    from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"
POSE_MODEL_NAME = "yolov8n-pose.pt"  # people only, with 17 body keypoints each
DEFAULT_CONFIDENCE = 0.35
DEFAULT_IMGSZ = 640
DEVICE = "cpu"

# COCO class id -> class name. AI Sentinel detects and tracks people only.
TARGET_CLASSES: dict[int, str] = {0: "person"}

# Box colour per class, in BGR order (OpenCV).
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {"person": (151, 220, 61)}
DEFAULT_COLOR_BGR = (200, 200, 200)


# Behaviours that the picture shows instead of the person's object interaction.
OUTRANK_INTERACTION = ("phone_call", "phone_use", "chatting")
INTERACTION_LABEL_MAX = 36


def _ascii_upper(text: str, limit: int) -> str:
    """Upper-case ASCII (the video font has no other letters), cut to limit characters."""
    clean = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in text).upper()
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


class DetectorError(Exception):
    """Raised when the model cannot be loaded or inference fails."""


def _use_fast_cpu_path() -> None:
    """Turn oneDNN off on CPUs without AVX2, where its convolutions are extremely slow.

    Measured on an i3-3240 (PyTorch 2.16): one convolution took 760 ms with oneDNN and 30 ms
    without it. CPUs with AVX2 or newer keep oneDNN.
    """
    import torch

    if torch.backends.cpu.get_cpu_capability() == "DEFAULT":
        torch.backends.mkldnn.set_flags(False)


def load_model(model_path: str = MODEL_NAME) -> "YOLO":
    """Load a pretrained YOLOv8n model (detection or pose) on CPU and warm it up.

    The weights are downloaded automatically on first use (needs internet).
    Raises DetectorError on any failure.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise DetectorError(
            "The 'ultralytics' package is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        _use_fast_cpu_path()
        model = YOLO(model_path)
        names = model.names  # dict: class id -> name
        required = {0: "person"} if model.task == "pose" else TARGET_CLASSES
        for class_id, expected in required.items():
            if names.get(class_id) != expected:
                raise DetectorError(
                    f"Unexpected class map in '{model_path}': id {class_id} is "
                    f"'{names.get(class_id)}', expected '{expected}'. Is this a COCO-trained model?"
                )

        # Warm-up: first inference is slower (lazy initialisation).
        dummy = np.zeros((DEFAULT_IMGSZ, DEFAULT_IMGSZ, 3), dtype=np.uint8)
        model.predict(dummy, device=DEVICE, imgsz=DEFAULT_IMGSZ, verbose=False)
        return model
    except DetectorError:
        raise
    except Exception as exc:  # download failure, corrupt weights, torch errors...
        raise DetectorError(f"Failed to load '{model_path}': {exc}") from exc


def draw_detections(frame_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Return a copy of the frame with boxes, class labels and confidence drawn.

    Person detections that carry a 'track_id' are labelled like 'Person 3 PERSON 87%', or
    'Person 3 SITTING' when they also carry an 'activity', followed by '| PHONE CALL' when they carry a
    'behaviour' (see behaviour/labels.py), or by their object 'interaction' ('| OPERATING THE CNC LATHE
    MACHINE') unless the behaviour is a phone or a conversation. A 'name' (the assigned worker, ASCII) replaces 'Person 3'.
    """
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]

    thickness = max(1, round(width / 640))
    font_scale = max(0.4, width / 1600)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = CLASS_COLORS_BGR.get(det["label"].lower(), DEFAULT_COLOR_BGR)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        text = f"{det['label']} {det['confidence'] * 100:.0f}%"
        track_id = det.get("track_id")
        if det["label"] == "PERSON" and track_id is not None:
            activity = det.get("activity")
            who = det.get("name") or f"Person {track_id}"
            text = f"{who} {activity.upper() if activity else text}"
            behaviour = PICTURE_LABELS.get(det.get("behaviour") or "", "")
            if det.get("interaction") and det.get("behaviour") not in OUTRANK_INTERACTION:
                behaviour = _ascii_upper(det["interaction"], INTERACTION_LABEL_MAX)
            if behaviour:
                text = f"{text} | {behaviour}"

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        pad = 3

        # Place the label above the box; move it inside if there is no room.
        label_top = y1 - text_h - baseline - 2 * pad
        if label_top < 0:
            label_top = y1
        label_bottom = label_top + text_h + baseline + 2 * pad
        label_left = max(0, min(x1, width - 1 - text_w - 2 * pad))
        label_right = min(width - 1, label_left + text_w + 2 * pad)

        cv2.rectangle(annotated, (label_left, label_top), (label_right, label_bottom), color, cv2.FILLED)
        cv2.putText(
            annotated,
            text,
            (label_left + pad, label_bottom - baseline - pad),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    return annotated


def summarize_detections(detections: list[dict]) -> dict:
    """Return people count, tracked-people info, total detections and per-category counts."""
    by_category: dict[str, int] = {}
    active_ids: set[int] = set()
    for det in detections:
        label = det["label"]
        by_category[label] = by_category.get(label, 0) + 1
        if label == "PERSON" and det.get("track_id") is not None:
            active_ids.add(int(det["track_id"]))
    return {
        "people": by_category.get("PERSON", 0),
        "tracked_people": len(active_ids),
        "active_ids": sorted(active_ids),
        "total": len(detections),
        "by_category": by_category,
    }