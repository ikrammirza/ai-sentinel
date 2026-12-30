"""Phone detection for AI Sentinel's behaviour cues.

Uses the pretrained COCO detector (yolov8n.pt, class 67 "cell phone") on a crop around ONE person, and
only when that person's pose suggests a phone (see cues.py), at most once per PHONE_CHECK_INTERVAL_S per
person. Running it on the whole picture every frame would roughly double the computing time on a CPU and
miss small phones; a crop is enlarged to PHONE_IMGSZ, which helps. A phone counts for the person only
when it is near one of their wrists or their head.

COCO's phone class was trained on everyday photos, not on CCTV of factory floors. It has not been
validated on manufacturing footage; expect missed phones (small, held edge-on, hidden by the hand).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from sentinel import config

log = logging.getLogger("ai_sentinel")


@dataclass(frozen=True)
class PhoneSighting:
    box: tuple[int, int, int, int]  # in picture pixels
    confidence: float
    near: str  # "hand" or "head"


class PhoneFinder(Protocol):
    def find(self, frame: np.ndarray, bbox, keypoints: np.ndarray, torso: float) -> PhoneSighting | None: ...


_models: dict[str, object] = {}  # one copy per process: detection without tracking keeps no state


def _model_path() -> str:
    local = config.BASE_DIR / config.PHONE_MODEL_NAME
    return str(local) if local.is_file() else config.PHONE_MODEL_NAME


def _shared_model():
    path = _model_path()
    if path not in _models:
        from sentinel.vision.detector import load_model

        model = load_model(path)
        if model.names.get(config.PHONE_CLASS_ID) != "cell phone":
            raise RuntimeError(f"{Path(path).name} has no 'cell phone' class at id {config.PHONE_CLASS_ID}")
        _models[path] = model
    return _models[path]


def associate(boxes: list[tuple[tuple[int, int, int, int], float]], keypoints: np.ndarray, torso: float) -> PhoneSighting | None:
    """The most confident phone box near one of the person's wrists or their head, if any.
    boxes: ((x1, y1, x2, y2), confidence) in picture pixels."""
    wrists = [keypoints[i, :2] for i in (9, 10) if keypoints[i, 2] >= 0.2]
    face = [keypoints[i, :2] for i in range(5) if keypoints[i, 2] >= config.FACE_POINT_CONF]
    head = np.mean(face, axis=0) if face else None
    limit = config.PHONE_HAND_DISTANCE * torso
    best: PhoneSighting | None = None
    for box, confidence in boxes:
        centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        near = None
        if wrists and min(float(np.hypot(*(centre - w))) for w in wrists) <= limit:
            near = "hand"
        elif head is not None and float(np.hypot(*(centre - head))) <= limit:
            near = "head"
        if near and (best is None or confidence > best.confidence):
            best = PhoneSighting(tuple(int(v) for v in box), float(confidence), near)
    return best


class PhoneDetector:
    """Finds a phone held by one person. Turns itself off (with one log line) if the model cannot be
    loaded, so the other behaviour cues keep working."""

    def __init__(self, model=None) -> None:
        self._model = model
        self.disabled_reason = "" if config.PHONE_DETECTION else "turned off in config.PHONE_DETECTION"
        self.checks = 0

    @property
    def available(self) -> bool:
        return not self.disabled_reason

    def _get_model(self):
        if self._model is None and not self.disabled_reason:
            try:
                self._model = _shared_model()
            except Exception as exc:  # offline without weights, wrong file...
                self.disabled_reason = f"phone model not available: {exc}"
                log.warning("Phone detection off: %s", exc)
        return self._model

    def find(self, frame: np.ndarray, bbox, keypoints: np.ndarray, torso: float) -> PhoneSighting | None:
        model = self._get_model()
        if model is None:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x, pad_y = 0.15 * (x2 - x1), 0.10 * (y2 - y1)
        cx1, cy1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
        cx2, cy2 = int(min(width, x2 + pad_x)), int(min(height, y2 + pad_y))
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:
            return None
        crop = frame[cy1:cy2, cx1:cx2]
        self.checks += 1
        try:
            results = model.predict(
                crop, classes=[config.PHONE_CLASS_ID], conf=config.PHONE_MIN_CONFIDENCE,
                imgsz=config.PHONE_IMGSZ, device="cpu", verbose=False,
            )
        except Exception as exc:
            self.disabled_reason = f"phone detection failed: {exc}"
            log.warning("Phone detection off: %s", exc)
            return None
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None
        xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        boxes = [((b[0] + cx1, b[1] + cy1, b[2] + cx1, b[3] + cy1), float(c)) for b, c in zip(xyxy, confs)]
        return associate(boxes, keypoints, torso)
