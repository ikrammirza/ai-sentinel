"""Object detection for AI Sentinel: finds the objects of objects.txt in a picture or in part of one.

The main model is YOLO-World (config.OBJECT_MODEL_NAME), an open-vocabulary detector: it looks for
whatever names it is given, with no training. Giving it the names needs the CLIP text model (installed
by ultralytics on first use, and a ~350 MB download), so the model is built ONCE per list and saved
under config.OBJECT_MODEL_DIR; later runs load that file and need neither CLIP nor internet. Build it
ahead of time (for example before copying the project to another PC) with:

    python -m sentinel.objects.prepare

If the open-vocabulary model cannot be built or loaded, the detector falls back to the pretrained COCO
model (yolov8n.pt), which knows only a few of the objects (keyboard, laptop, mouse, monitor, chair,
scissors, knife, bottle, cup, book) and says so in mode / fallback_reason, with a warning in the log and
on the Monitoring page (through write_status). If that fails too, object detection turns itself off and
the rest of monitoring carries on.

Neither model has been validated on manufacturing-floor footage. Open-vocabulary detectors are weaker
on rare industrial names than on everyday ones, and similar names (MIG vs TIG welding machine) are
often confused; the label is the model's best guess, not a verified identification.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np

from sentinel import config
from sentinel.objects.vocabulary import COCO_FALLBACK, Vocabulary, categorize, load_vocabulary

log = logging.getLogger("ai_sentinel")

MODE_OPEN = "open vocabulary"
MODE_COCO = "COCO fallback"
MODE_OFF = "off"

FALLBACK_WARNING = (
    "Specialised manufacturing object detection is NOT active: the YOLO-World model could not be used, so only "
    "the few everyday COCO objects are found (" + ", ".join(sorted(set(COCO_FALLBACK.values()), key=str.lower)) + "). "
    "Machines, tools, trolleys, parts and the rest of objects.txt will not be detected."
)


@dataclass(frozen=True)
class ObjectSighting:
    label: str
    category: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in picture pixels
    confidence: float


class ObjectFinder(Protocol):
    def detect(
        self, image: np.ndarray, offset: tuple[int, int] = (0, 0), imgsz: int = ..., labels: tuple[str, ...] | None = None
    ) -> list[ObjectSighting]: ...


class DetectorUnavailable(RuntimeError):
    pass


_lock = threading.Lock()  # one model is shared by every camera thread; ultralytics predict is not thread-safe
_load_lock = threading.Lock()  # cameras starting together build the model once
_loaded: dict[str, tuple[object, str, dict[int, str]]] = {}  # key -> (model, mode, class id -> our name)


def model_path(vocabulary: Vocabulary) -> Path:
    stem = Path(config.OBJECT_MODEL_NAME).stem
    return config.OBJECT_MODEL_DIR / f"{stem}-{vocabulary.fingerprint}.pt"


def _weights(name: str) -> str:
    local = config.BASE_DIR / name
    return str(local) if local.is_file() else name  # a bare name is downloaded by ultralytics


def build_open_model(vocabulary: Vocabulary, force: bool = False):
    """Load the open-vocabulary model for this list, building and saving it first if needed."""
    from sentinel.vision.detector import _use_fast_cpu_path

    _use_fast_cpu_path()
    path = model_path(vocabulary)
    if path.is_file() and not force:
        from ultralytics import YOLO

        model = YOLO(str(path))
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        if [names[i] for i in sorted(names)] == list(vocabulary.labels):
            return model
        log.warning("%s does not match objects.txt; rebuilding it", path.name)

    from ultralytics import YOLOWorld

    if not vocabulary.labels:
        raise DetectorUnavailable("objects.txt holds no object names")
    model = YOLOWorld(_weights(config.OBJECT_MODEL_NAME))
    model.set_classes(list(vocabulary.labels))  # needs CLIP: installed and downloaded on first use
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    log.info("Saved the object model for %d names to %s", len(vocabulary.labels), path)
    return model


def write_status(mode: str, reason: str, vocabulary: Vocabulary, object_names: int = 0) -> None:
    """Record which object model monitoring is using, for the Monitoring page (which runs in another
    process). Never raises: a status file that cannot be written must not stop monitoring."""
    record = {
        "mode": mode,
        "reason": reason[:600],
        "model": config.OBJECT_MODEL_NAME if mode == MODE_OPEN else config.PHONE_MODEL_NAME if mode == MODE_COCO else "",
        "object_names": object_names,
        "list_names": len(vocabulary.labels),
        "fingerprint": vocabulary.fingerprint,
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = Path(config.OBJECT_STATUS_PATH)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        log.debug("Could not write %s: %s", path, exc)


def read_status() -> dict | None:
    """The record write_status left, or None when monitoring has not loaded an object model yet."""
    try:
        record = json.loads(Path(config.OBJECT_STATUS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _load(vocabulary: Vocabulary) -> tuple[object, str, dict[int, str], str]:
    with _load_lock:
        return _load_unlocked(vocabulary)


def _load_unlocked(vocabulary: Vocabulary) -> tuple[object, str, dict[int, str], str]:
    """(model, mode, class id -> our name, why the open-vocabulary model is not used ("" when it is))."""
    key = vocabulary.fingerprint
    if key in _loaded:
        return _loaded[key]
    errors = []
    if config.OBJECT_OPEN_VOCABULARY:
        try:
            model = build_open_model(vocabulary)
            entry = (model, MODE_OPEN, dict(enumerate(vocabulary.labels)), "")
            _loaded[key] = entry
            log.info("Object detection: YOLO-World open-vocabulary model active (%s, %d names from objects.txt)",
                     model_path(vocabulary).name, len(vocabulary.labels))
            write_status(MODE_OPEN, "", vocabulary, len(vocabulary.labels))
            return entry
        except Exception as exc:  # no internet, no git for the CLIP install, old ultralytics...
            errors.append(f"open-vocabulary model: {exc}")
            fallback_reason = f"YOLO-World model not available: {exc}"
    else:
        fallback_reason = "turned off in config.OBJECT_OPEN_VOCABULARY"
    try:
        from sentinel.vision.detector import load_model

        model = load_model(_weights(config.PHONE_MODEL_NAME))  # yolov8n.pt, COCO
        classes = {cid: COCO_FALLBACK[name] for cid, name in model.names.items() if name in COCO_FALLBACK}
        entry = (model, MODE_COCO, classes, fallback_reason)
        _loaded[key] = entry
        log.warning("Object detection: USING COCO FALLBACK. %s Reason: %s. Fix: python -m sentinel.objects.prepare "
                    "(needs internet and git), then restart monitoring.", FALLBACK_WARNING, fallback_reason)
        write_status(MODE_COCO, fallback_reason, vocabulary, len(classes))
        return entry
    except Exception as exc:
        errors.append(f"COCO model: {exc}")
        raise DetectorUnavailable("; ".join(errors)) from exc


class ObjectDetector:
    """Finds objects in a whole picture or a crop. Loads its model on first use; turns itself off (with
    one log line) when no model can be loaded."""

    def __init__(self, vocabulary: Vocabulary | None = None, model=None, mode: str = MODE_OPEN) -> None:
        self.vocabulary = vocabulary or load_vocabulary(config.OBJECT_LIST_PATH)
        self._model = model
        self._classes: dict[int, str] = dict(enumerate(self.vocabulary.labels))
        self.mode = mode if model is not None else ""
        self.fallback_reason = ""  # why the COCO fallback is used instead of YOLO-World
        self.disabled_reason = "" if config.OBJECT_DETECTION else "turned off in config.OBJECT_DETECTION"
        self.runs = 0

    @property
    def available(self) -> bool:
        return not self.disabled_reason

    def _get_model(self):
        if self._model is None and not self.disabled_reason:
            try:
                self._model, self.mode, self._classes, self.fallback_reason = _load(self.vocabulary)
            except Exception as exc:
                self.disabled_reason = f"object model not available: {exc}"
                self.mode = MODE_OFF
                log.warning("Object detection off: %s", exc)
                write_status(MODE_OFF, self.disabled_reason, self.vocabulary)
        return self._model

    def detect(
        self,
        image: np.ndarray,
        offset: tuple[int, int] = (0, 0),
        imgsz: int = config.OBJECT_IMGSZ,
        labels: tuple[str, ...] | None = None,
    ) -> list[ObjectSighting]:
        """Objects in image (a picture or a crop of one); boxes are shifted by offset into picture
        pixels. labels: keep only these names (None: all)."""
        model = self._get_model()
        if model is None or image.size == 0:
            return []
        keep = None if labels is None else {label.lower() for label in labels}
        class_ids = [cid for cid, name in self._classes.items() if keep is None or name.lower() in keep]
        if not class_ids:
            return []
        self.runs += 1
        try:
            with _lock:
                results = model.predict(
                    image, conf=config.OBJECT_MIN_CONFIDENCE, imgsz=imgsz, device="cpu", verbose=False,
                    classes=class_ids, agnostic_nms=True, max_det=config.OBJECT_MAX_PER_PICTURE,
                )
        except Exception as exc:
            self.disabled_reason = f"object detection failed: {exc}"
            self.mode = MODE_OFF
            log.warning("Object detection off: %s", exc)
            write_status(MODE_OFF, self.disabled_reason, self.vocabulary)
            return []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.cls.cpu().numpy().astype(int)
        dx, dy = offset
        sightings = []
        for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, ids):
            label = self._classes.get(int(cid))
            if label is None:
                continue
            sightings.append(ObjectSighting(label, categorize(label), (x1 + dx, y1 + dy, x2 + dx, y2 + dy), float(conf)))
        return sightings
