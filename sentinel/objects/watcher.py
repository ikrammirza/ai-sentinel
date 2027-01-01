"""ObjectWatcher: automatic objects and person-object interactions for one camera or video.

Per analysed picture it:
1. searches the whole picture for objects every OBJECT_SCAN_INTERVAL_*_S seconds (scene.py);
2. searches the area around a person for small objects in their hands, at most once every
   OBJECT_HAND_CHECK_INTERVAL_S per person and OBJECT_HAND_CHECKS_PER_FRAME people per picture;
3. updates the interactions (interactions.py).
It also hands the objects to BehaviourMonitor as work regions (so "hands at work area" and "facing work
area" work without drawn regions) and draws the objects on the labelled picture. Work regions drawn by
hand on the Zones page still work, for things a detector cannot recognise. No Streamlit imports.
"""

from __future__ import annotations

import cv2
import numpy as np

from sentinel import config
from sentinel.activity.body import body_frame
from sentinel.behaviour.regions import WorkRegion
from sentinel.objects.detector import ObjectDetector, ObjectFinder
from sentinel.objects.interactions import InteractionMonitor, InteractionPeriod
from sentinel.objects.scene import SceneObjects, area, covered_share
from sentinel.objects.vocabulary import category_of, load_vocabulary, touchable
from sentinel.zones.engine import _ascii

OBJECT_COLOR = (200, 200, 200)  # BGR: objects nobody is using
BUSY_COLOR = (61, 220, 151)  # objects someone has their hands on (the person box colour)


class ObjectWatcher:
    def __init__(self, live: bool, lost_timeout_s: float, detector: ObjectFinder | None = None) -> None:
        self.detector = detector if detector is not None else ObjectDetector()
        vocabulary = getattr(self.detector, "vocabulary", None) or load_vocabulary(config.OBJECT_LIST_PATH)
        self.handheld = vocabulary.handheld_labels()
        self.scene = SceneObjects()
        self.interactions = InteractionMonitor(config.OBJECT_WINDOW_S, lost_timeout_s)
        self.scan_interval_s = config.OBJECT_SCAN_INTERVAL_LIVE_S if live else config.OBJECT_SCAN_INTERVAL_VIDEO_S
        self.hand_interval_s = config.OBJECT_HAND_CHECK_INTERVAL_S
        self._last_scan = float("-inf")
        self._last_hand_check: dict[int, float] = {}

    @property
    def disabled_reason(self) -> str:
        return getattr(self.detector, "disabled_reason", "")

    @property
    def mode(self) -> str:
        return getattr(self.detector, "mode", "")

    # ---------- main entry point ----------
    def update(self, frame: np.ndarray | None, detections: list[dict], t: float, walking: dict[int, bool] | None = None) -> None:
        """Add one analysed picture. frame: the picture WITHOUT drawings; None for an empty picture
        that was not analysed."""
        people = {d["track_id"]: d for d in detections if d.get("track_id") is not None and d.get("keypoints") is not None}
        held: dict[int, list[tuple[str, float]]] = {}
        if frame is not None and not self.disabled_reason:
            height, width = frame.shape[:2]
            if t - self._last_scan >= self.scan_interval_s:
                self._last_scan = t
                sightings = self.detector.detect(frame, imgsz=config.OBJECT_IMGSZ)
                self.scene.update(sightings, [d["bbox"] for d in detections], t, (width, height))
            held = self._hand_checks(frame, people, t)
        for track_id in [tid for tid, last in self._last_hand_check.items() if t - last > 60.0]:
            del self._last_hand_check[track_id]
        self.interactions.update({tid: d["keypoints"] for tid, d in people.items()}, self.scene.current(), held, t, walking,
                                 {tid: d["bbox"] for tid, d in people.items()})

    def _hand_checks(self, frame: np.ndarray, people: dict[int, dict], t: float) -> dict[int, list[tuple[str, float]]]:
        if not self.handheld or config.OBJECT_HAND_CHECKS_PER_FRAME <= 0:
            return {}
        due = []
        for track_id, det in people.items():
            keypoints = det["keypoints"]
            if not any(keypoints[w, 2] >= config.WRIST_CONF for w in (9, 10)):
                continue
            if t - self._last_hand_check.get(track_id, float("-inf")) >= self.hand_interval_s:
                due.append(track_id)
        due.sort(key=lambda tid: self._last_hand_check.get(tid, float("-inf")))  # longest waiting first
        height, width = frame.shape[:2]
        results: dict[int, list[tuple[str, float]]] = {}
        for track_id in due[: config.OBJECT_HAND_CHECKS_PER_FRAME]:
            self._last_hand_check[track_id] = t
            det = people[track_id]
            x1, y1, x2, y2 = det["bbox"]
            pad_x, pad_y = 0.25 * (x2 - x1), 0.10 * (y2 - y1)
            cx1, cy1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
            cx2, cy2 = int(min(width, x2 + pad_x)), int(min(height, y2 + pad_y))
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                results[track_id] = []
                continue
            sightings = self.detector.detect(
                frame[cy1:cy2, cx1:cx2], offset=(cx1, cy1), imgsz=config.OBJECT_HAND_IMGSZ, labels=self.handheld
            )
            results[track_id] = in_hands(sightings, det["keypoints"], det["bbox"])
        return results

    # ---------- for other parts ----------
    def current(self) -> dict[int, list[InteractionPeriod]]:
        return self.interactions.current()

    def picture_labels(self) -> dict[int, str]:
        """track_id -> what to write on the picture (the most telling current interaction)."""
        return {tid: periods[0].description for tid, periods in self.current().items()}

    def work_regions(self) -> list[WorkRegion]:
        """The current work objects as work regions for BehaviourMonitor. Objects larger than
        OBJECT_MAX_REGION_SHARE of the picture (a whole assembly line) are left out: a hand "in" them
        says nothing."""
        width, height = self.scene.width, self.scene.height
        if not width or not height:
            return []
        regions = []
        for obj in self.scene.current():
            category = category_of(obj.label)
            if not (category.work or category.look_verb) or category.body != "hands":
                continue
            if area(obj.box) > config.OBJECT_MAX_REGION_SHARE * width * height:
                continue
            x1, y1, x2, y2 = self.scene.normalized_box(obj)
            regions.append(WorkRegion(f"object:{obj.object_no}", "", obj.label, f"object_{category.key}",
                                      ((x1, y1), (x2, y1), (x2, y2), (x1, y2)), touch=touchable(obj.label)))
        return regions

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Outline the current objects (in place); objects in use are drawn in the person colour."""
        busy = self.interactions.busy_objects()
        height, width = frame.shape[:2]
        sx = width / self.scene.width if self.scene.width else 1.0
        sy = height / self.scene.height if self.scene.height else 1.0
        thickness = max(1, round(width / 1280))
        scale = max(0.35, width / 2600)
        for obj in self.scene.current():
            color = BUSY_COLOR if obj.object_no in busy else OBJECT_COLOR
            x1, y1, x2, y2 = (int(obj.box[0] * sx), int(obj.box[1] * sy), int(obj.box[2] * sx), int(obj.box[3] * sy))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness + (obj.object_no in busy))
            text = _ascii(f"{obj.label} #{obj.object_no}")
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            ty = min(height - 1, max(th + base + 2, y2))
            cv2.rectangle(frame, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, cv2.FILLED)
            cv2.putText(frame, text, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)
        return frame

    def finish(self) -> None:
        self.interactions.finish()


def in_hands(sightings, keypoints: np.ndarray, bbox) -> list[tuple[str, float]]:
    """The sightings (from a search around one person) that are at one of their wrists: the box holds
    the wrist, or its centre is within OBJECT_HAND_DISTANCE torso lengths of it. A box covering most of
    the person is the person (or their clothes), not something in their hands."""
    body = body_frame(keypoints)
    if body is None:
        return []
    torso = body[2]
    wrists = [keypoints[w, :2] for w in (9, 10) if keypoints[w, 2] >= config.WRIST_CONF]
    if not wrists:
        return []
    person = tuple(float(v) for v in bbox)
    margin = 0.15 * torso
    found = []
    for s in sightings:
        x1, y1, x2, y2 = s.box
        if covered_share(person, s.box) >= 0.6:
            continue
        centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        for w in wrists:
            holds = x1 - margin <= w[0] <= x2 + margin and y1 - margin <= w[1] <= y2 + margin
            if holds or float(np.hypot(*(centre - w))) <= config.OBJECT_HAND_DISTANCE * torso:
                found.append((s.label, s.confidence))
                break
    return found
