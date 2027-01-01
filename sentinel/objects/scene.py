"""The objects in a camera's view, kept over time.

The whole picture is searched for objects only every few seconds (machines, benches and panels do
not move, and a search costs a lot of computing time on a CPU). SceneObjects merges the sightings of
each search into numbered objects: a sighting that overlaps an object enough (intersection over union)
is the same object, whatever name the model gave it this time; the name shown is the one with the most
confidence over all sightings. An object counts once it was seen in OBJECT_CONFIRM_SIGHTINGS searches
(or once with high confidence), and is forgotten after OBJECT_FORGET_SCANS searches without it, unless
a person stands in front of it then. No Streamlit imports and no model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sentinel import config
from sentinel.objects.detector import ObjectSighting
from sentinel.objects.vocabulary import categorize


def area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def intersection(a, b) -> float:
    w = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    h = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    return max(0.0, w) * max(0.0, h)


def iou(a, b) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def covered_share(box, by) -> float:
    """Part of box that lies inside the box by."""
    size = area(box)
    return intersection(box, by) / size if size > 0 else 0.0


@dataclass
class SceneObject:
    object_no: int
    box: np.ndarray  # x1, y1, x2, y2 in picture pixels (smoothed over sightings)
    first_s: float
    last_s: float
    votes: dict[str, float] = field(default_factory=dict)  # name -> summed confidence
    sightings: int = 0
    misses: int = 0
    best_confidence: float = 0.0
    active: bool = True  # False once forgotten

    @property
    def label(self) -> str:
        return max(self.votes, key=self.votes.get) if self.votes else ""

    @property
    def category(self) -> str:
        return categorize(self.label)

    @property
    def confirmed(self) -> bool:
        return self.sightings >= config.OBJECT_CONFIRM_SIGHTINGS or self.best_confidence >= config.OBJECT_SURE_CONFIDENCE

    @property
    def centre(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])


class SceneObjects:
    def __init__(self) -> None:
        self.objects: list[SceneObject] = []
        self.width = 0
        self.height = 0
        self.scans = 0
        self._changed: set[int] = set()

    def current(self) -> list[SceneObject]:
        """Objects that count now: confirmed and not forgotten."""
        return [obj for obj in self.objects if obj.active and obj.confirmed]

    def get(self, object_no: int) -> SceneObject | None:
        return self.objects[object_no - 1] if 0 < object_no <= len(self.objects) else None

    def take_changed(self) -> list[SceneObject]:
        """Confirmed objects that changed since the last call (for saving)."""
        changed = [self.objects[no - 1] for no in sorted(self._changed) if self.objects[no - 1].confirmed]
        self._changed -= {obj.object_no for obj in changed}
        return changed

    def update(self, sightings: list[ObjectSighting], person_boxes: list, t: float, size: tuple[int, int]) -> None:
        """Add the result of one whole-picture search. person_boxes: the boxes of the people in the
        picture (an object hidden behind a person is not missed; a "sighting" that is really a person
        is dropped). size: (width, height) of the picture."""
        self.width, self.height = size
        self.scans += 1
        persons = [tuple(float(v) for v in box) for box in person_boxes]
        kept = [s for s in sightings if not any(iou(s.box, p) >= config.OBJECT_PERSON_IOU for p in persons)]
        matched: set[int] = set()
        for sighting in sorted(kept, key=lambda s: -s.confidence):
            best, best_iou = None, config.OBJECT_MATCH_IOU
            for obj in self.objects:
                if not obj.active or obj.object_no in matched:
                    continue
                overlap = iou(obj.box, sighting.box)
                if overlap >= best_iou:
                    best, best_iou = obj, overlap
            box = np.array(sighting.box, dtype=float)
            if best is None:
                best = SceneObject(len(self.objects) + 1, box, t, t)
                self.objects.append(best)
            else:
                best.box = (1 - config.OBJECT_BOX_SMOOTHING) * best.box + config.OBJECT_BOX_SMOOTHING * box
            best.last_s = t
            best.sightings += 1
            best.misses = 0
            best.best_confidence = max(best.best_confidence, sighting.confidence)
            best.votes[sighting.label] = best.votes.get(sighting.label, 0.0) + sighting.confidence
            matched.add(best.object_no)
            self._changed.add(best.object_no)

        for obj in self.objects:
            if not obj.active or obj.object_no in matched:
                continue
            if any(covered_share(obj.box, p) >= config.OBJECT_HIDDEN_SHARE for p in persons):
                continue  # someone stands in front of it: not seeing it says nothing
            obj.misses += 1
            if obj.misses >= config.OBJECT_FORGET_SCANS:
                obj.active = False
                self._changed.add(obj.object_no)

    def normalized_box(self, obj: SceneObject) -> list[float]:
        if not self.width or not self.height:
            return [0.0, 0.0, 0.0, 0.0]
        x1, y1, x2, y2 = obj.box
        return [round(float(v), 4) for v in (x1 / self.width, y1 / self.height, x2 / self.width, y2 / self.height)]
