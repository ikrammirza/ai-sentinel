"""Who interacts with which object, and for how long.

One rule for every object, chosen by its category (vocabulary.py), instead of rules per object:

- hands on: a wrist inside the object's box (widened by OBJECT_TOUCH_MARGIN torso lengths); when a
  wrist is inside several boxes, the smallest wins (the keyboard, not the desk under it);
- sitting: a hip inside a seat's box;
- looking: the face points at a machine, control panel or computer (within OBJECT_LOOK_ANGLE degrees),
  the person is not walking and their hands are not on it;
- holding: a small object (a tool, an instrument, a part, a box) found at a wrist when the area around
  the person is searched (see watcher.py), in OBJECT_HOLD_CONFIRM checks in a row.

One picture proves little (a hand passing in front of a machine), so an interaction starts only when
its cue was present in OBJECT_START_SHARE of the last OBJECT_WINDOW_S seconds and for at least
OBJECT_MIN_S, and ends when the cue has been missing for OBJECT_END_GAP_S. Everything is judged in the
2-D picture: a hand in front of a machine and a hand on it look the same. Not validated on
manufacturing-floor footage. No Streamlit imports and no model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from sentinel import config
from sentinel.activity.body import body_frame
from sentinel.behaviour.cues import angle_between, head_pose
from sentinel.objects.scene import SceneObject, area
from sentinel.objects.vocabulary import (
    HANDS_ON,
    HOLDING,
    LOOKING,
    SITTING,
    categorize,
    category_of,
    describe,
    touchable,
)

WRISTS = (9, 10)
HIPS = (11, 12)
_PRIORITY = {HOLDING: 0, HANDS_ON: 1, SITTING: 2, LOOKING: 3}  # which one the picture label shows


@dataclass
class InteractionPeriod:
    period_no: int
    track_id: int
    kind: str  # vocabulary.HANDS_ON, HOLDING, LOOKING or SITTING
    label: str  # the object's name
    category: str
    object_no: int | None  # the scene object; None for an object found in the hands
    start_s: float
    end_s: float
    evidence: float = 0.0  # highest share of the window with the cue (not a probability)

    @property
    def description(self) -> str:
        return describe(self.label, self.kind)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


def _inside(point: np.ndarray, box, margin: float) -> bool:
    x, y = float(point[0]), float(point[1])
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def behind(bbox, obj: SceneObject, torso: float) -> bool:
    """The person stands behind the object: their box ends clearly above the bottom of the object's box
    (further from the camera is higher in the picture, and the object hides their legs). Their hands may
    overlap it in the picture without touching it."""
    return bbox is not None and float(bbox[3]) < float(obj.box[3]) - config.OBJECT_BEHIND_MARGIN * torso


def contacts(keypoints: np.ndarray, objects: list[SceneObject], walking: bool = False, bbox=None) -> set[tuple]:
    """The scene objects one person touches, sits on or looks at in one picture, as keys
    ("obj", object_no, kind). bbox: the person's box, for telling a person behind an object."""
    body = body_frame(keypoints)
    if body is None:
        return set()
    shoulder, _hip, torso = body
    keys: set[tuple] = set()
    margin = config.OBJECT_TOUCH_MARGIN * torso

    hips = [keypoints[i, :2] for i in HIPS if keypoints[i, 2] >= config.WRIST_CONF]
    for obj in objects:
        if category_of(obj.label).body == "hips" and any(_inside(p, obj.box, margin) for p in hips):
            keys.add(("obj", obj.object_no, SITTING))

    touched: set[int] = set()
    for wrist in WRISTS:
        if keypoints[wrist, 2] < config.WRIST_CONF:
            continue
        point = keypoints[wrist, :2]
        candidates = [o for o in objects
                      if touchable(o.label) and _inside(point, o.box, margin) and not behind(bbox, o, torso)]
        if candidates:
            best = min(candidates, key=lambda o: area(o.box))
            touched.add(best.object_no)
            keys.add(("obj", best.object_no, HANDS_ON))

    if not walking:
        head = head_pose(keypoints, shoulder, torso)
        if head.direction is not None and head.centre is not None:
            best, best_angle = None, config.OBJECT_LOOK_ANGLE
            for obj in objects:
                if obj.object_no in touched or category_of(obj.label).look_verb is None:
                    continue
                offset = obj.centre - head.centre
                if float(np.hypot(*offset)) > config.OBJECT_LOOK_DISTANCE * torso:
                    continue
                angle = angle_between(head.direction, offset)
                if angle <= best_angle:
                    best, best_angle = obj, angle
            if best is not None:
                keys.add(("obj", best.object_no, LOOKING))
    return keys


def run_start(times: list[float]) -> float:
    """Start of the latest unbroken run of sightings (gaps up to OBJECT_START_GAP_S): an earlier brush
    past the object, before a real interaction, does not move its start."""
    start = times[-1]
    for earlier in reversed(times[:-1]):
        if start - earlier > config.OBJECT_START_GAP_S:
            break
        start = earlier
    return start


@dataclass
class _Held:
    first_s: float
    last_s: float
    hits: int = 0
    misses: int = 0
    confidence: float = 0.0


@dataclass
class _Track:
    last_seen: float
    samples: deque = field(default_factory=deque)  # (t, keys)
    open: dict = field(default_factory=dict)  # key -> InteractionPeriod
    last_contact: dict = field(default_factory=dict)  # key -> last time the cue was seen
    held: dict = field(default_factory=dict)  # label -> _Held


class InteractionMonitor:
    def __init__(self, window_s: float = config.OBJECT_WINDOW_S, lost_timeout_s: float = config.LOST_TRACK_TIMEOUT_S) -> None:
        self.window_s = window_s
        self.lost_timeout_s = lost_timeout_s
        self.periods: list[InteractionPeriod] = []
        self._tracks: dict[int, _Track] = {}
        self._objects: dict[int, SceneObject] = {}

    # ---------- queries ----------
    def open_numbers(self) -> set[int]:
        return {p.period_no for track in self._tracks.values() for p in track.open.values()}

    def current(self) -> dict[int, list[InteractionPeriod]]:
        """track_id -> its open interactions, the most telling first (holding, hands on, sitting, looking)."""
        result = {}
        for track_id, track in self._tracks.items():
            if track.open:
                result[track_id] = sorted(track.open.values(), key=lambda p: (_PRIORITY.get(p.kind, 9), p.start_s))
        return result

    def busy_objects(self) -> set[int]:
        """Scene objects someone has their hands on or sits on now."""
        return {p.object_no for track in self._tracks.values() for p in track.open.values()
                if p.object_no is not None and p.kind in (HANDS_ON, SITTING)}

    # ---------- main entry point ----------
    def update(
        self,
        people: dict[int, np.ndarray],
        objects: list[SceneObject],
        held: dict[int, list[tuple[str, float]]],
        t: float,
        walking: dict[int, bool] | None = None,
        boxes: dict[int, tuple] | None = None,
    ) -> None:
        """Add one analysed picture. people: track_id -> keypoints. objects: SceneObjects.current().
        held: track_id -> (name, confidence) of objects found at the wrists, for the people whose hands
        were searched in this picture ([] = searched, nothing found). boxes: track_id -> person box."""
        t = float(t)
        walking = walking or {}
        boxes = boxes or {}
        self._objects = {obj.object_no: obj for obj in objects}
        for track_id in [tid for tid, tr in self._tracks.items() if t - tr.last_seen >= self.lost_timeout_s]:
            self._close_all(self._tracks.pop(track_id))

        for track_id, keypoints in people.items():
            track = self._tracks.setdefault(track_id, _Track(t))
            track.last_seen = t
            keys = contacts(keypoints, objects, walking.get(track_id, False), boxes.get(track_id))
            track.samples.append((t, keys))
            while track.samples and t - track.samples[0][0] > self.window_s:
                track.samples.popleft()
            self._scene_periods(track_id, track, keys, t)
            if track_id in held:
                self._held_periods(track_id, track, held[track_id], keys, t)
            self._timeouts(track, t)

    # ---------- internals ----------
    def _scene_periods(self, track_id: int, track: _Track, keys: set[tuple], t: float) -> None:
        for key in keys:
            track.last_contact[key] = t
        count = len(track.samples)
        seen: dict[tuple, list[float]] = {}
        for sample_t, sample_keys in track.samples:
            for key in sample_keys:
                seen.setdefault(key, []).append(sample_t)
        for key, times in seen.items():
            share = len(times) / count
            period = track.open.get(key)
            if period is not None:
                if key in keys:
                    period.end_s = t
                    obj = self._objects.get(key[1])
                    if obj is not None:
                        period.label, period.category = obj.label, obj.category
                period.evidence = max(period.evidence, share)
                continue
            if key not in keys or len(times) < 2 or share < config.OBJECT_START_SHARE:
                continue
            if t - run_start(times) < config.OBJECT_MIN_S:
                continue
            obj = self._objects.get(key[1])
            if obj is None:
                continue
            track.open[key] = self._new(track_id, key[2], obj.label, obj.object_no, run_start(times), t, share)

    def _held_periods(self, track_id: int, track: _Track, found: list[tuple[str, float]], keys: set[tuple], t: float) -> None:
        touched = {self._objects[k[1]].label.lower() for k in keys if k[2] == HANDS_ON and k[1] in self._objects}
        names = {}
        for label, confidence in found:
            if label.lower() not in touched:  # already recorded as hands on that object
                names[label] = max(confidence, names.get(label, 0.0))
        for label, confidence in names.items():
            state = track.held.setdefault(label, _Held(t, t))
            state.hits += 1
            state.misses = 0
            state.last_s = t
            state.confidence = max(state.confidence, confidence)
            key = ("held", label, HOLDING)
            period = track.open.get(key)
            if period is not None:
                period.end_s = t
            elif state.hits >= config.OBJECT_HOLD_CONFIRM:
                track.open[key] = self._new(track_id, HOLDING, label, None, state.first_s, t, round(state.confidence, 3))
        for label in [label for label in track.held if label not in names]:
            state = track.held[label]
            state.misses += 1
            if state.misses >= config.OBJECT_HOLD_CONFIRM:
                del track.held[label]
                period = track.open.pop(("held", label, HOLDING), None)
                if period is not None:
                    period.end_s = state.last_s

    def _timeouts(self, track: _Track, t: float) -> None:
        for key in list(track.open):
            if key[0] != "obj":
                continue
            last = track.last_contact.get(key, track.open[key].end_s)
            if t - last > config.OBJECT_END_GAP_S:
                period = track.open.pop(key)
                period.end_s = last

    def _close_all(self, track: _Track) -> None:
        for key, period in track.open.items():
            if key[0] == "obj":
                period.end_s = track.last_contact.get(key, period.end_s)
        track.open.clear()

    def _new(self, track_id: int, kind: str, label: str, object_no: int | None, start: float, t: float, evidence: float) -> InteractionPeriod:
        period = InteractionPeriod(len(self.periods) + 1, track_id, kind, label, categorize(label), object_no, start, t,
                                   evidence)
        self.periods.append(period)
        return period

    def finish(self) -> None:
        """Close every open interaction (end of a session)."""
        for track in self._tracks.values():
            self._close_all(track)
        self._tracks.clear()
