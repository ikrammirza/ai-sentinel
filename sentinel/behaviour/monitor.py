"""BehaviourMonitor: what each tracked person appears to be doing, from cues over a few seconds.

One picture cannot tell a phone call from scratching an ear, or a conversation from passing someone.
The monitor keeps the cues of the last window_s seconds for every track and decides by how much of
that window each cue was present (see decide()). A new behaviour must last BEHAVIOUR_CONFIRM_S
before it is accepted, like the posture in activity/monitor.py. All times are VIDEO seconds.

The rules are a starting point to be checked against labelled footage (sentinel/groundtruth); they
have not been validated on manufacturing-floor footage. No Streamlit imports.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from sentinel import config
from sentinel.activity.posture import WALKING
from sentinel.behaviour.cues import PersonCues, person_cues
from sentinel.behaviour.labels import (
    ATTENDING,
    CHATTING,
    HANDS_AT_WORK,
    IDLE,
    MOVING,
    PHONE_CALL,
    PHONE_USE,
    UNCLEAR,
)
from sentinel.behaviour.phone import PhoneFinder
from sentinel.behaviour.regions import RegionGeometry, WorkRegion
from sentinel.behaviour.social import conversation_partners


@dataclass
class BehaviourSegment:
    """A period in which one person kept the same behaviour."""

    segment_no: int
    track_id: int
    behaviour: str
    start_s: float
    end_s: float
    evidence: float = 0.0  # highest share of the window with the deciding cue (not a probability)
    detail: dict = field(default_factory=dict)  # work region, conversation partner, phone checks

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass(frozen=True)
class Sample:
    t: float
    cues: PersonCues
    walking: bool = False
    partner: int | None = None
    phone: bool | None = None  # None: no phone check in this picture


@dataclass(frozen=True)
class Decision:
    behaviour: str
    evidence: float
    detail: dict


def _most_common(values) -> object | None:
    counts = Counter(values)
    return counts.most_common(1)[0][0] if counts else None


def decide(samples: list[Sample], has_regions: bool, region_names: dict[str, str] | None = None) -> Decision:
    """The behaviour shown by one person's samples in the window, in this order of priority:
    phone call, phone use, talking, hands at work or moving (whichever cue is stronger), facing work,
    idle; unclear otherwise."""
    names = region_names or {}
    body = [s for s in samples if s.cues.body]
    if len(body) < 2 or len(body) < 0.4 * len(samples):
        return Decision(UNCLEAR, 0.0, {"reason": "body not visible"})
    count = len(body)

    def share(predicate) -> float:
        return sum(1 for s in body if predicate(s)) / count

    checks = [s.phone for s in samples if s.phone is not None]
    seen = sum(checks)
    phone = {"phone_checks": len(checks), "phone_seen": seen}

    at_ear = share(lambda s: s.cues.hand_at_ear)
    if at_ear >= config.CALL_SHARE:
        return Decision(PHONE_CALL, at_ear, phone)
    if seen >= 2 or (seen >= 1 and share(lambda s: s.cues.phone_posture) >= 0.4):
        return Decision(PHONE_USE, seen / len(checks), phone)

    talking = share(lambda s: s.partner is not None)
    if talking >= config.CHAT_SHARE:
        return Decision(CHATTING, talking, {"partner": _most_common(s.partner for s in body if s.partner is not None)})

    # Hands in a work region outrank walking when they are the stronger cue: bending or shifting along a
    # bench while working moves the hips too; walking past a bench gives only a brief hands share.
    walking = share(lambda s: s.walking)
    hands = share(lambda s: bool(s.cues.hands_in))
    if hands >= config.HANDS_SHARE and hands >= walking:
        region = _most_common(r for s in body for r in s.cues.hands_in)
        return Decision(HANDS_AT_WORK, hands, {"region": names.get(region, region)})
    if walking >= 0.5:
        return Decision(MOVING, walking, {})

    looking = share(lambda s: bool(s.cues.facing_regions))
    if looking >= config.LOOK_SHARE:
        region = _most_common(r for s in body for r in s.cues.facing_regions)
        return Decision(ATTENDING, looking, {"region": names.get(region, region)})

    if not has_regions:
        return Decision(UNCLEAR, 0.0, {"reason": "no work regions or objects"})
    if share(lambda s: s.cues.wrists_visible) < 0.5:
        return Decision(UNCLEAR, 0.0, {"reason": "hands not visible"})
    return Decision(IDLE, 1.0 - max(hands, looking), {})


@dataclass
class _Track:
    last_seen: float
    segment: BehaviourSegment
    samples: deque = field(default_factory=deque)
    pending: str | None = None
    pending_since: float = 0.0
    last_phone_check: float = float("-inf")


class BehaviourMonitor:
    """Follows the behaviour of every tracked person. regions: the work regions of the camera;
    phone: a phone finder (phone.PhoneDetector), or None to judge without phone detection."""

    def __init__(
        self,
        regions: list[WorkRegion],
        window_s: float = config.BEHAVIOUR_WINDOW_S,
        lost_timeout_s: float = config.LOST_TRACK_TIMEOUT_S,
        phone: PhoneFinder | None = None,
    ) -> None:
        self.regions = list(regions)  # drawn on the Zones page
        self.object_regions: list[WorkRegion] = []  # objects found automatically (see set_object_regions)
        self.window_s = window_s
        self.lost_timeout_s = lost_timeout_s
        self.phone = phone
        self._rebuild()
        self.segments: list[BehaviourSegment] = []
        self.phone_sightings: list[tuple[float, int]] = []  # (time, track_id)
        self._tracks: dict[int, _Track] = {}

    def _rebuild(self) -> None:
        everything = self.regions + self.object_regions
        self.geometry = RegionGeometry(everything)
        self.region_names = {r.region_id: r.name for r in everything}

    def set_object_regions(self, regions: list[WorkRegion]) -> None:
        """The work objects found automatically (objects/watcher.py), used like drawn work regions."""
        if regions != self.object_regions:
            self.object_regions = list(regions)
            self._rebuild()

    @property
    def has_regions(self) -> bool:
        return bool(self.regions or self.object_regions)

    # ---------- queries ----------
    def current(self) -> dict[int, str]:
        """track_id -> behaviour, for people being tracked."""
        return {track_id: track.segment.behaviour for track_id, track in self._tracks.items()}

    def current_segment_numbers(self) -> set[int]:
        """Segments that may still change."""
        return {track.segment.segment_no for track in self._tracks.values()}

    # ---------- main entry point ----------
    def update(
        self,
        frame: np.ndarray | None,
        detections: list[dict],
        timestamp_s: float,
        activities: dict[int, tuple[str, float]] | None = None,
    ) -> None:
        """Add one analysed picture. frame: the picture WITHOUT drawings (used for phone checks); None
        for an empty picture that was not analysed. activities: ActivityMonitor.current(), for walking."""
        t = float(timestamp_s)
        for track_id in [tid for tid, tr in self._tracks.items() if t - tr.last_seen >= self.lost_timeout_s]:
            del self._tracks[track_id]
        if frame is not None and self.has_regions:
            height, width = frame.shape[:2]
            self.geometry.ensure(width, height)

        people: dict[int, PersonCues] = {}
        boxes: dict[int, dict] = {}
        for det in detections:
            keypoints, track_id = det.get("keypoints"), det.get("track_id")
            if keypoints is None or track_id is None:
                continue
            people[track_id] = person_cues(keypoints, self.geometry if self.has_regions and frame is not None else None)
            boxes[track_id] = det
        if not people:
            return

        activities = activities or {}
        walking = {tid: activities.get(tid, ("",))[0] == WALKING for tid in people}
        partners = conversation_partners({tid: c for tid, c in people.items() if c.body}, walking)

        for track_id in people:
            if track_id not in self._tracks:
                segment = self._new_segment(track_id, UNCLEAR, t)
                self._tracks[track_id] = _Track(t, segment)

        phone_seen = self._phone_checks(frame, people, boxes, t)

        for track_id, cues in people.items():
            track = self._tracks[track_id]
            track.last_seen = t
            track.segment.end_s = t
            track.samples.append(Sample(t, cues, walking[track_id], partners.get(track_id), phone_seen.get(track_id)))
            while track.samples and t - track.samples[0].t > self.window_s:
                track.samples.popleft()
            self._set(track, decide(list(track.samples), self.has_regions, self.region_names), t)

    # ---------- internals ----------
    def _phone_checks(self, frame, people: dict[int, PersonCues], boxes: dict[int, dict], t: float) -> dict[int, bool]:
        if self.phone is None or frame is None:
            return {}
        due = [
            tid for tid, cues in people.items()
            if cues.body and (cues.hand_at_ear or cues.phone_posture)
            and t - self._tracks[tid].last_phone_check >= config.PHONE_CHECK_INTERVAL_S
        ]
        due.sort(key=lambda tid: self._tracks[tid].last_phone_check)  # longest waiting first
        results: dict[int, bool] = {}
        for tid in due[: config.PHONE_MAX_CHECKS_PER_FRAME]:
            self._tracks[tid].last_phone_check = t
            det = boxes[tid]
            sighting = self.phone.find(frame, det["bbox"], det["keypoints"], people[tid].torso)
            results[tid] = sighting is not None
            if sighting is not None:
                self.phone_sightings.append((t, tid))
        return results

    def _new_segment(self, track_id: int, behaviour: str, start_s: float) -> BehaviourSegment:
        segment = BehaviourSegment(len(self.segments) + 1, track_id, behaviour, start_s, start_s)
        self.segments.append(segment)
        return segment

    def _set(self, track: _Track, decision: Decision, t: float) -> None:
        segment = track.segment
        if decision.behaviour == segment.behaviour:
            track.pending = None
            segment.evidence = max(segment.evidence, decision.evidence)
            if decision.detail:
                segment.detail = dict(decision.detail)
            return
        if decision.behaviour != track.pending:
            track.pending, track.pending_since = decision.behaviour, t
        if t - track.pending_since < config.BEHAVIOUR_CONFIRM_S:
            return
        track.pending = None
        if segment.behaviour == UNCLEAR and track.pending_since - segment.start_s < self.window_s:
            # The start-up period, before the window filled, belongs to the first known behaviour.
            segment.behaviour, segment.evidence, segment.detail = decision.behaviour, decision.evidence, dict(decision.detail)
            return
        segment.end_s = track.pending_since
        track.segment = self._new_segment(segment.track_id, decision.behaviour, track.pending_since)
        track.segment.end_s = t
        track.segment.evidence, track.segment.detail = decision.evidence, dict(decision.detail)


def summarize_behaviour(segments: list[BehaviourSegment]) -> dict[int, dict[str, float]]:
    """track_id -> seconds per behaviour."""
    result: dict[int, dict[str, float]] = {}
    for segment in segments:
        row = result.setdefault(segment.track_id, {})
        row[segment.behaviour] = row.get(segment.behaviour, 0.0) + segment.duration_s
    return result
