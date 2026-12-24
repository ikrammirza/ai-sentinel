"""Activity analysis for AI Sentinel: standing, walking, sitting, unknown, and inactivity.

Works on the body keypoints that tracker.track_objects() returns with a pose model. It is a set
of geometric rules, not a trained classifier, and assumes a FIXED camera. All times are VIDEO
seconds and all distances are measured in torso lengths, so they do not depend on how far away
a person is. No Streamlit imports.

"unknown" is a real answer: it is used whenever the legs are not visible enough to decide.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

import config
from event_engine import EVENT_INACTIVITY, EventEngine, SecurityEvent, ZoneVisitRecord, format_timestamp

STANDING = "standing"
WALKING = "walking"
SITTING = "sitting"
UNKNOWN = "unknown"
ACTIVITIES = (STANDING, WALKING, SITTING, UNKNOWN)

# COCO keypoint indices.
_SHOULDERS = (5, 6)
_ARMS = (7, 8, 9, 10)  # elbows and wrists
_HIPS = (11, 12)
_KNEES = (13, 14)

# Hidden legs still get a low-confidence position that usually points the right way. These
# limits are low on purpose; the vote over ACTIVITY_WINDOW_S filters out single bad frames.
_MIN_SHOULDER_CONF = 0.30
_MIN_HIP_CONF = 0.10
_MIN_KNEE_CONF = 0.03
_MIN_ARM_CONF = 0.50


@dataclass
class ActivitySegment:
    """A period in which one person kept the same activity."""

    segment_no: int
    track_id: int
    activity: str
    start_s: float
    end_s: float
    inactive_s: float = 0.0  # part of this period without noticeable movement

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class _Sample:
    t: float
    posture: str | None
    hip: np.ndarray
    torso: float
    arms: np.ndarray  # positions relative to the shoulders; NaN when not visible


@dataclass
class _TrackActivity:
    last_seen: float
    segment: ActivitySegment
    samples: deque[_Sample] = field(default_factory=deque)
    posture: str | None = None  # last posture with clear evidence
    posture_t: float = 0.0
    pending: str | None = None  # activity waiting to be confirmed
    pending_since: float = 0.0
    still_since: float | None = None
    alerted: bool = False


def _body(keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return (shoulder centre, hip centre, torso length), or None when not visible."""
    if (
        keypoints[_SHOULDERS, 2].min() < _MIN_SHOULDER_CONF
        or keypoints[_HIPS, 2].min() < _MIN_HIP_CONF
    ):
        return None
    shoulder = keypoints[_SHOULDERS, :2].mean(axis=0)
    hip = keypoints[_HIPS, :2].mean(axis=0)
    torso = float(np.hypot(*(hip - shoulder)))
    return (shoulder, hip, torso) if torso >= 10 else None


def classify_posture(keypoints: np.ndarray, frame_height: int) -> str | None:
    """Return SITTING, STANDING or None (cannot tell) for one 17x3 keypoint array.

    Uses the direction of the thighs: down when standing, sideways when sitting. When a person
    sits facing the camera, the thighs look short instead.
    """
    body = _body(keypoints)
    if body is None:
        return None
    shoulder, hip, torso = body
    if hip[1] - shoulder[1] < 0.5 * torso:
        return None  # bent far over or lying down

    angle_sum = drop_sum = weight_sum = 0.0
    cut_off = False  # knee pushed onto the bottom edge: the real one is below the picture
    for hip_i, knee_i in zip(_HIPS, _KNEES):
        weight = float(keypoints[knee_i, 2])
        if weight < _MIN_KNEE_CONF:
            continue
        dx, dy = keypoints[knee_i, :2] - keypoints[hip_i, :2]
        angle_sum += weight * math.degrees(math.atan2(abs(dx), dy))
        drop_sum += weight * float(dy) / torso
        weight_sum += weight
        cut_off = cut_off or keypoints[knee_i, 1] >= frame_height - 3
    if weight_sum == 0:
        return None

    angle, drop = angle_sum / weight_sum, drop_sum / weight_sum
    if angle > 140:
        return None  # knees above the hips: a wrong guess for hidden legs
    if angle >= 45:
        return SITTING
    if angle <= 25 and drop >= (0.3 if cut_off else 0.55):
        return STANDING
    if drop < 0.45 and not cut_off:
        return SITTING
    return None


class ActivityMonitor:
    """Follows every tracked person's activity and raises INACTIVITY alerts through the
    EventEngine for zones with an inactivity limit. Call update() after EventEngine.update()."""

    def __init__(self, engine: EventEngine) -> None:
        self.engine = engine
        self.segments: list[ActivitySegment] = []
        self._tracks: dict[int, _TrackActivity] = {}

    # ---------- queries ----------
    def current(self) -> dict[int, tuple[str, float]]:
        """track_id -> (activity, seconds without movement) for people being tracked."""
        return {
            track_id: (
                track.segment.activity,
                track.last_seen - track.still_since if track.still_since is not None else 0.0,
            )
            for track_id, track in self._tracks.items()
        }

    # ---------- main entry point ----------
    def update(self, detections: list[dict], timestamp_s: float, frame_bgr: np.ndarray) -> list[SecurityEvent]:
        t = float(timestamp_s)
        for track_id in [
            tid for tid, track in self._tracks.items() if t - track.last_seen >= config.LOST_TRACK_TIMEOUT_S
        ]:
            del self._tracks[track_id]

        for det in detections:
            keypoints, track_id = det.get("keypoints"), det.get("track_id")
            if keypoints is None or track_id is None:
                continue
            track = self._tracks.get(track_id)
            if track is None:
                track = _TrackActivity(t, self._new_segment(track_id, UNKNOWN, t))
                self._tracks[track_id] = track
            self._update_track(track, keypoints, t, frame_bgr.shape[0])
        return self._check_inactivity(t, frame_bgr)

    # ---------- internals ----------
    def _new_segment(self, track_id: int, activity: str, start_s: float) -> ActivitySegment:
        segment = ActivitySegment(len(self.segments) + 1, track_id, activity, start_s, start_s)
        self.segments.append(segment)
        return segment

    def _update_track(self, track: _TrackActivity, keypoints: np.ndarray, t: float, frame_height: int) -> None:
        elapsed = t - track.last_seen
        track.last_seen = t
        track.segment.end_s = t

        body = _body(keypoints)
        if body is not None:
            shoulder, hip, torso = body
            arms = (keypoints[_ARMS, :2] - shoulder).astype(float)
            arms[keypoints[_ARMS, 2] < _MIN_ARM_CONF] = np.nan
            track.samples.append(_Sample(t, classify_posture(keypoints, frame_height), hip, torso, arms))
        while track.samples and t - track.samples[0].t > config.ACTIVITY_WINDOW_S:
            track.samples.popleft()

        speed = self._speed(track.samples)
        self._set_activity(track, self._observe(track, speed, t), t)

        if self._is_still(track.samples, speed):
            if track.still_since is None:
                track.still_since = track.samples[0].t
            track.segment.inactive_s += elapsed
        else:
            track.still_since = None
            track.alerted = False

    @staticmethod
    def _speed(samples: deque[_Sample]) -> float | None:
        """Movement of the hips in torso lengths per second, or None with too little data."""
        if len(samples) < 3 or samples[-1].t - samples[0].t < config.ACTIVITY_WINDOW_S * 0.6:
            return None
        items = list(samples)
        third = max(1, len(items) // 3)  # averaging both ends suppresses keypoint jitter
        first, last = items[:third], items[-third:]
        distance = np.hypot(*(np.mean([s.hip for s in last], axis=0) - np.mean([s.hip for s in first], axis=0)))
        seconds = np.mean([s.t for s in last]) - np.mean([s.t for s in first])
        return float(distance / np.median([s.torso for s in items]) / seconds)

    @staticmethod
    def _observe(track: _TrackActivity, speed: float | None, t: float) -> str:
        votes = [s.posture for s in track.samples if s.posture is not None]
        posture = None
        if votes and len(votes) >= 0.4 * len(track.samples):
            best = max((SITTING, STANDING), key=votes.count)
            if votes.count(best) >= 0.6 * len(votes):
                posture = best
                track.posture, track.posture_t = posture, t
        if posture != SITTING and speed is not None and speed >= config.WALKING_SPEED:
            return WALKING
        if posture is None and track.posture and t - track.posture_t <= config.POSTURE_HOLD_S:
            return track.posture  # legs hidden for a moment
        return posture or UNKNOWN

    def _set_activity(self, track: _TrackActivity, activity: str, t: float) -> None:
        segment = track.segment
        if activity == segment.activity:
            track.pending = None
            return
        if activity != track.pending:
            track.pending, track.pending_since = activity, t
        if t - track.pending_since < config.ACTIVITY_CONFIRM_S:
            return
        track.pending = None
        if segment.activity == UNKNOWN and track.pending_since - segment.start_s < config.ACTIVITY_WINDOW_S:
            segment.activity = activity  # the start-up period belongs to the first known activity
            return
        segment.end_s = track.pending_since
        track.segment = self._new_segment(segment.track_id, activity, track.pending_since)
        track.segment.end_s = t

    @staticmethod
    def _is_still(samples: deque[_Sample], speed: float | None) -> bool:
        """True only when an arm is visible and neither the arms nor the body move."""
        if speed is None or speed >= config.STILL_BODY_SPEED:
            return False
        arms = np.stack([s.arms for s in samples])
        visible = ~np.isnan(arms).any(axis=(0, 2))
        if not visible.any():
            return False  # cannot see the hands: working and idle look the same
        spread = np.sqrt(arms[:, visible].var(axis=0).sum(axis=1)).max()
        return bool(spread / np.median([s.torso for s in samples]) < config.STILL_ARM_SPREAD)

    def _check_inactivity(self, t: float, frame_bgr: np.ndarray) -> list[SecurityEvent]:
        events: list[SecurityEvent] = []
        occupants = self.engine.occupants_by_zone(t)
        for zone in self.engine.zones:
            if zone.inactive_limit_s <= 0:
                continue
            for track_id, inside_s in occupants[zone.zone_id]:
                track = self._tracks.get(track_id)
                if track is None or track.last_seen != t or track.still_since is None or track.alerted:
                    continue
                still_s = min(inside_s, t - track.still_since)
                if still_s >= zone.inactive_limit_s:
                    track.alerted = True  # one alert until the person moves again
                    events.append(
                        self.engine.raise_event(
                            EVENT_INACTIVITY,
                            track_id,
                            zone,
                            t,
                            f"Person ID {track_id} has not moved for {still_s:.1f} s in '{zone.name}' "
                            f"(limit {zone.inactive_limit_s:g} s, {track.segment.activity}, since "
                            f"{format_timestamp(t - still_s)}).",
                            frame_bgr,
                        )
                    )
        return events


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def summarize_people(segments: list[ActivitySegment]) -> list[dict]:
    """Seconds per activity for each track ID."""
    people: dict[int, dict] = {}
    for segment in segments:
        row = people.setdefault(
            segment.track_id, {"track_id": segment.track_id, **dict.fromkeys(ACTIVITIES, 0.0), "inactive": 0.0}
        )
        row[segment.activity] += segment.duration_s
        row["inactive"] += segment.inactive_s
    return [people[track_id] for track_id in sorted(people)]


def summarize_zone_activity(
    segments: list[ActivitySegment], visits: list[ZoneVisitRecord], now_s: float
) -> dict[str, dict[str, float]]:
    """zone_id -> seconds per activity, counting only the time people were in that zone."""
    result: dict[str, dict[str, float]] = {}
    by_track: dict[int, list[ActivitySegment]] = {}
    for segment in segments:
        by_track.setdefault(segment.track_id, []).append(segment)
    for visit in visits:
        row = result.setdefault(visit.zone_id, dict.fromkeys(ACTIVITIES, 0.0))
        visit_end = now_s if visit.exit_s is None else visit.exit_s
        for segment in by_track.get(visit.track_id, []):
            overlap = min(visit_end, segment.end_s) - max(visit.entry_s, segment.start_s)
            row[segment.activity] += max(0.0, overlap)
    return result
