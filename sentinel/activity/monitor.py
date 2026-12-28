"""Activity monitoring for AI Sentinel: posture and movement of every tracked person over time.

Combines activity/posture.py (standing, sitting, walking, unknown) and activity/motion.py (moving,
still, hidden) into segments per track ID. All times are VIDEO seconds. No Streamlit imports.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from sentinel import config
from sentinel.activity.body import ARMS, MIN_ARM_CONF, body_frame
from sentinel.activity.motion import HIDDEN, STILL, MotionPeriod, hip_speed, observe_motion
from sentinel.activity.posture import ACTIVITIES, SITTING, STANDING, UNKNOWN, WALKING, classify_posture
from sentinel.zones.presence import ZoneVisitRecord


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
    motion: MotionPeriod
    samples: deque[_Sample] = field(default_factory=deque)
    posture: str | None = None  # last posture with clear evidence
    posture_t: float = 0.0
    pending: str | None = None  # activity waiting to be confirmed
    pending_since: float = 0.0
    pending_motion: str | None = None
    pending_motion_since: float = 0.0


class ActivityMonitor:
    """Follows the activity and the movement of every tracked person."""

    def __init__(
        self,
        window_s: float = config.ACTIVITY_WINDOW_S,
        lost_timeout_s: float = config.LOST_TRACK_TIMEOUT_S,
    ) -> None:
        self.window_s = window_s
        self.lost_timeout_s = lost_timeout_s
        self.segments: list[ActivitySegment] = []
        self.motion: list[MotionPeriod] = []
        self._tracks: dict[int, _TrackActivity] = {}

    # ---------- queries ----------
    def current(self) -> dict[int, tuple[str, float]]:
        """track_id -> (activity, seconds without movement) for people being tracked."""
        return {
            track_id: (
                track.segment.activity,
                track.last_seen - track.motion.start_s if track.motion.state == STILL else 0.0,
            )
            for track_id, track in self._tracks.items()
        }

    def current_segment_numbers(self) -> set[int]:
        """Segments that may still change."""
        return {track.segment.segment_no for track in self._tracks.values()}

    def open_motion_periods(self) -> list[MotionPeriod]:
        """Movement periods that may still change."""
        return [track.motion for track in self._tracks.values()]

    # ---------- main entry point ----------
    def update(self, detections: list[dict], timestamp_s: float, frame_height: int) -> None:
        t = float(timestamp_s)
        for track_id in [
            tid for tid, track in self._tracks.items() if t - track.last_seen >= self.lost_timeout_s
        ]:
            del self._tracks[track_id]

        for det in detections:
            keypoints, track_id = det.get("keypoints"), det.get("track_id")
            if keypoints is None or track_id is None:
                continue
            track = self._tracks.get(track_id)
            if track is None:
                motion = MotionPeriod(track_id, HIDDEN, t, t)
                self.motion.append(motion)
                track = _TrackActivity(t, self._new_segment(track_id, UNKNOWN, t), motion)
                self._tracks[track_id] = track
            self._update_track(track, keypoints, t, frame_height)

    # ---------- internals ----------
    def _new_segment(self, track_id: int, activity: str, start_s: float) -> ActivitySegment:
        segment = ActivitySegment(len(self.segments) + 1, track_id, activity, start_s, start_s)
        self.segments.append(segment)
        return segment

    def _update_track(self, track: _TrackActivity, keypoints: np.ndarray, t: float, frame_height: int) -> None:
        elapsed = t - track.last_seen
        track.last_seen = t
        track.segment.end_s = t

        body = body_frame(keypoints)
        if body is not None:
            shoulder, hip, torso = body
            arms = (keypoints[ARMS, :2] - shoulder).astype(float)
            arms[keypoints[ARMS, 2] < MIN_ARM_CONF] = np.nan
            track.samples.append(_Sample(t, classify_posture(keypoints, frame_height), hip, torso, arms))
        while track.samples and t - track.samples[0].t > self.window_s:
            track.samples.popleft()

        speed = hip_speed(track.samples, self.window_s)
        self._set_activity(track, self._observe(track, speed, t), t)

        self._set_motion(track, observe_motion(track.samples, speed), t)
        if track.motion.state == STILL:
            track.segment.inactive_s += elapsed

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
        if segment.activity == UNKNOWN and track.pending_since - segment.start_s < self.window_s:
            segment.activity = activity  # the start-up period belongs to the first known activity
            return
        segment.end_s = track.pending_since
        track.segment = self._new_segment(segment.track_id, activity, track.pending_since)
        track.segment.end_s = t

    def _set_motion(self, track: _TrackActivity, state: str, t: float) -> None:
        period = track.motion
        period.end_s = t
        if state == period.state:
            track.pending_motion = None
            return
        if state != track.pending_motion:
            track.pending_motion, track.pending_motion_since = state, t
        since = track.pending_motion_since
        if t - since < config.MOTION_CONFIRM_S:
            return
        track.pending_motion = None
        if period.state == HIDDEN and since - period.start_s < self.window_s:
            period.state = state  # the start-up period belongs to the first known state
            return
        period.end_s = since
        track.motion = MotionPeriod(period.track_id, state, since, t)
        self.motion.append(track.motion)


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
