"""Body movement for AI Sentinel: moving, still, or hidden (cannot be judged).

Pure functions on short windows of body samples (see activity/monitor.py), plus helpers on the
resulting periods. All times are VIDEO seconds; distances are in torso lengths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sentinel import config
from sentinel.intervals import Interval

MOVING = "moving"
STILL = "still"
HIDDEN = "hidden"  # arms not visible, so working and idle look the same


@dataclass
class MotionPeriod:
    """A period in which one person was moving, still, or could not be judged."""

    track_id: int
    state: str
    start_s: float
    end_s: float


def hip_speed(samples: Sequence, window_s: float) -> float | None:
    """Movement of the hips in torso lengths per second, or None with too little data.

    samples: objects with .t, .hip and .torso, oldest first, covering about window_s.
    """
    if len(samples) < 3 or samples[-1].t - samples[0].t < window_s * 0.6:
        return None
    items = list(samples)
    third = max(1, len(items) // 3)  # averaging both ends suppresses keypoint jitter
    first, last = items[:third], items[-third:]
    distance = np.hypot(*(np.mean([s.hip for s in last], axis=0) - np.mean([s.hip for s in first], axis=0)))
    seconds = np.mean([s.t for s in last]) - np.mean([s.t for s in first])
    return float(distance / np.median([s.torso for s in items]) / seconds)


def observe_motion(samples: Sequence, speed: float | None) -> str:
    """MOVING, STILL or HIDDEN for one window. samples need .arms (NaN when not visible) and .torso."""
    if speed is None:
        return HIDDEN
    if speed >= config.STILL_BODY_SPEED:
        return MOVING
    arms = np.stack([s.arms for s in samples])
    visible = ~np.isnan(arms).any(axis=(0, 2))
    if not visible.any():
        return HIDDEN
    spread = np.sqrt(arms[:, visible].var(axis=0).sum(axis=1)).max()
    return STILL if spread / np.median([s.torso for s in samples]) < config.STILL_ARM_SPREAD else MOVING


def still_runs(motion: list[MotionPeriod]) -> list[Interval]:
    """Periods without movement. Short gaps (hands hidden, new track ID) do not end a run;
    confirmed movement does."""
    runs: list[list[float]] = []
    open_run = False
    for period in sorted(motion, key=lambda p: p.start_s):
        if period.state == STILL:
            if open_run and period.start_s - runs[-1][1] <= config.REJOIN_GAP_S:
                runs[-1][1] = max(runs[-1][1], period.end_s)
            else:
                runs.append([period.start_s, period.end_s])
            open_run = True
        elif period.state != HIDDEN:
            open_run = False
    return [(start, end) for start, end in runs]
