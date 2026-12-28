"""Posture for AI Sentinel: standing, sitting, walking or unknown.

classify_posture() judges one set of body keypoints; ActivityMonitor (activity/monitor.py) votes
over a short window and adds walking from hip speed. It is a set of geometric rules, not a trained
classifier, and assumes a FIXED camera. All distances are in torso lengths. No Streamlit imports.

"unknown" is a real answer: it is used whenever the legs are not visible enough to decide.
"""

from __future__ import annotations

import math

import numpy as np

from sentinel.activity.body import HIPS, KNEES, MIN_KNEE_CONF, body_frame

STANDING = "standing"
WALKING = "walking"
SITTING = "sitting"
UNKNOWN = "unknown"
ACTIVITIES = (STANDING, WALKING, SITTING, UNKNOWN)


def classify_posture(keypoints: np.ndarray, frame_height: int) -> str | None:
    """Return SITTING, STANDING or None (cannot tell) for one 17x3 keypoint array.

    Uses the direction of the thighs: down when standing, sideways when sitting. When a person
    sits facing the camera, the thighs look short instead.
    """
    body = body_frame(keypoints)
    if body is None:
        return None
    shoulder, hip, torso = body
    if hip[1] - shoulder[1] < 0.5 * torso:
        return None  # bent far over or lying down

    angle_sum = drop_sum = weight_sum = 0.0
    cut_off = False  # knee pushed onto the bottom edge: the real one is below the picture
    for hip_i, knee_i in zip(HIPS, KNEES):
        weight = float(keypoints[knee_i, 2])
        if weight < MIN_KNEE_CONF:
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
