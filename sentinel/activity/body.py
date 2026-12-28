"""Body keypoints for AI Sentinel's activity analysis.

Works on the 17 COCO keypoints (x, y, confidence) that the pose model returns for each person.
Distances are measured in torso lengths, so they do not depend on how far away a person is.
"""

from __future__ import annotations

import numpy as np

# COCO keypoint indices.
SHOULDERS = (5, 6)
ARMS = (7, 8, 9, 10)  # elbows and wrists
HIPS = (11, 12)
KNEES = (13, 14)

# Hidden legs still get a low-confidence position that usually points the right way. These
# limits are low on purpose; the vote over ACTIVITY_WINDOW_S filters out single bad frames.
MIN_SHOULDER_CONF = 0.30
MIN_HIP_CONF = 0.10
MIN_KNEE_CONF = 0.03
MIN_ARM_CONF = 0.50


def body_frame(keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return (shoulder centre, hip centre, torso length), or None when not visible."""
    if (
        keypoints[SHOULDERS, 2].min() < MIN_SHOULDER_CONF
        or keypoints[HIPS, 2].min() < MIN_HIP_CONF
    ):
        return None
    shoulder = keypoints[SHOULDERS, :2].mean(axis=0)
    hip = keypoints[HIPS, :2].mean(axis=0)
    torso = float(np.hypot(*(hip - shoulder)))
    return (shoulder, hip, torso) if torso >= 10 else None
