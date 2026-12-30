"""Behaviour cues from one set of body points (the 17 COCO keypoints of the pose model).

Pure functions, no model and no Streamlit. All distances are in torso lengths (shoulder centre to hip
centre), so they do not depend on how far away a person is. Everything is judged in the 2-D picture:
"facing" means where the face points IN THE PICTURE, which is a rough estimate of where a person looks,
best from a camera that sees people from the side or at an angle, poor from straight above.

COCO keypoints: 0 nose, 1-2 eyes, 3-4 ears (left, right), 5-6 shoulders, 7-8 elbows, 9-10 wrists,
11-12 hips, 13-14 knees, 15-16 ankles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sentinel import config
from sentinel.activity.body import body_frame
from sentinel.behaviour.regions import RegionGeometry

NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
WRISTS = (9, 10)

FACING_CAMERA = "camera"  # the face is turned towards the camera: direction in the picture unknown
FACING_AWAY = "away"  # the back of the head is seen
FACING_SIDE = "side"  # the face points somewhere in the picture: direction known
FACING_UNKNOWN = "unknown"


@dataclass(frozen=True)
class HeadPose:
    centre: np.ndarray | None  # head centre, pixels
    direction: np.ndarray | None  # unit vector in the picture where the face points (FACING_SIDE only)
    facing: str
    down: bool | None  # head bowed (looking down); None when the nose is not seen


@dataclass(frozen=True)
class PersonCues:
    """What one set of body points shows. body is False when the torso was not found: then nothing
    else can be judged and every other field is empty."""

    body: bool
    shoulder: np.ndarray | None = None
    torso: float = 0.0
    head: HeadPose | None = None
    wrists_visible: bool = False
    hand_at_ear: bool = False
    phone_posture: bool = False  # head down with a free hand in front of the body: worth a phone check
    hands_in: tuple[str, ...] = ()  # work regions a wrist is in
    facing_regions: tuple[str, ...] = ()  # work regions the face points at


NO_BODY = PersonCues(body=False)


def _visible(keypoints: np.ndarray, index: int, min_conf: float) -> bool:
    return float(keypoints[index, 2]) >= min_conf


def _unit(vector: np.ndarray) -> np.ndarray | None:
    length = float(np.hypot(*vector))
    return vector / length if length > 1e-6 else None


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between two picture vectors (0 = same direction)."""
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ ub)))))


def head_pose(keypoints: np.ndarray, shoulder: np.ndarray, torso: float) -> HeadPose:
    """Where the head is and where the face points in the picture.

    - nose and one ear seen: a profile; the face points from the ear to the nose.
    - nose and both ears seen: towards the camera when the nose is midway between the ears, otherwise
      turned to the side of the nose.
    - ears or shoulders seen but no nose and no eyes: the back of the head (facing away).
    """
    conf = config.FACE_POINT_CONF
    nose = keypoints[NOSE, :2] if _visible(keypoints, NOSE, conf) else None
    eyes = [keypoints[i, :2] for i in (LEFT_EYE, RIGHT_EYE) if _visible(keypoints, i, conf)]
    ears = [keypoints[i, :2] for i in (LEFT_EAR, RIGHT_EAR) if _visible(keypoints, i, conf)]

    face = ([nose] if nose is not None else []) + eyes
    if ears:
        centre = np.mean(ears, axis=0)
    elif face:
        centre = np.mean(face, axis=0)
    else:
        centre = None

    down = None
    if nose is not None:
        down = bool((shoulder[1] - nose[1]) / torso < config.HEAD_DOWN_RISE)

    if nose is None and not eyes:  # the torso was found (see person_cues), the face was not
        return HeadPose(centre, None, FACING_AWAY, None)
    if nose is None:
        return HeadPose(centre, None, FACING_UNKNOWN, down)
    if len(ears) == 1:
        return HeadPose(centre, _unit(nose - ears[0]), FACING_SIDE, down)
    if len(ears) == 2:
        span = float(np.hypot(*(ears[1] - ears[0])))
        offset = float(nose[0] - centre[0])
        if span < 1e-6 or abs(offset) / span < 0.25:
            return HeadPose(centre, None, FACING_CAMERA, down)
        return HeadPose(centre, _unit(nose - centre), FACING_SIDE, down)
    # Nose (and maybe eyes) without ears: a face seen from the front, close up or with ears covered.
    return HeadPose(centre, None, FACING_CAMERA if len(eyes) == 2 else FACING_UNKNOWN, down)


def hand_at_ear(keypoints: np.ndarray, shoulder: np.ndarray, torso: float, head: HeadPose) -> bool:
    """Exactly one wrist held at the ear (or at the head when the ears are hidden) and above the
    shoulders. Both hands at the head is a different gesture (stretching, adjusting a cap)."""
    targets = [keypoints[i, :2] for i in (LEFT_EAR, RIGHT_EAR) if _visible(keypoints, i, config.FACE_POINT_CONF)]
    if not targets and head.centre is not None:
        targets = [head.centre]
    if not targets:
        return False
    limit = config.HAND_EAR_MAX_DISTANCE * torso
    at_ear = 0
    for wrist in WRISTS:
        if not _visible(keypoints, wrist, config.WRIST_CONF):
            continue
        point = keypoints[wrist, :2]
        near = min(float(np.hypot(*(point - t))) for t in targets) <= limit
        raised = point[1] <= shoulder[1] + 0.05 * torso
        at_ear += near and raised
    return at_ear == 1


def phone_posture(
    keypoints: np.ndarray, shoulder: np.ndarray, hip: np.ndarray, torso: float, head: HeadPose, busy_wrists: set[int]
) -> bool:
    """Head bowed and a wrist in front of the upper body that is not in a work region. Bench work
    looks the same, which is why this only asks for a phone check and never decides by itself."""
    if not head.down:
        return False
    for wrist in WRISTS:
        if wrist in busy_wrists or not _visible(keypoints, wrist, config.WRIST_CONF):
            continue
        x, y = keypoints[wrist, :2]
        in_front = abs(x - shoulder[0]) <= 0.8 * torso and shoulder[1] - 0.1 * torso <= y <= hip[1] + 0.1 * torso
        if in_front:
            return True
    return False


def person_cues(keypoints: np.ndarray, geometry: RegionGeometry | None) -> PersonCues:
    """All single-picture cues for one person. geometry: the work regions in pixels (may be None)."""
    body = body_frame(keypoints)
    if body is None:
        return NO_BODY
    shoulder, hip, torso = body
    head = head_pose(keypoints, shoulder, torso)

    hands_in: list[str] = []
    busy: set[int] = set()
    visible = [w for w in WRISTS if _visible(keypoints, w, config.WRIST_CONF)]
    if geometry is not None:
        for wrist in visible:
            hit = geometry.containing(keypoints[wrist, :2])
            if hit:
                busy.add(wrist)
                hands_in.extend(r for r in hit if r not in hands_in)

    facing: list[str] = []
    if geometry is not None and head.direction is not None and head.centre is not None:
        for region_id, centroid in geometry.centroids.items():
            if angle_between(head.direction, centroid - head.centre) <= config.LOOK_MAX_ANGLE:
                facing.append(region_id)

    return PersonCues(
        body=True,
        shoulder=shoulder,
        torso=torso,
        head=head,
        wrists_visible=bool(visible),
        hand_at_ear=hand_at_ear(keypoints, shoulder, torso, head),
        phone_posture=phone_posture(keypoints, shoulder, hip, torso, head, busy),
        hands_in=tuple(hands_in),
        facing_regions=tuple(facing),
    )
