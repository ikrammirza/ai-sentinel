"""Who appears to be talking with whom, from one picture. No sound is used: "talking" means two people
close together who face each other with their heads up, are not walking, and do not have their hands in
a work region (two people working at the same bench are not counted as chatting; a bowed head is looking
at something in the hands). Pure functions.
"""

from __future__ import annotations

import numpy as np

from sentinel import config
from sentinel.behaviour.cues import FACING_AWAY, FACING_CAMERA, PersonCues, angle_between


def facing_score(person: PersonCues, other: PersonCues) -> float:
    """1 when the face points at the other person, 0.4 when the direction is unknown (towards or away
    from the camera), 0 when it points elsewhere and -1 when it points away from them. A conversation
    needs 1 from both (or the face-to-face-along-the-camera case in is_conversation)."""
    head, target = person.head, other.head
    if head is None or head.direction is None or head.centre is None:
        return 0.4
    goal = (target.centre if target is not None and target.centre is not None else other.shoulder) - head.centre
    angle = angle_between(head.direction, goal)
    if angle <= config.CHAT_FACING_ANGLE:
        return 1.0
    return 0.0 if angle <= 100 else -1.0


def is_conversation(a: PersonCues, b: PersonCues, a_walking: bool, b_walking: bool) -> bool:
    if not (a.body and b.body) or a_walking or b_walking or a.hands_in or b.hands_in:
        return False
    if (a.head is not None and a.head.down) or (b.head is not None and b.head.down):
        return False
    small, large = sorted((a.torso, b.torso))
    if small <= 0 or large / small > config.CHAT_MAX_SIZE_RATIO:
        return False  # very different sizes: one is far behind the other, close only in the picture
    distance = float(np.hypot(*(a.shoulder - b.shoulder)))
    if distance > config.CHAT_MAX_DISTANCE * (a.torso + b.torso) / 2:
        return False
    sa, sb = facing_score(a, b), facing_score(b, a)
    if min(sa, sb) < 0:
        return False
    if sa >= 1.0 and sb >= 1.0:  # both faces point at each other
        return True
    # One face pointing at the other is not enough: in the picture, a person looking at something in their
    # hands or beyond the other person points the same way.
    # One faces the camera and the other turns their back to it: face to face along the camera's view,
    # but only when the one with their back to the camera stands in front (nearer: bigger and lower in
    # the picture). Otherwise both may simply be looking the same way, one behind the other.
    facing = {p.head.facing: p for p in (a, b) if p.head is not None}
    if set(facing) != {FACING_CAMERA, FACING_AWAY} or len(facing) != 2:
        return False
    front, back = facing[FACING_AWAY], facing[FACING_CAMERA]
    return front.torso >= back.torso and front.shoulder[1] >= back.shoulder[1]


def conversation_partners(people: dict[int, PersonCues], walking: dict[int, bool]) -> dict[int, int]:
    """track_id -> the nearest person they appear to be talking with, for this picture."""
    partners: dict[int, tuple[float, int]] = {}
    ids = sorted(people)
    for i, a_id in enumerate(ids):
        for b_id in ids[i + 1 :]:
            a, b = people[a_id], people[b_id]
            if not is_conversation(a, b, walking.get(a_id, False), walking.get(b_id, False)):
                continue
            distance = float(np.hypot(*(a.shoulder - b.shoulder)))
            for me, other in ((a_id, b_id), (b_id, a_id)):
                if me not in partners or distance < partners[me][0]:
                    partners[me] = (distance, other)
    return {track_id: other for track_id, (_, other) in partners.items()}
