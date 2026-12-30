"""Behaviours that BehaviourMonitor reports, and how each counts for a zone's work profile.

The names say what was SEEN, not what was achieved: "hands at work area" means a wrist was inside a
work region, not that useful work was done. "unclear" is a real answer, used whenever the body,
the hands or the work regions do not allow a judgement.
"""

from __future__ import annotations

PHONE_CALL = "phone_call"  # a hand held at the ear
PHONE_USE = "phone_use"  # a phone seen in the hands (not at the ear)
CHATTING = "chatting"  # close to another person and facing them, both not busy and not walking
HANDS_AT_WORK = "hands_at_work"  # a wrist inside a work region
ATTENDING = "attending"  # facing a work region (panel, screen...) without the hands in it
MOVING = "moving"  # walking
IDLE = "idle"  # hands visible, work regions drawn, but none of the cues above
UNCLEAR = "unclear"  # not enough of the body, hands hidden, or no work regions to judge against

BEHAVIOURS = (PHONE_CALL, PHONE_USE, CHATTING, HANDS_AT_WORK, ATTENDING, MOVING, IDLE, UNCLEAR)

LABELS = {
    PHONE_CALL: "On a call (hand at ear)",
    PHONE_USE: "Using a phone",
    CHATTING: "Talking with someone",
    HANDS_AT_WORK: "Hands at work area",
    ATTENDING: "Facing work area",
    MOVING: "Moving",
    IDLE: "Idle (no work cues)",
    UNCLEAR: "Unclear",
}

# Short ASCII text for the labelled picture (the video font has no other letters).
PICTURE_LABELS = {
    PHONE_CALL: "PHONE CALL",
    PHONE_USE: "PHONE",
    CHATTING: "TALKING",
    HANDS_AT_WORK: "HANDS AT WORK",
    ATTENDING: "FACING WORK",
    MOVING: "MOVING",
    IDLE: "IDLE",
    UNCLEAR: "",
}

# How a behaviour counts in the summary. Not a productivity score: a summary of the cues.
ENGAGED = "engaged"  # cues that fit the work of the zone
NOT_ENGAGED = "not_engaged"  # phone, conversation, or no work cue at all
IN_TRANSIT = "in_transit"  # walking: may be part of the job (fetching parts) or not
NO_JUDGEMENT = "no_judgement"

ENGAGEMENT_LABELS = {
    ENGAGED: "Work cues",
    NOT_ENGAGED: "No work cues",
    IN_TRANSIT: "In transit",
    NO_JUDGEMENT: "Cannot tell",
}


def engagement(behaviour: str, work_profile: str | None) -> str:
    """How one behaviour counts in a zone with this work profile (None: outside every zone).

    Facing the work region counts as work cues where watching is part of the job (a machine running,
    a screen), and as cannot tell for hands-on work (it may be reading a drawing, or just looking).
    """
    if behaviour == HANDS_AT_WORK:
        return ENGAGED
    if behaviour == ATTENDING:
        return ENGAGED if work_profile in ("machine_tending", "computer_work") else NO_JUDGEMENT
    if behaviour in (PHONE_CALL, PHONE_USE, CHATTING, IDLE):
        return NOT_ENGAGED
    if behaviour == MOVING:
        return IN_TRANSIT
    return NO_JUDGEMENT
