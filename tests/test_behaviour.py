"""Unit test for the rule-based behaviour cues (sentinel/behaviour), on synthetic body points.

These pin the RULES (what each cue means geometrically); they say nothing about how well the rules
work on real footage. That is measured with sentinel/groundtruth on labelled videos.
Run from the project folder: python tests/test_behaviour.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.behaviour import labels  # noqa: E402
from sentinel.behaviour.cues import FACING_AWAY, FACING_CAMERA, FACING_SIDE, person_cues  # noqa: E402
from sentinel.behaviour.monitor import BehaviourMonitor, Sample, decide  # noqa: E402
from sentinel.behaviour.phone import PhoneSighting, associate  # noqa: E402
from sentinel.behaviour.regions import RegionGeometry, WorkRegion  # noqa: E402
from sentinel.behaviour.social import conversation_partners  # noqa: E402
from sentinel.behaviour.summary import engagement_seconds  # noqa: E402

failures: list[str] = []
FRAME = np.zeros((1000, 1000, 3), np.uint8)  # 1000 x 1000: normalized 0.1 = 100 px
BENCH = WorkRegion("1", "z", "Bench", "bench", ((0.55, 0.20), (0.70, 0.20), (0.70, 0.30), (0.55, 0.30)))
PANEL = WorkRegion("2", "z", "Panel", "machine_panel", ((0.55, 0.12), (0.70, 0.12), (0.70, 0.22), (0.55, 0.22)))


def check(label: str, ok: bool) -> None:
    print(("ok   " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def person(x: float = 500, face: str = "right", head_down: bool = False, left_wrist=None, right_wrist=None) -> np.ndarray:
    """A standing person: shoulders at y 200, hips at y 300 (torso 100 px), centred on x.
    face: 'right' or 'left' (profile, one ear seen), 'camera' (both ears, nose between), 'away' (no face)."""
    kp = np.zeros((17, 3))
    kp[5], kp[6] = (x - 20, 200, 0.9), (x + 20, 200, 0.9)
    kp[11], kp[12] = (x - 15, 300, 0.9), (x + 15, 300, 0.9)
    nose_y = 185 if head_down else 150
    if face == "right":
        kp[0], kp[4] = (x + 40, nose_y, 0.9), (x + 5, 150, 0.9)
    elif face == "left":
        kp[0], kp[3] = (x - 40, nose_y, 0.9), (x - 5, 150, 0.9)
    elif face == "camera":
        kp[0], kp[1], kp[2], kp[3], kp[4] = (x, nose_y, 0.9), (x - 8, 145, 0.9), (x + 8, 145, 0.9), (x - 18, 150, 0.9), (x + 18, 150, 0.9)
    elif face == "away":
        kp[3], kp[4] = (x - 18, 150, 0.6), (x + 18, 150, 0.6)
    if left_wrist is not None:
        kp[9] = (*left_wrist, 0.8)
    if right_wrist is not None:
        kp[10] = (*right_wrist, 0.8)
    return kp


def geometry(*regions: WorkRegion) -> RegionGeometry:
    g = RegionGeometry(list(regions))
    g.ensure(1000, 1000)
    return g


def check_single_picture_cues() -> None:
    cues = person_cues(person(face="right"), None)
    check("profile: face points right", cues.head.facing == FACING_SIDE and cues.head.direction[0] > 0.9)
    check("frontal face: facing the camera", person_cues(person(face="camera"), None).head.facing == FACING_CAMERA)
    check("no face points: facing away", person_cues(person(face="away"), None).head.facing == FACING_AWAY)
    check("upright head is not down", cues.head.down is False)
    check("bowed head is down", person_cues(person(head_down=True), None).head.down is True)

    check("one wrist at the ear: hand at ear", person_cues(person(right_wrist=(510, 160)), None).hand_at_ear)
    check("both wrists at the head: not a call", not person_cues(person(left_wrist=(495, 155), right_wrist=(510, 160)), None).hand_at_ear)
    check("wrist near the ear but below the shoulders: no", not person_cues(person(right_wrist=(510, 240)), None).hand_at_ear)
    check("wrist at the hip: no", not person_cues(person(right_wrist=(520, 300)), None).hand_at_ear)

    check("head down, free hand in front: phone posture", person_cues(person(head_down=True, right_wrist=(500, 250)), None).phone_posture)
    check("head up, hand in front: no phone posture", not person_cues(person(right_wrist=(500, 250)), None).phone_posture)
    busy = person_cues(person(head_down=True, right_wrist=(600, 250)), geometry(BENCH))
    check("head down, hand on the bench: no phone posture", not busy.phone_posture and busy.hands_in == ("1",))

    check("wrist outside every region: no hands in", person_cues(person(right_wrist=(400, 250)), geometry(BENCH)).hands_in == ())
    facing = person_cues(person(face="right"), geometry(PANEL))
    check("face pointing at the panel: facing it", facing.facing_regions == ("2",))
    check("face pointing away from the panel: not facing", person_cues(person(face="left"), geometry(PANEL)).facing_regions == ())
    hidden = person()  # torso hidden: nothing can be judged
    hidden[11:13, 2] = 0
    check("no torso: no body, no cues", not person_cues(hidden, geometry(BENCH)).body)


def check_conversation() -> None:
    a, b = person_cues(person(500, "right"), None), person_cues(person(700, "left"), None)
    check("two people facing each other, close: talking", conversation_partners({1: a, 2: b}, {}) == {1: 2, 2: 1})
    check("same pair, one walking: not talking", conversation_partners({1: a, 2: b}, {2: True}) == {})
    one_way = {1: person_cues(person(500, "right"), None), 2: person_cues(person(700, "camera"), None)}
    check("one faces the other, the other faces the camera: not enough", conversation_partners(one_way, {}) == {})
    deeper = person_cues(person(700, "left"), None)
    deeper = deeper.__class__(**{**deeper.__dict__, "torso": 145.0})
    check("facing each other but at clearly different depths: not talking",
          conversation_partners({1: person_cues(person(500, "right"), None), 2: deeper}, {}) == {})
    away = person_cues(person(700, "right"), None)
    check("one faces away from the other: not talking", conversation_partners({1: a, 2: away}, {}) == {})
    far = person_cues(person(950, "left"), None)
    check("too far apart: not talking", conversation_partners({1: person_cues(person(300, "right"), None), 2: far}, {}) == {})
    busy = person_cues(person(500, "right", right_wrist=(600, 250)), geometry(BENCH))
    check("hands in a work region: working together, not talking", conversation_partners({1: busy, 2: b}, {}) == {})
    cam = person_cues(person(500, "camera"), None)
    front = person_cues(person(650, "away"), None)
    front = front.__class__(**{**front.__dict__, "torso": 110.0, "shoulder": front.shoulder + [0, 20]})  # nearer
    check("face to face along the camera's view (back to the camera, in front): talking",
          conversation_partners({1: cam, 2: front}, {}) == {1: 2, 2: 1})
    behind = person_cues(person(650, "away"), None)
    behind = behind.__class__(**{**behind.__dict__, "torso": 90.0, "shoulder": behind.shoulder - [0, 20]})  # further away
    check("back to the camera but standing behind: both look the same way, not talking",
          conversation_partners({1: cam, 2: behind}, {}) == {})
    bowed = person_cues(person(700, "left", head_down=True), None)
    check("a bowed head (looking at something in the hands): not talking",
          conversation_partners({1: person_cues(person(500, "right"), None), 2: bowed}, {}) == {})
    both = person_cues(person(650, "camera"), None)
    check("both face the camera side by side: not talking", conversation_partners({1: cam, 2: both}, {}) == {})


def check_decide() -> None:
    def samples(n, **cue_kwargs) -> list[Sample]:
        kp = person(**cue_kwargs)
        cues = person_cues(kp, geometry(BENCH, PANEL))
        return [Sample(i * 0.25, cues) for i in range(n)]

    check("hand at ear most of the window: phone call",
          decide(samples(12, right_wrist=(510, 160)), True).behaviour == labels.PHONE_CALL)
    seen = [Sample(s.t, s.cues, phone=(i in (2, 6))) for i, s in enumerate(samples(12, right_wrist=(400, 250)))]
    check("phone seen twice: phone use", decide(seen, True).behaviour == labels.PHONE_USE)
    once = [Sample(s.t, s.cues, phone=(i == 2)) for i, s in enumerate(samples(12, right_wrist=(400, 250)))]
    check("phone seen once without phone posture: not phone use", decide(once, True).behaviour != labels.PHONE_USE)
    bench = decide(samples(12, right_wrist=(600, 250)), True, {"1": "Bench"})
    check("hand on the bench: hands at work (region named)", bench.behaviour == labels.HANDS_AT_WORK and bench.detail == {"region": "Bench"})
    check("facing the panel, hands free: facing work",
          decide(samples(12, face="right", right_wrist=(450, 290)), True).behaviour == labels.ATTENDING)
    check("hands visible, no cue: idle", decide(samples(12, face="left", right_wrist=(450, 290)), True).behaviour == labels.IDLE)
    no_regions = decide(samples(12, face="left", right_wrist=(450, 290)), False)
    check("no work regions drawn: unclear, not idle", no_regions.behaviour == labels.UNCLEAR and no_regions.detail["reason"] == "no work regions or objects")
    hidden = decide(samples(12, face="left"), True)
    check("hands hidden: unclear", hidden.behaviour == labels.UNCLEAR and hidden.detail["reason"] == "hands not visible")
    walking = [Sample(s.t, s.cues, walking=True) for s in samples(12, right_wrist=(450, 290))]
    check("walking most of the window: moving", decide(walking, True).behaviour == labels.MOVING)
    bending = [Sample(s.t, s.cues, walking=i < 7) for i, s in enumerate(samples(12, right_wrist=(600, 250)))]
    check("hands on the bench the whole time while the hips move: hands at work", decide(bending, True).behaviour == labels.HANDS_AT_WORK)
    passing = [Sample(s.t, s.cues if i < 4 else samples(1, right_wrist=(450, 290))[0].cues, walking=True)
               for i, s in enumerate(samples(12, right_wrist=(600, 250)))]
    check("walking past a bench, hand in it briefly: moving", decide(passing, True).behaviour == labels.MOVING)
    talking = [Sample(s.t, s.cues, partner=7) for s in samples(12, right_wrist=(450, 290))]
    result = decide(talking, True)
    check("facing a person most of the window: talking, partner kept", result.behaviour == labels.CHATTING and result.detail == {"partner": 7})
    short = [Sample(s.t, s.cues, partner=7 if i < 4 else None) for i, s in enumerate(samples(12, right_wrist=(450, 290)))]
    check("facing a person a third of the window: not talking", decide(short, True).behaviour != labels.CHATTING)


class FakePhone:
    def __init__(self, found: bool) -> None:
        self.found, self.calls = found, []

    def find(self, frame, bbox, keypoints, torso):
        self.calls.append(bbox)
        return PhoneSighting((500, 150, 520, 180), 0.8, "head") if self.found else None


def check_monitor() -> None:
    phone = FakePhone(found=True)
    monitor = BehaviourMonitor([BENCH], window_s=3.0, lost_timeout_s=2.0, phone=phone)
    det = lambda kp: [{"track_id": 1, "bbox": (450, 100, 550, 500), "keypoints": kp}]  # noqa: E731
    t = 0.0
    while t < 5.0:  # a call: hand at ear, 10 pictures per second
        monitor.update(FRAME, det(person(right_wrist=(510, 160))), t)
        t = round(t + 0.1, 3)
    check("call held: phone call", monitor.current() == {1: labels.PHONE_CALL})
    check("start-up period belongs to the first behaviour", monitor.segments[0].start_s == 0.0 and len(monitor.segments) == 1)
    check("phone checks limited to one per second", 4 <= len(phone.calls) <= 6)
    check("phone seen during the call is recorded", monitor.segments[0].detail.get("phone_seen", 0) >= 1)
    while t < 10.0:  # then hands on the bench
        monitor.update(FRAME, det(person(right_wrist=(600, 250))), t)
        t = round(t + 0.1, 3)
    check("then hands on the bench: hands at work", monitor.current() == {1: labels.HANDS_AT_WORK})
    first, second = monitor.segments[0], monitor.segments[-1]
    check("two periods that meet without overlap", len(monitor.segments) == 2 and first.end_s == second.start_s)
    check("the switch waits for the window and the confirmation", 6.0 <= second.start_s <= 8.5)
    check("hands on the bench never ask for a phone check", len(phone.calls) <= 6)
    monitor.update(None, [], 13.0)
    check("a lost person is no longer current", monitor.current() == {})

    brief = BehaviourMonitor([BENCH], window_s=3.0, phone=None)
    for i in range(50):  # 5 s on the bench with one 0.3 s hand-to-ear moment
        wrist = (510, 160) if 20 <= i < 23 else (600, 250)
        brief.update(FRAME, det(person(right_wrist=wrist)), i * 0.1)
    check("a brief hand-to-ear moment changes nothing", [s.behaviour for s in brief.segments] == [labels.HANDS_AT_WORK])


def check_phone_association() -> None:
    kp = person(right_wrist=(600, 250))
    near_hand = associate([((590, 240, 610, 270), 0.6)], kp, 100.0)
    check("phone at the wrist belongs to the person", near_hand is not None and near_hand.near == "hand")
    check("phone far from hands and head is ignored", associate([((900, 900, 920, 930), 0.9)], kp, 100.0) is None)
    best = associate([((590, 240, 610, 270), 0.4), ((595, 245, 615, 275), 0.7)], kp, 100.0)
    check("most confident nearby phone wins", best is not None and best.confidence == 0.7)


def check_engagement() -> None:
    check("hands at work: work cues everywhere", labels.engagement(labels.HANDS_AT_WORK, "hands_on") == labels.ENGAGED)
    check("facing the machine while it runs: work cues", labels.engagement(labels.ATTENDING, "machine_tending") == labels.ENGAGED)
    check("facing the bench without hands: cannot tell", labels.engagement(labels.ATTENDING, "hands_on") == labels.NO_JUDGEMENT)
    check("phone: no work cues", labels.engagement(labels.PHONE_CALL, "computer_work") == labels.NOT_ENGAGED)
    check("unclear: cannot tell", labels.engagement(labels.UNCLEAR, None) == labels.NO_JUDGEMENT)
    check("every behaviour has a label", set(labels.LABELS) == set(labels.BEHAVIOURS) == set(labels.PICTURE_LABELS))


def check_engagement_seconds() -> None:
    behaviours = [
        {"track_id": 1, "behaviour": labels.ATTENDING, "start_s": 0.0, "end_s": 10.0},
        {"track_id": 1, "behaviour": labels.PHONE_CALL, "start_s": 10.0, "end_s": 14.0},
    ]
    visits = [  # in the machine zone from 2 to 6 s, in the bench zone from 6 s on (still inside)
        {"track_id": 1, "session_zone_id": 1, "entry_s": 2.0, "exit_s": 6.0},
        {"track_id": 1, "session_zone_id": 2, "entry_s": 6.0, "exit_s": None},
    ]
    result = engagement_seconds(behaviours, visits, {1: "machine_tending", 2: "hands_on"}, now_s=14.0)
    check("facing work counts with the profile of the zone the person stood in",
          result == {1: {labels.NO_JUDGEMENT: 2.0 + 4.0, labels.ENGAGED: 4.0, labels.NOT_ENGAGED: 4.0}})


def main() -> int:
    check_single_picture_cues()
    check_conversation()
    check_decide()
    check_monitor()
    check_phone_association()
    check_engagement()
    check_engagement_seconds()
    print("RESULT:", "PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
