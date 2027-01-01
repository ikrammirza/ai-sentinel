"""Unit test for automatic objects and person-object interactions (sentinel/objects), with a fake detector
and synthetic body points.

These pin the RULES (when an interaction starts and ends, what it is called, how it is stored); they
say nothing about how well the detector finds objects in real footage.
Run from the project folder: python tests/test_objects.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel import config  # noqa: E402
from sentinel.behaviour import labels  # noqa: E402
from sentinel.behaviour.monitor import BehaviourMonitor  # noqa: E402
from sentinel.monitoring.session import SessionRecorder  # noqa: E402
from sentinel.objects.detector import ObjectSighting  # noqa: E402
from sentinel.objects.interactions import contacts  # noqa: E402
from sentinel.objects.scene import SceneObjects  # noqa: E402
from sentinel.objects.summary import interaction_totals, merged_seconds, object_use  # noqa: E402
from sentinel.objects.vocabulary import (  # noqa: E402
    HANDS_ON,
    HOLDING,
    LOOKING,
    SITTING,
    categorize,
    describe,
    load_vocabulary,
    parse_vocabulary,
)
from sentinel.objects.watcher import ObjectWatcher, in_hands  # noqa: E402
from sentinel.storage import migrate  # noqa: E402
from sentinel.storage.database import Database, InteractionRecord, ObjectRecord  # noqa: E402
from sentinel.vision.detector import draw_detections  # noqa: E402

failures: list[str] = []
FRAME = np.zeros((1000, 1000, 3), np.uint8)
VOCAB = parse_vocabulary("CNC lathe machine\nKeyboard\nWorkbench\nTorque wrench\nchair\nComputer monitor\n")
MACHINE = (540.0, 220.0, 700.0, 320.0)
BENCH = (400.0, 240.0, 800.0, 400.0)
KEYBOARD = (550.0, 250.0, 580.0, 270.0)
CHAIR = (470.0, 280.0, 540.0, 360.0)
MONITOR = (780.0, 120.0, 840.0, 180.0)


def check(label: str, ok: bool) -> None:
    print(("ok   " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def person(x: float = 500, face: str = "right", left_wrist=None, right_wrist=None) -> np.ndarray:
    """A standing person: shoulders at y 200, hips at y 300 (torso 100 px), centred on x, face in profile."""
    kp = np.zeros((17, 3))
    kp[5], kp[6] = (x - 20, 200, 0.9), (x + 20, 200, 0.9)
    kp[11], kp[12] = (x - 15, 300, 0.9), (x + 15, 300, 0.9)
    if face == "right":
        kp[0], kp[4] = (x + 40, 150, 0.9), (x + 5, 150, 0.9)
    elif face == "left":
        kp[0], kp[3] = (x - 40, 150, 0.9), (x - 5, 150, 0.9)
    if left_wrist is not None:
        kp[9] = (*left_wrist, 0.8)
    if right_wrist is not None:
        kp[10] = (*right_wrist, 0.8)
    return kp


def det(track_id: int, keypoints: np.ndarray, x: float = 500) -> dict:
    return {"label": "PERSON", "confidence": 0.9, "track_id": track_id, "bbox": (int(x - 60), 120, int(x + 60), 480),
            "keypoints": keypoints}


def seen(label: str, box, conf: float = 0.6) -> ObjectSighting:
    return ObjectSighting(label, categorize(label), box, conf)


class FakeDetector:
    """scene: returned for whole-picture searches; hand: for searches around a person."""

    def __init__(self, scene=(), hand=()) -> None:
        self.vocabulary = VOCAB
        self.scene, self.hand = list(scene), list(hand)
        self.disabled_reason = ""
        self.mode = "fake"
        self.whole, self.crops = 0, 0

    def detect(self, image, offset=(0, 0), imgsz=640, labels=None):
        if labels is None:
            self.whole += 1
            return list(self.scene)
        self.crops += 1
        return [s for s in self.hand if s.label in labels]


def check_vocabulary() -> None:
    v = load_vocabulary()
    check("the project's object list loads, without repeats", len(v.labels) == len({l.lower() for l in v.labels}) > 10)
    uncategorized = [l for l in v.labels if categorize(l) == "other"]
    check(f"every name in the list has a category (none: {uncategorized})", not uncategorized)
    check("repeated names are kept once", parse_vocabulary("Drum\n drum \n# note\n\nBarrel").labels == ("Drum", "Barrel"))
    expected = {
        "CNC lathe machine": "machine", "Drilling machine": "machine", "Electric drill": "hand_tool",
        "Angle grinder": "hand_tool", "Bench grinder": "machine", "Vernier caliper": "measuring",
        "Workbench": "workstation", "Machine vice": "workstation", "Finished product": "material",
        "Pipeline": "utility", "Metal pipe": "material", "Screwdriver": "hand_tool", "Screw": "material",
        "Emergency stop button": "control", "Fire extinguisher": "safety", "Keyboard": "computer",
        "chair": "seat", "Forklift": "handling", "Cardboard box": "container", "Something odd": "other",
    }
    wrong = {name: categorize(name) for name, cat in expected.items() if categorize(name) != cat}
    check(f"categories by keyword (wrong: {wrong})", not wrong)
    check("descriptions", describe("CNC lathe machine", HANDS_ON) == "operating the CNC lathe machine"
          and describe("Vernier caliper", HOLDING) == "measuring with the vernier caliper"
          and describe("Cardboard box", HOLDING) == "carrying the cardboard box"
          and describe("Computer monitor", LOOKING) == "looking at the computer monitor"
          and describe("chair", SITTING) == "sitting on the chair"
          and describe("Keyboard", HANDS_ON) == "typing on the keyboard")


def check_scene() -> None:
    scene = SceneObjects()
    scene.update([seen("CNC lathe machine", MACHINE, 0.3)], [], 0.0, (1000, 1000))
    check("one unsure sighting does not count yet", scene.current() == [])
    scene.update([seen("CNC milling machine", (545, 222, 702, 318), 0.2)], [], 3.0, (1000, 1000))
    current = scene.current()
    check("a second overlapping sighting is the same object, now counted", len(current) == 1 and current[0].sightings == 2)
    check("the name with most confidence wins", current[0].label == "CNC lathe machine")
    scene.update([seen("Keyboard", KEYBOARD, 0.9)], [], 6.0, (1000, 1000))
    check("one sure sighting counts at once", {o.label for o in scene.current()} == {"CNC lathe machine", "Keyboard"})
    for t in (9.0, 12.0):
        scene.update([seen("Keyboard", KEYBOARD, 0.9)], [MACHINE], t, (1000, 1000))
    check("an object hidden behind a person is not forgotten", "CNC lathe machine" in {o.label for o in scene.current()})
    for t in (15.0, 18.0, 21.0):
        scene.update([seen("Keyboard", KEYBOARD, 0.9)], [], t, (1000, 1000))
    check("an object missing from 3 searches is forgotten", {o.label for o in scene.current()} == {"Keyboard"})
    scene.update([seen("Welding helmet", (440, 120, 560, 480), 0.9)], [(440, 120, 560, 480)], 24.0, (1000, 1000))
    check("a 'sighting' that is a person is dropped", {o.label for o in scene.current()} == {"Keyboard"})
    check("boxes are stored normalized", scene.normalized_box(scene.current()[0]) == [0.55, 0.25, 0.58, 0.27])


def objects_at(*items) -> list:
    scene = SceneObjects()
    scene.update([seen(label, box, 0.9) for label, box in items], [], 0.0, (1000, 1000))
    return scene.current()


def check_contacts() -> None:
    objs = objects_at(("Workbench", BENCH), ("Keyboard", KEYBOARD))
    keys = contacts(person(right_wrist=(560, 260)), objs)
    check("a wrist in two boxes touches the smaller (keyboard, not bench)", keys == {("obj", 2, HANDS_ON)})
    keys = contacts(person(right_wrist=(430, 380)), objs)
    check("a wrist only in the bench touches the bench", keys == {("obj", 1, HANDS_ON)})
    check("no wrists, no hands-on", contacts(person(), objs) == set())
    check("hips on a chair: sitting", ("obj", 1, SITTING) in contacts(person(), objects_at(("chair", CHAIR))))
    monitor = objects_at(("Computer monitor", MONITOR))
    check("facing a monitor: looking", contacts(person(face="right"), monitor) == {("obj", 1, LOOKING)})
    check("facing away from it: not looking", contacts(person(face="left"), monitor) == set())
    check("walking past it: not looking", contacts(person(face="right"), monitor, walking=True) == set())
    check("a hand in front of a monitor is not on it", contacts(person(face="left", right_wrist=(800, 150)), monitor) == set())
    machine = objects_at(("CNC lathe machine", MACHINE))
    hands = person(right_wrist=(600, 260))
    check("a person in front of a machine touches it", contacts(hands, machine, bbox=(440, 120, 560, 480)) == {("obj", 1, HANDS_ON)})
    check("a person behind it (legs hidden) does not", contacts(hands, machine, bbox=(440, 120, 560, 250)) == set())
    check("benches are not 'looked at'", contacts(person(face="right"), objects_at(("Workbench", (780, 100, 900, 200)))) == set())


def run(watcher: ObjectWatcher, frames, fps: float = 10.0, start: float = 0.0) -> float:
    """frames: list of (seconds, keypoints-or-None). Returns the time after the last picture."""
    t = start
    for seconds, keypoints in frames:
        for _ in range(int(seconds * fps)):
            watcher.update(FRAME, [det(1, keypoints)] if keypoints is not None else [], t)
            t += 1 / fps
    return t


def check_interactions() -> None:
    fake = FakeDetector(scene=[seen("CNC lathe machine", MACHINE)])
    watcher = ObjectWatcher(live=False, lost_timeout_s=2.0, detector=fake)
    on, off = person(right_wrist=(600, 260)), person(right_wrist=(450, 400))
    t = run(watcher, [(0.5, off)])
    check("a hand passing a machine does not start anything", watcher.interactions.periods == [])
    t = run(watcher, [(0.5, on), (1.0, off)], start=t)
    check("half a second on it is not an interaction", watcher.interactions.periods == [])
    t = run(watcher, [(5.0, on)], start=t)
    label = watcher.picture_labels().get(1)
    check(f"5 s with a hand on it: operating it ({label})", label == "operating the CNC lathe machine")
    t = run(watcher, [(3.0, off)], start=t)
    periods = [p for p in watcher.interactions.periods if p.kind == HANDS_ON]
    check("it ends once the hand has left", len(periods) == 1 and not watcher.current())
    p = periods[0]
    check(f"its duration matches the contact ({p.start_s:.1f}-{p.end_s:.1f} s)", abs(p.start_s - 2.0) <= 0.2 and abs(p.end_s - 6.9) <= 0.2)
    check("whole-picture searches run every few seconds, not every picture", fake.whole == int(t // config.OBJECT_SCAN_INTERVAL_VIDEO_S) + 1)

    fake = FakeDetector(hand=[seen("Torque wrench", (590, 240, 640, 280), 0.5)])
    watcher = ObjectWatcher(live=False, lost_timeout_s=2.0, detector=fake)
    t = run(watcher, [(6.0, on)])
    label = watcher.picture_labels().get(1)
    check(f"a wrench found at the wrist twice: using it ({label})", label == "using the torque wrench")
    fake.hand = []
    t = run(watcher, [(4.0, on)], start=t)
    held = [p for p in watcher.interactions.periods if p.kind == HOLDING]
    check("it ends after two searches without it", len(held) == 1 and not watcher.current() and held[0].object_no is None)
    check("hand searches are rate-limited", fake.crops <= t / config.OBJECT_HAND_CHECK_INTERVAL_S + 1)
    check("a box covering the person is not 'in the hands'",
          in_hands([seen("Cardboard box", (440, 120, 560, 480))], on, (440, 120, 560, 480)) == [])

    fake = FakeDetector(scene=[seen("CNC lathe machine", MACHINE)])
    watcher = ObjectWatcher(live=False, lost_timeout_s=2.0, detector=fake)
    run(watcher, [(3.0, on)])
    watcher.finish()
    check("finish() closes open interactions", not watcher.current() and watcher.interactions.periods[0].end_s > 2.0)


def check_behaviour_uses_objects() -> None:
    fake = FakeDetector(scene=[seen("CNC lathe machine", MACHINE), seen("Assembly line", (0, 0, 1000, 900))])
    watcher = ObjectWatcher(live=False, lost_timeout_s=2.0, detector=fake)
    behaviour = BehaviourMonitor([], 4.0, 2.0)
    t = 0.0
    for _ in range(60):
        detections = [det(1, person(right_wrist=(600, 260)))]
        watcher.update(FRAME, detections, t)
        behaviour.set_object_regions(watcher.work_regions())
        behaviour.update(FRAME, detections, t)
        t += 0.1
    check("objects become work regions, huge ones left out", [r.name for r in watcher.work_regions()] == ["CNC lathe machine"])
    segment = behaviour.segments[-1]
    check("hands at work without drawn regions", segment.behaviour == labels.HANDS_AT_WORK
          and segment.detail.get("region") == "CNC lathe machine")
    picture = draw_detections(watcher.draw(FRAME.copy()), [{**det(1, person()), "interaction": "operating the CNC lathe machine — long name",
                                                            "behaviour": labels.HANDS_AT_WORK}])
    check("the picture is drawn", picture.shape == FRAME.shape and picture.any())


def check_storage(folder: Path) -> None:
    db = Database(folder / "objects.db")
    check("a new database is at version 7", db.schema_version() == migrate.V7 == migrate.LATEST)
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute("INSERT INTO cameras (name) VALUES ('Camera 1')")
        cam = conn.execute("SELECT id FROM cameras").fetchone()[0]
    session = db.create_video_session(cam, "a.mp4", "a.mp4")
    db.begin_video_session(session, 25.0, 1000, 1000, 10.0)

    recorder = SessionRecorder(db, session, [], live=False)
    check("the recorder makes an object watcher at version 7", recorder.objects is not None)
    recorder.objects = ObjectWatcher(False, 2.0, FakeDetector(scene=[seen("CNC lathe machine", MACHINE)]))
    t = 0.0
    for _ in range(30):
        recorder.objects.update(FRAME, [det(1, person(right_wrist=(600, 260)))], t)
        t += 0.1
    recorder.last_t = t
    recorder.save(10.0)
    facts = db.session_facts(session)
    check("an open interaction is saved while it lasts", len(facts["interactions"]) == 1 and len(facts["objects"]) == 1)
    recorder.close("finished", 10.0)
    facts = db.session_facts(session)
    row = facts["interactions"][0]
    check("closing keeps it, with its words and object", row["description"] == "operating the CNC lathe machine"
          and row["object_no"] == 1 and row["kind"] == HANDS_ON and row["end_s"] > row["start_s"])
    check("the object is stored with a normalized box", facts["objects"][0]["box"] == [0.54, 0.22, 0.7, 0.32])

    db.save_session_progress(session, 10.0, 0, 0.0, [], [], [], [], [],
                             objects=[ObjectRecord(2, "Keyboard", "computer", [0, 0, 0.1, 0.1], 1.0, 2.0, 2, 0.5)],
                             interactions=[InteractionRecord(9, 2, None, "Torque wrench", "hand_tool", HOLDING,
                                                             "using the torque wrench", 1.0, 4.0, 0.5)])
    facts = db.session_facts(session)
    check("objects found in the hands are stored without an object number",
          any(i["object_no"] is None and i["label"] == "Torque wrench" for i in facts["interactions"]))

    with closing(sqlite3.connect(db.path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            migrate.rollback_v7(conn)
            check("rollback refused while interactions exist", False)
        except migrate.MigrationError:
            check("rollback refused while interactions exist", migrate.version(conn) == migrate.V7)

    empty = Database(folder / "empty.db")
    with closing(sqlite3.connect(empty.path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        migrate.rollback_v7(conn)
        check("rollback to v6 on an empty database", migrate.version(conn) == migrate.V6)
    check("at v6: no objects or interactions, and no watcher",
          SessionRecorder(empty, 0, [], live=False).objects is None)
    with closing(sqlite3.connect(empty.path, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        migrate.upgrade(conn)
        check("upgrade from v6 reaches v7", migrate.version(conn) == migrate.V7)


def check_summary() -> None:
    rows = [
        {"track_id": 1, "object_no": 1, "description": "operating the CNC lathe machine", "start_s": 0.0, "end_s": 10.0},
        {"track_id": 1, "object_no": 2, "description": "operating the CNC lathe machine", "start_s": 5.0, "end_s": 15.0},
        {"track_id": 1, "object_no": None, "description": "using the torque wrench", "start_s": 2.0, "end_s": 4.0},
        {"track_id": 2, "object_no": 1, "description": "operating the CNC lathe machine", "start_s": 20.0, "end_s": 25.0},
    ]
    totals = interaction_totals(rows)
    check("totals per person count overlaps once, longest first",
          totals[1] == [("operating the CNC lathe machine", 2, 15.0), ("using the torque wrench", 1, 2.0)])
    use = object_use(rows)
    check("use per object", use[1] == (15.0, {1, 2}) and None not in use)
    check("merged seconds", merged_seconds([(0, 2), (1, 3), (5, 6)]) == 4.0)


def main() -> int:
    check_vocabulary()
    check_scene()
    check_contacts()
    check_interactions()
    check_behaviour_uses_objects()
    with tempfile.TemporaryDirectory() as tmp:
        check_storage(Path(tmp))
    check_summary()
    print(f"\n{len(failures)} failure(s)" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
