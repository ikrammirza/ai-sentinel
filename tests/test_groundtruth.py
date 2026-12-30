"""Unit test for ground-truth datasets and scoring (sentinel/groundtruth), without any model or video.

Run from the project folder: python tests/test_groundtruth.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentinel.groundtruth import dataset as ds  # noqa: E402
from sentinel.groundtruth.evaluate import (  # noqa: E402
    MISSED,
    UNCLEAR,
    Observation,
    Run,
    build_report,
    metrics,
    report_markdown,
    score_segment,
)

failures: list[str] = []


def check(label: str, ok: bool) -> None:
    print(("ok   " if ok else "FAIL ") + label)
    if not ok:
        failures.append(label)


def refused(label: str, action, expected_text: str) -> None:
    try:
        action()
    except ds.DatasetError as exc:
        check(f"{label} (message: {str(exc)[:90]})", expected_text.lower() in str(exc).lower())
    else:
        check(f"{label}: was accepted", False)


def video(**changes) -> ds.Video:
    base = dict(id="clip", path="videos/clip.mp4", source_kind=ds.SOURCE_SAMPLE, department="cnc_milling",
                work_regions=[ds.Region("Panel", "machine_panel", [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3)])],
                segments=[ds.Segment("operator", ds.WORKING, 0.0, 4.0, (0.5, 0.5)),
                          ds.Segment("operator", ds.PHONE_CALL, 4.0, 6.0, (0.5, 0.5))])
    base.update(changes)
    return ds.Video(**base)


def check_files(root: Path) -> None:
    created = ds.create_dataset("trial", "first try", root)
    check("a new dataset is listed", ds.list_datasets(root) == [root / "trial"])
    refused("the same name twice", lambda: ds.create_dataset("trial", "", root), "already exists")
    refused("a name with spaces", lambda: ds.create_dataset("my set", "", root), "lower-case")
    created.videos.append(video())
    ds.save_dataset(created)
    loaded = ds.load_dataset(root / "trial")
    check("save and load give the same videos", loaded.videos == created.videos and loaded.description == "first try")
    check("the source kind is stored with the video", loaded.video("clip").source_kind == ds.SOURCE_SAMPLE)

    loaded.videos[0].source_kind = ""
    refused("a video must say where it came from", lambda: ds.save_dataset(loaded), "where the video came from")
    loaded.videos[0].source_kind = ds.SOURCE_SAMPLE
    loaded.videos[0].segments.append(ds.Segment("operator", ds.IDLE, 5.0, 7.0))
    refused("overlapping periods of one person", lambda: ds.save_dataset(loaded), "overlap")
    loaded.videos[0].segments[-1] = ds.Segment("helper", ds.IDLE, 5.0, 7.0)
    ds.save_dataset(loaded)
    check("another person may overlap in time", len(ds.load_dataset(root / "trial").video("clip").segments) == 3)
    loaded.videos[0].segments.append(ds.Segment("helper", "dancing", 8.0, 9.0))
    refused("an unknown label", lambda: ds.save_dataset(loaded), "unknown label")
    loaded.videos[0].segments.pop()
    loaded.videos[0].work_regions.append(ds.Region("panel", "bench", [(0, 0), (1, 0), (1, 1)]))
    refused("a region name used twice", lambda: ds.save_dataset(loaded), "used twice")
    check("every system behaviour maps to a scored label",
          all(label in ds.TRUTH_LABELS and label not in ds.UNSCORED for label in ds.SYSTEM_TO_TRUTH.values()))


def obs(t, tracks) -> Observation:
    return Observation(t, tracks)


def check_scoring() -> None:
    # 1000 x 1000 picture; the operator (anchor 0.5, 0.5) is track 3, a passer-by is track 4.
    operator, passer = (400, 300, 600, 700), (700, 300, 900, 700)
    observations = []
    for i in range(13):  # every 0.5 s from 0 to 6 s
        t = i * 0.5
        if t < 4.0:
            tracks = {3: (operator, "hands_at_work"), 4: (passer, "moving")}
        elif t < 5.0:
            tracks = {3: (operator, "unclear"), 4: (passer, "moving")}
        else:  # the tracker gave the operator a new number
            tracks = {9: (operator, "phone_call"), 4: (passer, "chatting")}
        observations.append(obs(t, tracks))
    run = Run(observations, {}, 1000, 1000)  # no recorded periods: the behaviour seen in each picture counts
    clip = video()
    working = score_segment(clip, clip.segments[0], run)
    check("the anchor picks the operator, not the passer-by", [s.predicted for s in working] == ["hands_at_work"] * 8)
    calling = score_segment(clip, clip.segments[1], run)
    check("unclear stays unclear, and a new track number is followed by position",
          [s.predicted for s in calling] == [UNCLEAR, UNCLEAR, "phone_call", "phone_call"])
    gap = score_segment(clip, ds.Segment("operator", ds.WORKING, 10.0, 11.0, (0.5, 0.5)), run)
    check("no picture near the time: person not found", [s.predicted for s in gap] == [MISSED, MISSED])
    nobody = score_segment(clip, ds.Segment("x", ds.IDLE, 0.0, 1.0, (0.05, 0.05)), run)
    check("an anchor on nobody: person not found", all(s.predicted == MISSED for s in nobody))

    samples = working + calling + score_segment(clip, ds.Segment("helper", ds.NOT_VISIBLE, 0.0, 1.0), run)
    m = metrics(samples)
    check("not-visible periods are not scored", m["samples"] == 12 and m["not_scored"] == 2)
    check("counts: judged, unclear, missed", (m["judged"], m["unclear"], m["missed"]) == (10, 2, 0))
    check("accuracy counts only judged samples", m["accuracy_when_judged"] == 1.0 and m["coverage"] == round(10 / 12, 4))
    check("recall per label includes unclear samples", m["per_label"][ds.PHONE_CALL]["recall"] == 0.5)
    wrong = metrics([s.__class__(s.video_id, s.source_kind, s.subject, s.t, ds.IDLE, s.predicted) for s in working])
    check("a wrong judgement lowers precision", wrong["per_prediction"]["hands_at_work"]["precision"] == 0.0)


def check_recorded_periods() -> None:
    # The live state lags (unclear until confirmed); the recorded period is dated back to when the cue began.
    observations = [obs(i * 0.5, {3: ((400, 300, 600, 700), "unclear" if i < 4 else "phone_call")}) for i in range(9)]
    run = Run(observations, {3: [(0.0, 4.0, "phone_call")]}, 1000, 1000)
    clip = video()
    scores = score_segment(clip, ds.Segment("operator", ds.PHONE_CALL, 0.0, 2.0, (0.5, 0.5)), run)
    check("the recorded period counts, not the lagging live state", [s.predicted for s in scores] == ["phone_call"] * 4)
    check("a boundary moment takes the later period",
          Run([], {3: [(0.0, 2.0, "idle"), (2.0, 4.0, "moving")]}, 1, 1).behaviour_at(3, 2.0) == "moving")


def check_report_statement() -> None:
    dataset = ds.Dataset(Path("x"), "x")
    clip = video()
    observations = [obs(i * 0.5, {3: ((400, 300, 600, 700), "hands_at_work")}) for i in range(13)]
    run = Run(observations, {}, 1000, 1000)
    sample_scores = score_segment(clip, clip.segments[0], run)
    info = [{"id": "clip", "source_kind": ds.SOURCE_SAMPLE, "department": "cnc_milling", "segments": 2}]
    report = build_report(dataset, sample_scores, info, {"step_s": 0.5})
    check("a sample-only report says it is not a manufacturing validation",
          not report["contains_manufacturing_footage"] and "NOT a validation" in report["validation_statement"]
          and "NOT a validation" in report_markdown(report))
    factory = video(id="plant", source_kind=ds.SOURCE_MANUFACTURING)
    mixed = sample_scores + score_segment(factory, factory.segments[0], run)
    info.append({"id": "plant", "source_kind": ds.SOURCE_MANUFACTURING, "department": "cnc_milling", "segments": 2})
    report = build_report(dataset, mixed, info, {"step_s": 0.5})
    check("source kinds are reported separately, never pooled",
          set(report["by_source_kind"]) == {ds.SOURCE_SAMPLE, ds.SOURCE_MANUFACTURING}
          and report["by_source_kind"][ds.SOURCE_SAMPLE]["samples"] == 8)


def check_sample_dataset_file() -> None:
    folder = Path(__file__).resolve().parent.parent / "datasets" / "samples"
    if not (folder / "dataset.json").exists():
        check("the shipped sample dataset exists", False)
        return
    samples = ds.load_dataset(folder)
    check("the shipped sample dataset is valid", ds.check_dataset(samples) == [])
    check("the shipped sample dataset contains no manufacturing footage", ds.SOURCE_MANUFACTURING not in samples.source_kinds())


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        check_files(Path(tmp))
    check_scoring()
    check_recorded_periods()
    check_report_statement()
    check_sample_dataset_file()
    print("RESULT:", "PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
