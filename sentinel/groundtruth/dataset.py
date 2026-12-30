"""Labelled datasets for checking the behaviour cues against what people were really doing.

A dataset is a folder under config.DATASET_DIR with one dataset.json:

    {
      "format": 1,
      "name": "samples",
      "description": "...",
      "videos": [
        {
          "id": "cnc_operator",                      unique in the dataset
          "path": "videos/machine operating video.mp4",  relative to the project folder, the dataset
                                                     folder, or absolute; video files are never in git
          "source_kind": "sample",                   sample | public | manufacturing (required)
          "source": "Stock clip ...",                where it came from
          "licence": "...",                          what we may do with it
          "department": "cnc_milling",               a key of DEPARTMENTS, or "none"
          "camera_view": "high angle, from behind the operator",
          "notes": "...",
          "work_regions": [{"name": "Control panel", "kind": "machine_panel", "points": [[x, y], ...]}],
          "segments": [{"subject": "operator", "label": "working", "start_s": 0.0, "end_s": 14.0,
                        "anchor": [x, y], "labelled_by": "...", "note": "..."}]
        }
      ]
    }

A segment says what one person (the subject) was doing from start_s to end_s (video seconds). The
anchor is a normalized point on that person at start_s; the evaluation uses it to find the matching
tracked person. Without an anchor, the video must show exactly one person at that moment.
Pure file handling, no model and no Streamlit.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sentinel import config

FORMAT = 1

SOURCE_SAMPLE = "sample"
SOURCE_PUBLIC = "public"
SOURCE_MANUFACTURING = "manufacturing"
SOURCE_KINDS = {
    SOURCE_SAMPLE: "Sample / demo clip (stock footage, test recordings). NOT manufacturing-floor footage.",
    SOURCE_PUBLIC: "Public dataset (research data; check its licence). NOT our manufacturing-floor footage.",
    SOURCE_MANUFACTURING: "Real manufacturing-floor footage from our own plant.",
}
SOURCE_SHORT = {SOURCE_SAMPLE: "Sample", SOURCE_PUBLIC: "Public dataset", SOURCE_MANUFACTURING: "Manufacturing"}

DEPARTMENTS = {
    "cnc_milling": "CNC milling",
    "injection_moulding": "Injection moulding",
    "tool_room": "Tool room",
    "manual_work": "Manual work / assembly",
    "cutting_packing": "Cutting and packing",
    "design_programming": "Design and programming",
    "none": "Not a manufacturing department",
}

# What people were really doing (the labeller's judgement from watching the video).
WORKING = "working"
ATTENDING = "attending"
MOVING = "moving"
PHONE_CALL = "phone_call"
PHONE_USE = "phone_use"
CHATTING = "chatting"
IDLE = "idle"
OTHER = "other"
NOT_VISIBLE = "not_visible"
TRUTH_LABELS = {
    WORKING: "Working: hands doing the job (at the panel, bench or keyboard, loading a machine)",
    ATTENDING: "Attending: watching a machine or screen as part of the job, hands free",
    MOVING: "Moving: walking from place to place",
    PHONE_CALL: "Phone call: phone (or radio) held at the ear or mouth",
    PHONE_USE: "Phone use: looking at or typing on a phone or handheld device",
    CHATTING: "Chatting: talking with someone, not about a shared task in the hands",
    IDLE: "Idle: standing or sitting without doing anything visible",
    OTHER: "Other: something else (eating, cleaning, a break...); not scored",
    NOT_VISIBLE: "Not visible: the person cannot be seen well enough to tell; not scored",
}
UNSCORED = frozenset({OTHER, NOT_VISIBLE})

# The behaviour the system reports (behaviour/labels.py) -> the label it should match. "unclear" is the
# system declining to judge: counted separately, never as right or wrong.
SYSTEM_TO_TRUTH = {
    "hands_at_work": WORKING,
    "attending": ATTENDING,
    "moving": MOVING,
    "phone_call": PHONE_CALL,
    "phone_use": PHONE_USE,
    "chatting": CHATTING,
    "idle": IDLE,
}

_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


class DatasetError(ValueError):
    """A dataset change that was refused, or a dataset file that cannot be used."""


@dataclass
class Segment:
    subject: str
    label: str
    start_s: float
    end_s: float
    anchor: tuple[float, float] | None = None
    labelled_by: str = ""
    note: str = ""


@dataclass
class Region:
    name: str
    kind: str
    points: list[tuple[float, float]]


@dataclass
class Video:
    id: str
    path: str
    source_kind: str
    source: str = ""
    licence: str = ""
    department: str = "none"
    camera_view: str = ""
    notes: str = ""
    work_regions: list[Region] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    added_at: str = ""

    @property
    def subjects(self) -> list[str]:
        return list(dict.fromkeys(s.subject for s in self.segments))


@dataclass
class Dataset:
    folder: Path
    name: str
    description: str = ""
    videos: list[Video] = field(default_factory=list)

    @property
    def file(self) -> Path:
        return self.folder / "dataset.json"

    def video(self, video_id: str) -> Video:
        for video in self.videos:
            if video.id == video_id:
                return video
        raise DatasetError(f"No video {video_id!r} in dataset {self.name}.")

    def source_kinds(self) -> set[str]:
        return {v.source_kind for v in self.videos}

    def resolve(self, video: Video) -> Path:
        """The video file: an absolute path, or relative to the project folder or the dataset folder."""
        path = Path(video.path)
        if path.is_absolute():
            return path
        for base in (config.BASE_DIR, self.folder):
            if (base / path).exists():
                return base / path
        return config.BASE_DIR / path


# ---------- validation ----------
def check_video(video: Video) -> list[str]:
    """Readable problems with one video entry."""
    problems = []
    if not _ID.fullmatch(video.id or ""):
        problems.append(f"Video id {video.id!r}: use 1-40 lower-case letters, digits, '-' or '_'.")
    if video.source_kind not in SOURCE_KINDS:
        problems.append(f"{video.id}: say where the video came from (sample, public or manufacturing).")
    if video.department not in DEPARTMENTS:
        problems.append(f"{video.id}: unknown department {video.department!r}.")
    if not video.path:
        problems.append(f"{video.id}: no video file.")
    names = set()
    for region in video.work_regions:
        if region.kind not in config.WORK_REGION_KINDS:
            problems.append(f"{video.id}: work region {region.name!r} has an unknown kind {region.kind!r}.")
        if len(region.points) < 3 or not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in region.points):
            problems.append(f"{video.id}: work region {region.name!r} needs at least 3 corners between 0 and 1.")
        if region.name.lower() in names:
            problems.append(f"{video.id}: the work region name {region.name!r} is used twice.")
        names.add(region.name.lower())
    by_subject: dict[str, list[Segment]] = {}
    for segment in video.segments:
        where = f"{video.id}, {segment.subject} {segment.start_s:g}-{segment.end_s:g} s"
        if not segment.subject.strip():
            problems.append(f"{where}: the labelled period needs a subject (who it is about).")
        if segment.label not in TRUTH_LABELS:
            problems.append(f"{where}: unknown label {segment.label!r}.")
        if not 0 <= segment.start_s < segment.end_s:
            problems.append(f"{where}: the end must be after the start.")
        if segment.anchor is not None and not all(0 <= v <= 1 for v in segment.anchor):
            problems.append(f"{where}: the anchor point must be between 0 and 1.")
        by_subject.setdefault(segment.subject, []).append(segment)
    for subject, segments in by_subject.items():
        ordered = sorted(segments, key=lambda s: s.start_s)
        for a, b in zip(ordered, ordered[1:]):
            if b.start_s < a.end_s - 1e-6:
                problems.append(f"{video.id}: periods of {subject} overlap ({a.start_s:g}-{a.end_s:g} s and "
                                f"{b.start_s:g}-{b.end_s:g} s).")
    return problems


def check_dataset(dataset: Dataset) -> list[str]:
    problems = []
    ids = [v.id for v in dataset.videos]
    for duplicate in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"The video id {duplicate!r} is used twice.")
    for video in dataset.videos:
        problems += check_video(video)
    return problems


# ---------- files ----------
def _video_from(data: dict) -> Video:
    return Video(
        id=data["id"],
        path=data.get("path", ""),
        source_kind=data.get("source_kind", ""),
        source=data.get("source", ""),
        licence=data.get("licence", ""),
        department=data.get("department", "none"),
        camera_view=data.get("camera_view", ""),
        notes=data.get("notes", ""),
        work_regions=[Region(r["name"], r["kind"], [tuple(p) for p in r["points"]]) for r in data.get("work_regions", [])],
        segments=[
            Segment(s["subject"], s["label"], float(s["start_s"]), float(s["end_s"]),
                    tuple(s["anchor"]) if s.get("anchor") is not None else None,
                    s.get("labelled_by", ""), s.get("note", ""))
            for s in data.get("segments", [])
        ],
        added_at=data.get("added_at", ""),
    )


def load_dataset(folder: str | Path) -> Dataset:
    folder = Path(folder)
    try:
        data = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DatasetError(f"{folder} has no dataset.json.") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"{folder / 'dataset.json'} cannot be read: {exc}") from exc
    if data.get("format") != FORMAT:
        raise DatasetError(f"{folder / 'dataset.json'}: format {data.get('format')!r} is not supported (expected {FORMAT}).")
    try:
        videos = [_video_from(v) for v in data.get("videos", [])]
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetError(f"{folder / 'dataset.json'}: a video entry is incomplete ({exc}).") from exc
    return Dataset(folder, data.get("name", folder.name), data.get("description", ""), videos)


def save_dataset(dataset: Dataset) -> None:
    """Write dataset.json after checking it; replaced in one step, so a reader never sees half a file."""
    problems = check_dataset(dataset)
    if problems:
        raise DatasetError(" ".join(problems))
    data = {
        "format": FORMAT,
        "name": dataset.name,
        "description": dataset.description,
        "videos": [_video_dict(v) for v in dataset.videos],
    }
    dataset.folder.mkdir(parents=True, exist_ok=True)
    temporary = dataset.file.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, dataset.file)


def _video_dict(video: Video) -> dict:
    data = asdict(video)
    for region in data["work_regions"]:
        region["points"] = [[round(x, 4), round(y, 4)] for x, y in region["points"]]
    for segment in data["segments"]:
        segment["start_s"], segment["end_s"] = round(segment["start_s"], 3), round(segment["end_s"], 3)
        if segment["anchor"] is not None:
            segment["anchor"] = [round(v, 4) for v in segment["anchor"]]
    return data


def create_dataset(name: str, description: str = "", root: Path | None = None) -> Dataset:
    name = (name or "").strip().lower()
    if not _ID.fullmatch(name):
        raise DatasetError("Use 1-40 lower-case letters, digits, '-' or '_' for the dataset name.")
    folder = (root or config.DATASET_DIR) / name
    if (folder / "dataset.json").exists():
        raise DatasetError(f"A dataset named {name} already exists.")
    dataset = Dataset(folder, name, description.strip())
    save_dataset(dataset)
    return dataset


def list_datasets(root: Path | None = None) -> list[Path]:
    root = root or config.DATASET_DIR
    return sorted(p.parent for p in root.glob("*/dataset.json")) if root.is_dir() else []


def now_text() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
