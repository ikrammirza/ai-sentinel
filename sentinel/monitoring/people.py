"""The people of one monitoring session: a picture of each tracked person, and where they were seen.

The runner keeps, per tracker ID, when and where (box) the person was first and last seen, and saves a
small picture of them (their largest box so far) so that the operator can tell people apart under
Who is who. Everything is kept in one folder per session next to the session picture:

    outputs/live/session_<id>_people/person_<track_id>.jpg
    outputs/live/session_<id>_people/tracks.json

These files are a convenience for the pages; the session's facts stay in the database. All times are
session seconds. No Streamlit code.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from sentinel import config

PICTURE_HEIGHT = 240  # pixels; pictures of larger people are scaled down to this height
PICTURE_GROWTH = 1.3  # a new picture is taken when the box is this much larger than the last one
PICTURE_MIN_INTERVAL_S = 1.0  # and at most this often per person


def people_dir(session_id: int) -> Path:
    return config.LIVE_DIR / f"session_{session_id}_people"


def person_picture(session_id: int, track_id: int) -> Path:
    return people_dir(session_id) / f"person_{track_id}.jpg"


def delete_people(session_id: int) -> None:
    """Remove the session's people folder (when the session is deleted)."""
    folder = people_dir(session_id)
    if folder.parent.resolve() == config.LIVE_DIR.resolve() and folder.is_dir() and not folder.is_symlink():
        shutil.rmtree(folder, ignore_errors=True)


def load_tracks(session_id: int) -> dict[int, dict]:
    """track_id -> {first_s, first_box, last_s, last_box} as last written by the runner; {} if none."""
    try:
        data = json.loads((people_dir(session_id) / "tracks.json").read_text(encoding="utf-8"))
        return {int(track_id): record for track_id, record in data.get("tracks", {}).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def find_continuations(tracks: dict[int, dict], gap_s: float, max_distance: float) -> list[tuple[int, int, float]]:
    """(earlier track, later track, earlier track's last time) for each later track that most likely
    continues an earlier one: it appeared at most gap_s after the earlier one was last seen, close to
    where it was (box centres within max_distance box heights), and the match is unambiguous on both
    sides. Tracks that were seen at the same time are never the same person. In time order."""
    def centre(box: list[int]) -> tuple[float, float]:
        return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    candidates: dict[int, list[int]] = {}
    for later, b in tracks.items():
        for earlier, a in tracks.items():
            if earlier == later or not (a["last_s"] < b["first_s"] <= a["last_s"] + gap_s):
                continue
            (ax, ay), (bx, by) = centre(a["last_box"]), centre(b["first_box"])
            height = max(a["last_box"][3] - a["last_box"][1], b["first_box"][3] - b["first_box"][1], 1)
            if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 <= max_distance * height:
                candidates.setdefault(later, []).append(earlier)
    claimed: dict[int, int] = {}  # earlier -> how many later tracks could continue it
    for earlier_ids in candidates.values():
        for earlier in earlier_ids:
            claimed[earlier] = claimed.get(earlier, 0) + 1
    pairs = [
        (earlier_ids[0], later, tracks[earlier_ids[0]]["last_s"])
        for later, earlier_ids in candidates.items()
        if len(earlier_ids) == 1 and claimed[earlier_ids[0]] == 1
    ]
    return sorted(pairs, key=lambda pair: tracks[pair[1]]["first_s"])


class PeopleGallery:
    """Collects, for one session, where each track was first and last seen and a picture of it."""

    def __init__(self, session_id: int) -> None:
        self.session_id = session_id
        self.folder = people_dir(session_id)
        self.tracks: dict[int, dict] = {}
        self._picture_area: dict[int, int] = {}
        self._picture_t: dict[int, float] = {}
        self._changed = False

    def update(self, frame: np.ndarray, detections: list[dict], t: float) -> None:
        """Record the tracked people of one analysed picture (the unlabelled frame)."""
        for det in detections:
            track_id = det.get("track_id")
            if track_id is None:
                continue
            box = [int(v) for v in det["bbox"]]
            record = self.tracks.get(track_id)
            if record is None:
                record = self.tracks[track_id] = {"first_s": t, "first_box": box}
            record["last_s"], record["last_box"] = t, box
            self._changed = True
            area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            if (
                area > self._picture_area.get(track_id, 0) * PICTURE_GROWTH
                and t - self._picture_t.get(track_id, -1e9) >= PICTURE_MIN_INTERVAL_S
            ):
                self._picture_area[track_id], self._picture_t[track_id] = area, t
                self._save_picture(frame, box, track_id)

    def write(self) -> None:
        """Save tracks.json if anything changed (replaced atomically, so pages never read half a file)."""
        if not self._changed:
            return
        data = {"tracks": {str(track_id): record for track_id, record in self.tracks.items()}}
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            temporary = self.folder / "tracks.tmp"
            temporary.write_text(json.dumps(data), encoding="utf-8")
            os.replace(temporary, self.folder / "tracks.json")
            self._changed = False
        except OSError:
            pass  # a page is reading the file; the next save writes it

    def _save_picture(self, frame: np.ndarray, box: list[int], track_id: int) -> None:
        import cv2

        from sentinel.monitoring.session import write_picture

        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2 - x1) // 10, (y2 - y1) // 10
        height, width = frame.shape[:2]
        crop = frame[max(0, y1 - pad_y) : min(height, y2 + pad_y), max(0, x1 - pad_x) : min(width, x2 + pad_x)]
        if crop.size == 0:
            return
        if crop.shape[0] > PICTURE_HEIGHT:
            scale = PICTURE_HEIGHT / crop.shape[0]
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), PICTURE_HEIGHT), interpolation=cv2.INTER_AREA)
        write_picture(crop, person_picture(self.session_id, track_id))
