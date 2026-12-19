"""Video ingestion utilities for AI Sentinel (Phase 1).

Pure OpenCV logic. No Streamlit imports, so it can be reused by later phases.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov")


class VideoProcessingError(Exception):
    """Raised when a video cannot be opened, read or analysed."""


def save_uploaded_video(filename: str, data: bytes, dest_dir: str | Path) -> Path:
    """Save uploaded bytes into dest_dir and return the saved path.

    The file name is sanitised and prefixed with a short content hash, so the
    same upload is not rewritten on every Streamlit rerun and different files
    with the same name do not overwrite each other.
    """
    if not data:
        raise VideoProcessingError("The uploaded file is empty (0 bytes).")

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    original = Path(filename)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", original.stem) or "video"
    digest = hashlib.sha1(data).hexdigest()[:10]
    target = dest / f"{digest}_{safe_stem}{original.suffix.lower()}"

    if not target.exists() or target.stat().st_size != len(data):
        target.write_bytes(data)
    return target


def validate_video(video_path: str | Path) -> tuple[bool, str]:
    """Check that a file is a readable video.

    Returns (is_valid, message). Never raises for bad input.
    """
    path = Path(video_path)

    if not path.is_file():
        return False, "The video file could not be found on disk."

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(ext.upper().lstrip(".") for ext in SUPPORTED_EXTENSIONS)
        return False, f"Unsupported file type '{path.suffix}'. Supported formats: {supported}."

    if path.stat().st_size == 0:
        return False, "The video file is empty (0 bytes)."

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False, (
                "OpenCV could not open this video. The file may be corrupted, "
                "or it may use a codec that is not supported."
            )

        ok, frame = cap.read()
        if not ok or frame is None:
            return False, (
                "The video opened but no frames could be decoded. "
                "The file may be corrupted or use an unsupported codec."
            )

        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return False, "The video reports an invalid resolution."
    except cv2.error as exc:
        return False, f"OpenCV error while reading the video: {exc}"
    finally:
        cap.release()

    return True, "Video is valid."


def get_video_metadata(video_path: str | Path) -> dict:
    """Return width, height, fps, frame_count and duration_seconds.

    fps and duration_seconds are None when the container does not report
    usable values. Raises VideoProcessingError if the video cannot be opened.
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError(f"Could not open video: {path.name}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not math.isfinite(fps) or fps <= 0:
            fps = None

        # Some files report 0 or negative frame counts: count them manually.
        if frame_count <= 0:
            frame_count = 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            while cap.grab():
                frame_count += 1

        duration = frame_count / fps if fps and frame_count > 0 else None

        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": duration,
        }
    except cv2.error as exc:
        raise VideoProcessingError(f"OpenCV error while reading metadata: {exc}") from exc
    finally:
        cap.release()


def extract_first_frame(video_path: str | Path) -> np.ndarray:
    """Return the first frame as an RGB numpy array (H x W x 3, uint8).

    Raises VideoProcessingError if the frame cannot be read.
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError(f"Could not open video: {path.name}")

        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise VideoProcessingError("Could not read the first frame of the video.")

        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    except cv2.error as exc:
        raise VideoProcessingError(f"OpenCV error while reading the first frame: {exc}") from exc
    finally:
        cap.release()