"""Live camera access for AI Sentinel: addresses, passwords, connection test and streaming.

A camera source is an RTSP/HTTP address, a USB camera number such as "0", or a video file, which
is played in a loop as a test camera. Passwords are encrypted with Windows DPAPI, so only this
Windows user on this PC can read them. Addresses with passwords are never logged or displayed.
"""

from __future__ import annotations

import ctypes
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

# Read by OpenCV when it opens a stream. TCP avoids the smeared pictures of lost UDP packets.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")  # FFmpeg messages can contain the address

import cv2
import numpy as np

from sentinel import config

ONLINE = "online"
CONNECTING = "connecting"
OFFLINE = "offline"

_DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}


class CameraError(Exception):
    """Raised with a message that is safe to show: it never contains a password."""


# --------------------------------------------------------------------------------------
# Passwords
# --------------------------------------------------------------------------------------
class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def _dpapi(function_name: str, data: bytes) -> bytes:
    if sys.platform != "win32":
        raise CameraError("Saving camera passwords is only supported on Windows.")
    buffer = ctypes.create_string_buffer(data, len(data))
    source, result = _Blob(len(data), ctypes.addressof(buffer)), _Blob()
    no_prompts = 0x1
    function = getattr(ctypes.windll.crypt32, function_name)
    if not function(ctypes.byref(source), None, None, None, None, no_prompts, ctypes.byref(result)):
        raise CameraError(
            "The saved camera password cannot be read by this Windows user. Enter it again."
            if function_name == "CryptUnprotectData"
            else "Windows could not encrypt the camera password."
        )
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


def encrypt_password(password: str) -> bytes:
    return _dpapi("CryptProtectData", password.encode("utf-8")) if password else b""


def decrypt_password(encrypted: bytes) -> str:
    return _dpapi("CryptUnprotectData", bytes(encrypted)).decode("utf-8") if encrypted else ""


# --------------------------------------------------------------------------------------
# Addresses
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Camera:
    camera_id: int
    name: str
    source: str  # never contains a user name or password
    username: str = ""
    password_encrypted: bytes = b""
    enabled: bool = True

    @property
    def is_network(self) -> bool:
        return "://" in self.source

    @property
    def is_file(self) -> bool:
        return not self.is_network and not self.source.isdigit()

    def address(self) -> str:
        """The address including credentials. Do not log or display it."""
        if not self.is_network or not self.username:
            return self.source
        parts = urlsplit(self.source)
        login = quote(self.username, safe="")
        password = decrypt_password(self.password_encrypted)
        if password:
            login += ":" + quote(password, safe="")
        return urlunsplit(parts._replace(netloc=f"{login}@{parts.netloc}"))


def split_credentials(source: str) -> tuple[str, str, str]:
    """Return (address without login, user name, password) for a pasted address."""
    source = source.strip().strip('"')
    if "://" not in source:
        return source, "", ""
    parts = urlsplit(source)
    login, at, host = parts.netloc.rpartition("@")
    if not at:
        return source, "", ""
    username, _, password = login.partition(":")
    return urlunsplit(parts._replace(netloc=host)), unquote(username), unquote(password)


def check_source(source: str) -> None:
    """Raise CameraError when the address cannot be right."""
    if not source:
        raise CameraError("Enter the camera address.")
    if "://" in source:
        try:
            parts = urlsplit(source)
            valid = parts.scheme.lower() in _DEFAULT_PORTS and parts.hostname and (parts.port or True)
        except ValueError:
            valid = False
        if not valid:
            raise CameraError("The address should look like rtsp://192.168.1.64:554/path.")
    elif not source.isdigit() and not Path(source).is_file():
        raise CameraError("This is not a camera address, a USB camera number or an existing video file.")


def _check_reachable(camera: Camera) -> None:
    if not camera.is_network:
        return
    parts = urlsplit(camera.source)
    port = parts.port or _DEFAULT_PORTS[parts.scheme.lower()]
    try:
        socket.create_connection((parts.hostname, port), timeout=config.CAMERA_TIMEOUT_S).close()
    except OSError:
        raise CameraError(
            f"No answer from {parts.hostname} on port {port}. Check the IP address and port, and that "
            "this PC is on the same network."
        ) from None


def open_camera(camera: Camera) -> cv2.VideoCapture:
    """Open a camera and return the capture, or raise CameraError."""
    check_source(camera.source)
    _check_reachable(camera)
    if camera.source.isdigit():
        capture = cv2.VideoCapture(int(camera.source))
    else:
        timeout_ms = int(config.CAMERA_TIMEOUT_S * 1000)
        capture = cv2.VideoCapture(
            camera.address(),
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms],
        )
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            "The device answers but sends no video. Check the user name, password and the end of the address."
            if camera.is_network
            else "Could not open this camera or video file."
        )
    return capture


def grab_picture(camera: Camera) -> np.ndarray:
    """Connection test: return one picture or raise CameraError."""
    capture = open_camera(camera)
    try:
        for _ in range(30):  # the first frames of a stream can be incomplete
            ok, frame = capture.read()
            if ok and frame is not None and frame.size:
                return frame
        raise CameraError("Connected, but no picture arrived.")
    finally:
        capture.release()


def record_clip(camera: Camera, path: Path, seconds: float) -> None:
    """Record a short clip, used to draw zones on the camera's real view."""
    capture = open_camera(camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.part{path.suffix}")
    frames: list[np.ndarray] = []
    try:
        started = time.monotonic()
        interval, next_frame = 1.0 / config.CLIP_FPS, 0.0
        reported = capture.get(cv2.CAP_PROP_FPS)
        pace = 1.0 / reported if camera.is_file and reported > 0 else 0.0
        while (elapsed := time.monotonic() - started) < seconds and capture.grab():
            if elapsed >= next_frame:
                ok, frame = capture.retrieve()
                if ok:
                    height, width = frame.shape[:2]
                    if width > config.CLIP_MAX_WIDTH:
                        size = (config.CLIP_MAX_WIDTH, round(height * config.CLIP_MAX_WIDTH / width / 2) * 2)
                        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    frames.append(frame)
                next_frame += interval
            time.sleep(pace)
        elapsed = max(time.monotonic() - started, 0.1)
    finally:
        capture.release()
    if len(frames) < 2:
        raise CameraError("The camera did not send enough pictures for a clip.")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), len(frames) / elapsed, (width, height)
    )
    if not writer.isOpened():
        raise CameraError("Could not write the clip file.")
    for frame in frames:
        writer.write(frame)
    writer.release()
    os.replace(temporary, path)


# --------------------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------------------
class CameraStream(threading.Thread):
    """Reads one camera in the background, reconnects by itself, and hands out only the NEWEST
    picture, so slow analysis never falls behind the live view."""

    def __init__(self, camera: Camera) -> None:
        super().__init__(name=f"camera-{camera.camera_id}", daemon=True)
        self.camera = camera
        self.state = CONNECTING
        self.message = ""
        self._stop_event = threading.Event()
        self._wanted = threading.Event()
        self._wanted.set()
        self._lock = threading.Lock()
        self._latest: tuple[float, np.ndarray] | None = None
        self.last_signal = time.monotonic()
        self.interruptions = 0  # signal gaps longer than SIGNAL_LOST_S, including PC sleep

    def take(self) -> tuple[float, np.ndarray] | None:
        """(monotonic time, picture) if a new one is ready. Also asks for the next one."""
        with self._lock:
            latest, self._latest = self._latest, None
        if latest is not None:
            self._wanted.set()
        return latest

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                capture = open_camera(self.camera)
                try:
                    self._read(capture)
                finally:
                    capture.release()
                self.message = "The video signal was lost. Reconnecting."
            except CameraError as exc:
                self.message = str(exc)
            except Exception as exc:  # keep trying; the type is enough and holds no address
                self.message = f"Camera error ({type(exc).__name__}). Reconnecting."
            if self._stop_event.is_set():
                break
            self.state = OFFLINE
            failures = 0 if time.monotonic() - started > 60 else failures + 1
            delays = config.CAMERA_RETRY_S
            self._stop_event.wait(delays[min(failures, len(delays) - 1)])

    def _read(self, capture: cv2.VideoCapture) -> None:
        fps = capture.get(cv2.CAP_PROP_FPS)
        interval = 1.0 / (fps if 0 < fps <= 120 else config.FALLBACK_FPS)
        next_frame = time.monotonic()
        while not self._stop_event.is_set():
            if not capture.grab():
                if not self.camera.is_file:
                    return
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # test video: start again
                if not capture.grab():
                    return
            now = time.monotonic()
            if now - self.last_signal > config.SIGNAL_LOST_S:
                self.interruptions += 1
            self.last_signal = now
            if self._wanted.is_set():
                ok, frame = capture.retrieve()
                if ok and frame is not None and frame.size:
                    with self._lock:
                        self._latest = (time.monotonic(), frame)
                    self._wanted.clear()
                    self.state, self.message = ONLINE, ""
            if self.camera.is_file:  # play at normal speed
                next_frame = max(next_frame + interval, time.monotonic() - 1.0)
                self._stop_event.wait(max(0.0, next_frame - time.monotonic()))
