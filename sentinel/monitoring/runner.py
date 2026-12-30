"""AI Sentinel monitoring runner: analyses live cameras and uploaded videos without a browser.

Start it on the Cameras page, or with:  python service.py
Every analysis is a monitoring session (see session.py), stored in the version 4 session tables:
- each enabled camera: one thread reads the stream, and each uninterrupted connection period is a
  live session; a signal loss, a reconnection, midnight or a zone change starts a new one;
- uploaded videos: queued sessions, processed one at a time in the order they were added, using the
  computing time the live cameras leave. Pause, Resume and Stop are read from the database.
A session left open by a runner that stopped is marked interrupted, with its results so far.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sqlite3
import sys
import time
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler

import cv2
import numpy as np

from sentinel import config
from sentinel.monitoring.session import SessionRecorder, write_picture
from sentinel.storage import migrate
from sentinel.storage.database import (
    REQUEST_PAUSE,
    REQUEST_RESUME,
    REQUEST_STOP,
    SESSION_FAILED,
    SESSION_FINISHED,
    SESSION_INTERRUPTED,
    SESSION_PAUSED,
    SESSION_RUNNING,
    SESSION_STOPPED,
    Database,
    MonitoringSession,
    SessionError,
)
from sentinel.vision.cameras import Camera, CameraStream
from sentinel.vision.detector import POSE_MODEL_NAME, load_model
from sentinel.vision.tracker import reset_tracking

log = logging.getLogger("ai_sentinel")


class ServiceAlreadyRunning(Exception):
    pass


def acquire_lock():
    """Allow one service at a time. Windows frees the lock even after a crash."""
    config.SERVICE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = open(config.SERVICE_LOCK, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ServiceAlreadyRunning from None
    return handle


def delete_old_pictures(now: float | None = None) -> int:
    """Delete alert pictures older than SNAPSHOT_KEEP_DAYS. Alerts themselves stay in the database.
    Only files that the event engine named are touched."""
    if config.SNAPSHOT_KEEP_DAYS <= 0:
        return 0
    limit = (time.time() if now is None else now) - config.SNAPSHOT_KEEP_DAYS * 86400
    deleted = 0
    for folder in config.ALERT_DIR.glob("run_*"):
        if folder.is_symlink() or not folder.is_dir():
            continue
        for picture in folder.glob("EV-*.jpg"):
            try:
                if picture.stat().st_mtime < limit:
                    picture.unlink()
                    deleted += 1
            except OSError:
                pass  # in use; the next clean-up gets it
        try:
            if folder.stat().st_mtime < limit:
                folder.rmdir()  # only works when it is empty
        except OSError:
            pass
    return deleted


def session_picture_path(session_id: int):
    """The newest labelled picture of a video session, for the Monitoring page."""
    return config.LIVE_DIR / f"session_{session_id}.jpg"


class _Rate:
    """Analysed pictures per second over the last 20 seconds."""

    def __init__(self) -> None:
        self.moments: deque[float] = deque(maxlen=20)

    def tick(self, now: float) -> None:
        self.moments.append(now)

    def fps(self) -> float:
        now = time.monotonic()
        recent = [moment for moment in self.moments if now - moment < 20]
        return (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 2 else 0.0


class CameraWorker:
    """Live analysis of one camera. Each uninterrupted connection period is one live session."""

    def __init__(self, db: Database, camera: Camera) -> None:
        self.db = db
        self.camera = camera
        self.model = load_model(POSE_MODEL_NAME)  # own copy: the tracker's memory lives in it
        self.stream = CameraStream(camera)
        self.stream.start()
        self.recorder: SessionRecorder | None = None
        self.started = 0.0  # stream clock of session second 0
        self.started_date = datetime.now().date()
        self.interruptions = 0  # as counted by the stream when the session started
        self.last_analysis = 0.0
        self.last_publish = 0.0
        self.last_picture = 0.0
        self.last_inference = 0.0
        self.rate = _Rate()
        self.picture_small: np.ndarray | None = None

    @property
    def people(self) -> int:
        return self.recorder.people if self.recorder else 0

    def step(self) -> bool:
        """Analyse the newest picture, if there is one. Returns False when there was nothing to do."""
        now = time.monotonic()
        if self.recorder and (
            now - self.stream.last_signal > config.SIGNAL_LOST_S
            or self.stream.interruptions != self.interruptions
            or self.started_date != datetime.now().date()
        ):
            self.end_session()
        if now - self.last_publish >= config.LIVE_SAVE_INTERVAL_S:
            self.publish()
        if now - self.last_analysis < 1.0 / config.LIVE_MAX_FPS:
            return False
        latest = self.stream.take()
        if latest is None:
            return False
        captured, frame = latest
        self.last_analysis = now
        self.rate.tick(now)

        if self.recorder is None:
            self._start_session(captured, frame)
        recorder = self.recorder
        t = captured - self.started

        if self._nothing_new(frame, now):
            recorder.nobody(frame, t)
            return True
        result = recorder.process(frame, 0, t, self.model)
        self.last_inference = now
        for event in result.new_events:
            log.info("%s: %s", self.camera.name, event.description)
        if now - self.last_picture >= config.LIVE_PICTURE_INTERVAL_S:
            write_picture(result.annotated_bgr, config.LIVE_DIR / f"{self.camera.camera_id}.jpg")
            self.last_picture = now
        return True

    def _start_session(self, captured: float, frame: np.ndarray) -> None:
        self.interruptions = self.stream.interruptions
        reset_tracking(self.model, restart_ids=False)
        height, width = frame.shape[:2]
        started_at = datetime.now()
        session_id = self.db.start_live_session(self.camera.camera_id, started_at, width, height)
        self.recorder = SessionRecorder(self.db, session_id, self.db.session_zones(session_id), live=True)
        self.started = captured
        self.started_date = started_at.date()
        self.picture_small = None
        if width > config.LARGE_PICTURE_WIDTH and not self.recorder.warning:
            self.recorder.warning = f"Large picture ({width} × {height}). {config.SUB_STREAM_HINT}"
        log.info("%s: live session %d started", self.camera.name, session_id)

    def _nothing_new(self, frame: np.ndarray, now: float) -> bool:
        """True when the last analysis found nobody and the picture has not changed since. Pictures
        with people are always analysed, because small hand movements matter there."""
        small = cv2.GaussianBlur(
            cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (5, 5), 0
        )
        previous, self.picture_small = self.picture_small, small
        return (
            previous is not None
            and self.people == 0
            and now - self.last_inference < config.EMPTY_RECHECK_S
            and int(cv2.absdiff(previous, small).max()) < config.EMPTY_CHANGE_LEVEL
        )

    def publish(self, error: str = "") -> None:
        """Save results and the live status shown on the web pages. A Stop from the Monitoring page
        stops monitoring this camera."""
        self.last_publish = time.monotonic()
        message = error or self.stream.message
        if self.recorder:
            if self.db.take_session_request(self.recorder.session_id) == REQUEST_STOP:
                log.info("%s: stop requested", self.camera.name)
                self.db.set_camera_enabled(self.camera.camera_id, False)  # the next refresh closes this worker
                self.end_session()
            else:
                self.recorder.save(self.rate.fps())
                message = message or self.recorder.warning
        self.db.publish_status(self.camera.camera_id, self.stream.state, message, self.rate.fps(), self.people)

    def end_session(self, status: str = SESSION_STOPPED) -> None:
        recorder, self.recorder = self.recorder, None
        if recorder:
            recorder.close(status, self.rate.fps())
            log.info("%s: live session %d ended", self.camera.name, recorder.session_id)

    def close(self) -> None:
        self.stream.stop()
        try:
            self.end_session()
        finally:
            self.db.clear_status(self.camera.camera_id)


class VideoWorker:
    """Processes queued video sessions one at a time, frame by frame between the live cameras."""

    def __init__(self, db: Database, live_running) -> None:
        self.db = db
        self.live_running = live_running  # callable: True while live cameras are analysed
        self.model = None  # loaded with the first video
        self.session: MonitoringSession | None = None
        self.recorder: SessionRecorder | None = None
        self.capture: cv2.VideoCapture | None = None
        self.fps = config.FALLBACK_FPS
        self.frame_idx = -1
        self.paused = False
        self.last_look = -1e9
        self.last_poll = 0.0
        self.last_save = 0.0
        self.last_picture = 0.0
        self.rate = _Rate()

    def step(self) -> bool:
        """Process one frame of the current video, or look for the next queued one."""
        now = time.monotonic()
        if self.session is None:
            if now - self.last_look < config.COMMAND_POLL_S:
                return False
            self.last_look = now
            queued = self.db.next_queued_video()
            if queued is None:
                return False
            self._open(queued)
            return True
        if now - self.last_poll >= config.COMMAND_POLL_S:
            self.last_poll = now
            self._commands()
            if self.session is None:
                return True
        if self.paused:
            return False
        if now - self.last_save >= config.VIDEO_SAVE_INTERVAL_S:
            self.last_save = now
            self.recorder.save(self.rate.fps())

        if not self.capture.grab():  # the end of the video, or a file that cannot be read further
            self.finish(SESSION_FINISHED)
            return True
        self.frame_idx += 1
        if self.frame_idx % self.session.frame_step:
            return True
        ok, frame = self.capture.retrieve()
        if not ok or frame is None:
            return True
        self.rate.tick(now)
        # Video time from the frame number, as the main page has always done.
        result = self.recorder.process(frame, self.frame_idx, self.frame_idx / self.fps, self.model)
        if now - self.last_picture >= config.LIVE_PICTURE_INTERVAL_S:
            write_picture(result.annotated_bgr, session_picture_path(self.session.id))
            self.last_picture = now
        return True

    def _open(self, session: MonitoringSession) -> None:
        log.info("Video session %d: %s", session.id, session.source_label)
        if not session.video_path or not os.path.isfile(session.video_path):
            self.db.set_session_status(session.id, SESSION_FAILED, "The uploaded video file is missing.")
            log.warning("Video session %d: file missing", session.id)
            return
        capture = cv2.VideoCapture(session.video_path)
        if not capture.isOpened():
            capture.release()
            self.db.set_session_status(session.id, SESSION_FAILED, "The video could not be opened.")
            log.warning("Video session %d: could not open the video", session.id)
            return
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else config.FALLBACK_FPS
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        try:
            self.db.begin_video_session(session.id, self.fps, width, height, frames / self.fps if frames > 0 else None)
        except SessionError as exc:  # stopped or deleted meanwhile
            capture.release()
            log.info("Video session %d not started: %s", session.id, exc)
            return
        try:
            if self.model is None:
                self.model = load_model(POSE_MODEL_NAME)
            # IDs restart at 1 unless live cameras share Ultralytics' one ID counter at the moment.
            reset_tracking(self.model, restart_ids=not self.live_running())
            recorder = SessionRecorder(self.db, session.id, self.db.session_zones(session.id), live=False)
        except Exception as exc:
            capture.release()
            self.db.set_session_status(session.id, SESSION_FAILED, f"Analysis could not start: {exc}")
            log.exception("Video session %d could not start", session.id)
            return
        self.session, self.capture, self.recorder = session, capture, recorder
        if recorder.warning:
            log.warning("Video session %d: %s", session.id, recorder.warning)
        self.frame_idx = -1
        self.paused = False
        self.rate = _Rate()
        self.last_poll = self.last_save = self.last_picture = time.monotonic()

    def _commands(self) -> None:
        request = self.db.take_session_request(self.session.id)
        if request == REQUEST_STOP:
            self.finish(SESSION_STOPPED)
        elif request == REQUEST_PAUSE and not self.paused:
            self.paused = True
            self.recorder.save(0.0)
            self.db.set_session_status(self.session.id, SESSION_PAUSED)
        elif request == REQUEST_RESUME and self.paused:
            self.paused = False
            self.db.set_session_status(self.session.id, SESSION_RUNNING)

    def finish(self, status: str, error: str | None = None) -> None:
        """End the current video session with its results so far."""
        session, recorder, capture = self.session, self.recorder, self.capture
        self.session = self.recorder = self.capture = None
        if capture is not None:
            capture.release()
        if recorder is not None:
            try:
                recorder.close(status, self.rate.fps(), error)
            except sqlite3.Error as exc:  # e.g. deleted while it was running
                log.warning("Video session %d: could not save the end: %s", session.id, exc)
        if session is not None:
            log.info("Video session %d %s", session.id, status)


class Service:
    def __init__(self) -> None:
        self.db = Database(config.DB_PATH)
        self.workers: dict[int, CameraWorker] = {}
        self._settings: dict[int, tuple] = {}
        self.video = VideoWorker(self.db, lambda: bool(self.workers))

    def refresh(self) -> None:
        """Start, stop or restart cameras after their settings, zones, zone workers or work regions changed.
        A restart ends the camera's session, so the next one uses the new zones."""
        wanted = {camera.camera_id: camera for camera in self.db.load_cameras() if camera.enabled}
        settings = {camera_id: (camera, self._zone_settings(camera_id)) for camera_id, camera in wanted.items()}
        for camera_id in list(self.workers):
            if settings.get(camera_id) != self._settings[camera_id]:
                self.workers.pop(camera_id).close()
        for camera_id, camera in wanted.items():
            if camera_id not in self.workers:
                log.info("%s: connecting", camera.name)
                self.workers[camera_id] = CameraWorker(self.db, camera)
                self._settings[camera_id] = settings[camera_id]

    def _zone_settings(self, camera_id: int) -> str:
        """The camera's zones and work regions: a change restarts its session with the new ones."""
        regions = self.db.camera_work_regions(camera_id) if self.db.schema_version() >= migrate.V6 else []
        return repr((self.db.list_zones(camera_id), regions))

    def run(self) -> None:
        self.db.service_started(os.getpid())
        interrupted = self.db.interrupt_open_sessions()
        if interrupted:
            log.info("Marked %d session(s) left open by an earlier runner as interrupted", interrupted)
        last_refresh = last_cleanup = -1e9
        try:
            while True:
                now = time.monotonic()
                if now - last_refresh >= config.SERVICE_REFRESH_S:
                    last_refresh = now
                    try:
                        if self.db.service_heartbeat():
                            log.info("Stop requested")
                            return
                        self.refresh()
                    except sqlite3.OperationalError as exc:  # database busy: try again next time
                        log.warning("Database: %s", exc)
                if now - last_cleanup >= config.CLEANUP_INTERVAL_S:
                    last_cleanup = now
                    deleted = delete_old_pictures()
                    if deleted:
                        log.info("Deleted %d alert pictures older than %d days", deleted, config.SNAPSHOT_KEEP_DAYS)
                busy = False
                for worker in list(self.workers.values()):  # live cameras first
                    try:
                        busy |= worker.step()
                    except sqlite3.OperationalError as exc:
                        log.warning("%s: database: %s", worker.camera.name, exc)
                    except Exception:
                        # One camera's problem must not stop the others.
                        log.exception("%s: analysis failed; starting it again", worker.camera.name)
                        try:
                            worker.end_session(SESSION_FAILED)
                        except Exception:
                            log.exception("%s: could not save the session", worker.camera.name)
                            worker.recorder = None
                        worker.last_analysis = time.monotonic() + config.SERVICE_REFRESH_S
                try:
                    busy |= self.video.step()  # videos use the time the cameras leave
                except sqlite3.OperationalError as exc:
                    log.warning("Video: database: %s", exc)
                except Exception as exc:
                    log.exception("Video analysis failed")
                    self.video.finish(SESSION_FAILED, f"Analysis failed: {exc}")
                if not busy:
                    time.sleep(0.02)
        finally:
            for worker in self.workers.values():
                try:
                    worker.close()
                except Exception:
                    log.exception("%s: could not save the last results", worker.camera.name)
            try:
                self.video.finish(SESSION_INTERRUPTED)
            except Exception:
                log.exception("Video: could not save the last results")
            self.db.service_stopped()
            log.info("Service stopped")


def main() -> int:
    config.SERVICE_LOG.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        RotatingFileHandler(config.SERVICE_LOG, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    ]
    if sys.stderr is not None and sys.stderr.isatty():
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    if Database(config.DB_PATH).schema_version() < migrate.V4:
        log.error(
            "The database needs the version 4 update before monitoring can run. Stop the app, then run: "
            "python -m sentinel.storage.migrate %s --confirm-real", config.DB_PATH,
        )
        return 1
    try:
        lock = acquire_lock()
    except ServiceAlreadyRunning:
        log.warning("The service is already running")
        return 1
    if sys.platform == "win32":  # keep the PC awake while monitoring; ends with this process
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        log.info("Service started")
        Service().run()
    except KeyboardInterrupt:
        pass
    except Exception:
        log.exception("The service stopped because of an error")
        return 1
    finally:
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
