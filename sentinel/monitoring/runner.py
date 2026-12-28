"""AI Sentinel background service: analyses all enabled cameras without a browser.

Start it on the Cameras page, or with:  python service.py
One thread per camera reads the video; the analysis runs in turn, always on each camera's newest
picture. Results go to the database, where the web pages read them.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sqlite3
import sys
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from logging.handlers import RotatingFileHandler

import cv2
import numpy as np

from sentinel import config
from sentinel.activity.monitor import ActivityMonitor
from sentinel.vision.cameras import ONLINE, Camera, CameraStream
from sentinel.storage.database import LIVE_RUN_NAME, RUN_RUNNING, RUN_STOPPED, Database
from sentinel.vision.detector import POSE_MODEL_NAME, load_model
from sentinel.zones.engine import EventEngine, ZoneDef
from sentinel.zones.geometry import ZoneConfigError
from sentinel.monitoring.pipeline import process_frame
from sentinel.vision.tracker import reset_tracking
from sentinel.workforce import Schedule, Shift, StationMonitor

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


class Unsaved:
    """Hands out only the records that are new or may still change since the last save."""

    def __init__(self) -> None:
        self._count = 0
        self._open: list = []

    def batch(self, records: list) -> list:
        return self._open + records[self._count :]

    def done(self, records: list, is_open: Callable[[object], bool]) -> None:
        self._open = [record for record in self.batch(records) if is_open(record)]
        self._count = len(records)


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


class Session:
    """One uninterrupted period of one camera, stored as one run. A longer signal loss starts a
    new session, so the lost time never counts as workers being away."""

    def __init__(self, db: Database, camera: Camera, started: float, schedule_shifts: list[Shift]) -> None:
        self.db = db
        self.started = started
        self.started_at = datetime.now()
        self.warning = ""
        try:
            zones = [ZoneDef.from_settings(f"z{i}", zone) for i, zone in enumerate(db.load_zones(camera.name))]
            self.engine = self._engine(zones)
        except ZoneConfigError as exc:
            self.warning = f"Zones not used: {exc}"
            self.engine = self._engine([])
        self.monitor = ActivityMonitor(config.LIVE_ACTIVITY_WINDOW_S, config.LIVE_LOST_TRACK_TIMEOUT_S)
        self.stations = StationMonitor(
            self.engine, self.monitor, Schedule(schedule_shifts, self.started_at), config.LIVE_SAVE_INTERVAL_S
        )
        self.run_id = db.start_run(camera.name, LIVE_RUN_NAME, self.started_at)
        self.last_t = 0.0
        self._visits, self._events, self._activities = Unsaved(), Unsaved(), Unsaved()

    @staticmethod
    def _engine(zones: list[ZoneDef]) -> EventEngine:
        return EventEngine(zones, config.LIVE_TRANSITION_FRAMES, config.LIVE_LOST_TRACK_TIMEOUT_S)

    def save(self, status: str = RUN_RUNNING) -> list:
        """Store what changed and return the station status."""
        stations = self.stations.status(self.last_t)
        # Hours can still change backwards: "possibly idle" is decided only after its limit.
        longest = max((zone.inactive_limit_s for zone in self.stations.stations), default=0.0)
        hours = self.stations.hourly(max(0.0, self.last_t - longest - 2 * config.REJOIN_GAP_S), self.last_t)
        engine, monitor = self.engine, self.monitor
        self.db.save_run(
            self.run_id,
            status,
            self.last_t,
            self._visits.batch(engine.visits),
            self._events.batch(engine.events),
            self._activities.batch(monitor.segments),
            stations,
            hours,
        )
        current = monitor.current_segment_numbers()
        self._visits.done(engine.visits, lambda visit: visit.exit_s is None)
        self._events.done(engine.events, lambda event: False)
        self._activities.done(monitor.segments, lambda segment: segment.segment_no in current)
        return stations

    def close(self) -> None:
        self.engine.finalize(self.last_t)
        self.save(RUN_STOPPED)


class CameraWorker:
    """Analysis of one camera."""

    def __init__(self, db: Database, camera: Camera, shifts: list[Shift]) -> None:
        self.db = db
        self.camera = camera
        self.shifts = shifts
        self.model = load_model(POSE_MODEL_NAME)  # own copy: the tracker's memory lives in it
        self.stream = CameraStream(camera)
        self.stream.start()
        self.session: Session | None = None
        self.interruptions = 0  # as counted by the stream when the session started
        self.last_analysis = 0.0
        self.last_publish = 0.0
        self.last_picture = 0.0
        self.last_inference = 0.0
        self.processed: deque[float] = deque(maxlen=20)
        self.people = 0
        self.picture_small: np.ndarray | None = None

    def step(self) -> bool:
        """Analyse the newest picture, if there is one. Returns False when there was nothing to do."""
        now = time.monotonic()
        if self.session and (
            now - self.stream.last_signal > config.SIGNAL_LOST_S
            or self.stream.interruptions != self.interruptions
            or self.session.started_at.date() != datetime.now().date()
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
        self.processed.append(now)

        if self.session is None:
            self.interruptions = self.stream.interruptions
            reset_tracking(self.model, restart_ids=False)
            self.session = Session(self.db, self.camera, captured, self.shifts)
            self.picture_small = None
            height, width = frame.shape[:2]
            if width > config.LARGE_PICTURE_WIDTH and not self.session.warning:
                self.session.warning = f"Large picture ({width} × {height}). {config.SUB_STREAM_HINT}"
            log.info("%s: analysis started", self.camera.name)
        session = self.session
        t = max(session.last_t, captured - session.started)
        session.last_t = t

        if self._nothing_new(frame, now):
            session.engine.update([], t, frame)
            session.monitor.update([], t, frame.shape[0])
            session.stations.update(t, frame)
            return True
        result = process_frame(
            frame, 0, t, self.model, session.engine, imgsz=config.LIVE_IMGSZ, people_only=True,
            monitor=session.monitor, stations=session.stations,
        )
        self.last_inference = now
        self.people = sum(1 for det in result.detections if det["label"] == "PERSON")
        for event in result.new_events:
            log.info("%s: %s", self.camera.name, event.description)
        if now - self.last_picture >= config.LIVE_PICTURE_INTERVAL_S:
            self._write_picture(result.annotated_bgr)
            self.last_picture = now
        return True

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

    def _write_picture(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        if width > config.LIVE_PICTURE_WIDTH:
            frame = cv2.resize(
                frame, (config.LIVE_PICTURE_WIDTH, round(height * config.LIVE_PICTURE_WIDTH / width)),
                interpolation=cv2.INTER_AREA,
            )
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        path = config.LIVE_DIR / f"{self.camera.camera_id}.jpg"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data.tobytes())
            os.replace(temporary, path)
        except OSError:
            pass  # a web page is reading the file; the next picture follows shortly

    def fps(self) -> float:
        now = time.monotonic()
        recent = [moment for moment in self.processed if now - moment < 20]
        return (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 2 else 0.0

    def publish(self, error: str = "") -> None:
        """Save results and the live status shown on the web pages."""
        self.last_publish = time.monotonic()
        stations = []
        message = error or self.stream.message
        if self.session:
            stations = self.session.save()
            message = message or self.session.warning
        self.db.publish_status(
            self.camera.camera_id, self.stream.state, message, self.fps(), self.people if self.session else 0, stations
        )

    def end_session(self) -> None:
        session, self.session = self.session, None
        self.people = 0
        if session:
            session.close()
            log.info("%s: analysis ended", self.camera.name)

    def close(self) -> None:
        self.stream.stop()
        try:
            self.end_session()
        finally:
            self.db.clear_status(self.camera.camera_id)


class Service:
    def __init__(self) -> None:
        self.db = Database(config.DB_PATH)
        self.workers: dict[int, CameraWorker] = {}
        self._settings: dict[int, tuple] = {}

    def refresh(self) -> None:
        """Start, stop or restart cameras after their settings, zones or shifts changed."""
        shifts = self.db.load_shifts()
        wanted = {camera.camera_id: camera for camera in self.db.load_cameras() if camera.enabled}
        settings = {
            camera_id: (camera, repr(self.db.load_zones(camera.name)), repr(shifts))
            for camera_id, camera in wanted.items()
        }
        for camera_id in list(self.workers):
            if settings.get(camera_id) != self._settings[camera_id]:
                self.workers.pop(camera_id).close()
        for camera_id, camera in wanted.items():
            if camera_id not in self.workers:
                log.info("%s: connecting", camera.name)
                self.workers[camera_id] = CameraWorker(self.db, camera, shifts)
                self._settings[camera_id] = settings[camera_id]

    def run(self) -> None:
        self.db.service_started(os.getpid())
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
                for worker in list(self.workers.values()):
                    try:
                        busy |= worker.step()
                    except sqlite3.OperationalError as exc:
                        log.warning("%s: database: %s", worker.camera.name, exc)
                    except Exception:
                        # One camera's problem must not stop the others.
                        log.exception("%s: analysis failed; starting it again", worker.camera.name)
                        worker.session = None
                        worker.last_analysis = time.monotonic() + config.SERVICE_REFRESH_S
                if not busy:
                    time.sleep(0.02)
        finally:
            for worker in self.workers.values():
                try:
                    worker.close()
                except Exception:
                    log.exception("%s: could not save the last results", worker.camera.name)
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
