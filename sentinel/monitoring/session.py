"""One monitoring session: the shared analysis of a live camera period or an uploaded video.

Both kinds go through SessionRecorder, which runs the existing pipeline (tracking, zone presence,
posture and movement) on each analysed picture and records:
- tracks: first and last time each tracker ID was seen,
- visible periods: when each track was actually in view (short gaps bridged),
- zone visits, posture periods and movement periods,
- behaviour periods (database version 6): phone, talking, hands at work... from behaviour/monitor.py,
- objects and object interactions (database version 7): from objects/watcher.py,
and saves only what is new or may still change since the last save. All times are session seconds.
Tracker IDs belong to one session; they are never worker identities.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from sentinel import config
from sentinel.activity.monitor import ActivityMonitor
from sentinel.behaviour.monitor import BehaviourMonitor
from sentinel.behaviour.phone import PhoneDetector
from sentinel.behaviour.regions import WorkRegion
from sentinel.monitoring.people import PeopleGallery, find_continuations
from sentinel.monitoring.pipeline import FrameResult, process_frame
from sentinel.storage import migrate
from sentinel.objects.watcher import ObjectWatcher
from sentinel.storage.database import (
    BehaviourRecord,
    Database,
    InteractionRecord,
    ObjectRecord,
    SegmentRecord,
    SessionWorkRegion,
    SessionZone,
    TrackRecord,
)
from sentinel.vision.detector import DEFAULT_IMGSZ
from sentinel.vision.tracker import LIVE_TRACKER_CONFIG, VIDEO_TRACKER_CONFIG
from sentinel.zones.engine import EventEngine, ZoneDef
from sentinel.zones.geometry import ZoneConfigError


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


@dataclass
class _Period:
    seg_no: int
    track_id: int
    start_s: float
    end_s: float


class VisiblePeriods:
    """When each track was actually in view. A track missing for up to gap_s keeps its period;
    a longer absence ends it, and that time counts as not observed."""

    def __init__(self, gap_s: float) -> None:
        self.gap_s = gap_s
        self.periods: list[_Period] = []
        self.tracks: dict[int, list[float]] = {}  # track_id -> [first_s, last_s]
        self._open: dict[int, _Period] = {}
        self._changed: set[int] = set()

    def update(self, track_ids: list[int], t: float) -> None:
        for track_id in track_ids:
            seen = self.tracks.setdefault(track_id, [t, t])
            seen[1] = t
            self._changed.add(track_id)
            period = self._open.get(track_id)
            if period is not None and t - period.end_s <= self.gap_s:
                period.end_s = t
            else:
                period = _Period(len(self.periods) + 1, track_id, t, t)
                self.periods.append(period)
                self._open[track_id] = period
        for track_id, period in list(self._open.items()):
            if t - period.end_s > self.gap_s:
                del self._open[track_id]

    def open_numbers(self) -> set[int]:
        return {period.seg_no for period in self._open.values()}

    def take_changed_tracks(self) -> list[TrackRecord]:
        changed = [TrackRecord(tid, *self.tracks[tid]) for tid in sorted(self._changed)]
        self._changed.clear()
        return changed


def work_regions(zones: list[SessionZone], regions: list[SessionWorkRegion]) -> list[WorkRegion]:
    """The session's work regions for BehaviourMonitor, with their zone's colour and work profile."""
    by_zone = {zone.id: zone for zone in zones}
    result = []
    for region in regions:
        zone = by_zone.get(region.session_zone_id)
        if zone is None:
            continue
        result.append(WorkRegion(str(region.id), str(zone.id), region.name, region.kind, tuple(region.points),
                                 zone.color, zone.work_profile))
    return result


class SessionRecorder:
    """Analysis state and recording of one session (live or video)."""

    def __init__(self, db: Database, session_id: int, zones: list[SessionZone], live: bool) -> None:
        self.db = db
        self.session_id = session_id
        self.warning = ""
        transition = config.LIVE_TRANSITION_FRAMES if live else config.TRANSITION_FRAMES
        lost_s = config.LIVE_LOST_TRACK_TIMEOUT_S if live else config.LOST_TRACK_TIMEOUT_S
        # The zone id is the session zone id, so visits point at the zone as it was at the start.
        definitions = [ZoneDef(str(zone.id), zone.name, list(zone.points), zone.color) for zone in zones]
        try:
            self.engine = EventEngine(definitions, transition, lost_s)
        except ZoneConfigError as exc:
            self.warning = f"Zones not used: {exc}"
            self.engine = EventEngine([], transition, lost_s)
        self.monitor = (
            ActivityMonitor(config.LIVE_ACTIVITY_WINDOW_S, config.LIVE_LOST_TRACK_TIMEOUT_S) if live else ActivityMonitor()
        )
        self.visible = VisiblePeriods(config.OBSERVE_GAP_LIVE_S if live else config.OBSERVE_GAP_VIDEO_S)
        self.imgsz = config.LIVE_IMGSZ if live else DEFAULT_IMGSZ
        self.tracker = LIVE_TRACKER_CONFIG if live else VIDEO_TRACKER_CONFIG
        self.last_t = 0.0
        self.people = 0
        self.identity = db.schema_version() >= migrate.V5  # worker names on the picture
        self.labels: dict[int, str] = {}
        self._labels_read = -1e9
        self.gallery = PeopleGallery(session_id)  # a picture of each person, for Who is who
        self.behaviour: BehaviourMonitor | None = None  # behaviour cues need database version 6
        if config.BEHAVIOUR_ENABLED and db.schema_version() >= migrate.V6:
            self.behaviour = BehaviourMonitor(
                work_regions(zones, db.session_work_regions(session_id)),
                config.LIVE_BEHAVIOUR_WINDOW_S if live else config.BEHAVIOUR_WINDOW_S,
                lost_s,
                PhoneDetector() if config.PHONE_DETECTION else None,
            )
        self.objects: ObjectWatcher | None = None  # automatic objects need database version 7
        if config.OBJECT_DETECTION and db.schema_version() >= migrate.V7:
            self.objects = ObjectWatcher(live, lost_s)
        self._visible, self._visits, self._postures, self._motions = Unsaved(), Unsaved(), Unsaved(), Unsaved()
        self._behaviours, self._interactions = Unsaved(), Unsaved()

    def process(self, frame: np.ndarray, frame_idx: int, t: float, model) -> FrameResult:
        """Analyse one picture. Call in time order."""
        t = max(self.last_t, t)
        now = time.monotonic()
        if self.identity and now - self._labels_read >= config.LABEL_REFRESH_S:
            self._labels_read = now
            continuations = find_continuations(self.gallery.tracks, config.HANDOVER_GAP_S, config.HANDOVER_MAX_DISTANCE)
            if continuations:  # identified people who reappeared under a new number keep their identity
                self.db.carry_identities(self.session_id, continuations)
            self.labels = self.db.identity_labels(self.session_id, t)
        clean = frame.copy()  # the zones are drawn onto frame
        result = process_frame(
            frame, frame_idx, t, model, self.engine, imgsz=self.imgsz, monitor=self.monitor, labels=self.labels,
            tracker=self.tracker, behaviour=self.behaviour, objects=self.objects,
        )
        self.gallery.update(clean, result.detections, t)
        self.last_t = t
        self.people = len(result.detections)  # the detector finds people only
        self.visible.update([d["track_id"] for d in result.detections if d.get("track_id") is not None], t)
        return result

    def nobody(self, frame: np.ndarray, t: float) -> None:
        """Record an unchanged, empty picture without running the detector."""
        t = max(self.last_t, t)
        self.engine.update([], t, frame)
        self.monitor.update([], t, frame.shape[0])
        if self.behaviour is not None:
            self.behaviour.update(None, [], t)
        if self.objects is not None:
            self.objects.update(None, [], t)
        self.visible.update([], t)
        self.last_t = t
        self.people = 0

    def save(self, analysis_fps: float) -> None:
        """Store what changed since the last save."""
        engine, monitor, visible = self.engine, self.monitor, self.visible
        motion_numbers = {id(period): number for number, period in enumerate(monitor.motion, start=1)}
        open_motion = {id(period) for period in monitor.open_motion_periods()}
        open_postures = monitor.current_segment_numbers()
        open_visible = visible.open_numbers()

        visible_batch = self._visible.batch(visible.periods)
        visit_batch = self._visits.batch(engine.visits)
        posture_batch = self._postures.batch(monitor.segments)
        motion_batch = self._motions.batch(monitor.motion)
        behaviour = self.behaviour
        behaviour_batch = self._behaviours.batch(behaviour.segments) if behaviour is not None else []
        open_behaviours = behaviour.current_segment_numbers() if behaviour is not None else set()
        watcher = self.objects
        interaction_batch = self._interactions.batch(watcher.interactions.periods) if watcher is not None else []
        open_interactions = watcher.interactions.open_numbers() if watcher is not None else set()
        changed_objects = watcher.scene.take_changed() if watcher is not None else []
        self.db.save_session_progress(
            self.session_id,
            self.last_t,
            self.people,
            analysis_fps,
            visible.take_changed_tracks(),
            [SegmentRecord(p.seg_no, p.track_id, "", p.start_s, p.end_s) for p in visible_batch],
            visit_batch,
            [SegmentRecord(s.segment_no, s.track_id, s.activity, s.start_s, s.end_s) for s in posture_batch],
            [SegmentRecord(motion_numbers[id(m)], m.track_id, m.state, m.start_s, m.end_s) for m in motion_batch],
            [
                BehaviourRecord(b.segment_no, b.track_id, b.behaviour, b.start_s, b.end_s, round(b.evidence, 3), b.detail)
                for b in behaviour_batch
            ],
            [
                ObjectRecord(o.object_no, o.label, o.category, watcher.scene.normalized_box(o), o.first_s, o.last_s,
                             o.sightings, round(o.best_confidence, 3))
                for o in changed_objects
            ],
            [
                InteractionRecord(i.period_no, i.track_id, i.object_no, i.label, i.category, i.kind, i.description,
                                  i.start_s, i.end_s, round(i.evidence, 3))
                for i in interaction_batch
            ],
        )
        self._visible.done(visible.periods, lambda p: p.seg_no in open_visible)
        self._visits.done(engine.visits, lambda visit: visit.exit_s is None)
        self._postures.done(monitor.segments, lambda s: s.segment_no in open_postures)
        self._motions.done(monitor.motion, lambda m: id(m) in open_motion)
        if behaviour is not None:
            self._behaviours.done(behaviour.segments, lambda b: b.segment_no in open_behaviours)
        if watcher is not None:
            self._interactions.done(watcher.interactions.periods, lambda i: i.period_no in open_interactions)
        self.gallery.write()

    def close(self, status: str, analysis_fps: float = 0.0, error: str | None = None) -> None:
        """End the session: close open visits, save everything, record the final status."""
        self.engine.finalize(self.last_t)
        if self.objects is not None:
            self.objects.finish()
        self.people = 0
        self.save(analysis_fps)
        if self.identity:  # the last reappearances; later assignments are carried over by the Monitoring page
            continuations = find_continuations(self.gallery.tracks, config.HANDOVER_GAP_S, config.HANDOVER_MAX_DISTANCE)
            if continuations:
                self.db.carry_identities(self.session_id, continuations)
        self.db.set_session_status(self.session_id, status, error)


def write_picture(frame: np.ndarray, path) -> None:
    """Save a labelled picture for the web pages (replaced atomically, so pages never read half a file)."""
    height, width = frame.shape[:2]
    if width > config.LIVE_PICTURE_WIDTH:
        frame = cv2.resize(
            frame, (config.LIVE_PICTURE_WIDTH, round(height * config.LIVE_PICTURE_WIDTH / width)),
            interpolation=cv2.INTER_AREA,
        )
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data.tobytes())
        os.replace(temporary, path)
    except OSError:
        pass  # a web page is reading the file; the next picture follows shortly
