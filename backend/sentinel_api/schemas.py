"""Request and response bodies. EventIn is the contract with the vision side."""

from pathlib import PurePosixPath
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from .geometry import polygon_problem

Unit = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored


class Foot(Strict):
    x: Unit
    y: Unit


class EventIn(Strict):
    camera_id: str
    track_id: int = Field(ge=0, le=2**31 - 1)
    person_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    time: AwareDatetime
    foot: Foot
    bbox: tuple[Unit, Unit, Unit, Unit] | None = None
    snapshot: str | None = Field(default=None, max_length=300)

    @field_validator("bbox")
    @classmethod
    def _bbox_order(cls, box):
        if box and not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError("bbox must be [x1, y1, x2, y2] with x1 < x2 and y1 < y2")
        return box

    @field_validator("snapshot")
    @classmethod
    def _snapshot_relative(cls, path):
        if path is not None and (
            not path
            or any(c in path for c in "\\:\0")
            or path.startswith("/")
            or ".." in PurePosixPath(path).parts
        ):
            raise ValueError("snapshot must be a relative path with forward slashes")
        return path


class EventBatch(Strict):
    events: list[EventIn] = Field(min_length=1, max_length=1000)


class IngestResult(BaseModel):
    accepted: int
    duplicates: int


class ZoneIn(Strict):
    camera_id: str
    name: str = Field(min_length=1, max_length=100)
    restricted: bool = False
    polygon: list[tuple[Unit, Unit]] = Field(max_length=100)

    @field_validator("polygon")
    @classmethod
    def _usable(cls, polygon):
        if problem := polygon_problem(polygon):
            raise ValueError(problem)
        return polygon


class ZoneOut(ZoneIn):
    model_config = ConfigDict(from_attributes=True)
    id: int


class CameraOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str


class TrackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    camera_id: str
    track_id: int
    person_id: str | None


class ZoneTime(BaseModel):
    zone_id: int
    zone_name: str
    camera_id: str
    restricted: bool
    visits: int
    seconds: float


class Appearance(BaseModel):
    camera_id: str
    start: AwareDatetime
    end: AwareDatetime
    seconds: float


class ZoneVisit(Appearance):
    zone_id: int
    zone_name: str
    restricted: bool
    exit_observed: bool


class PersonSummary(BaseModel):
    person_id: str
    first_seen: AwareDatetime
    last_seen: AwareDatetime
    zone_times: list[ZoneTime]


class PersonTimeline(PersonSummary):
    appearances: list[Appearance]
    zone_visits: list[ZoneVisit]
