"""Database tables."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    name: Mapped[str]
    restricted: Mapped[bool]
    polygon: Mapped[list] = mapped_column(JSONB)  # [[x, y], ...] normalized 0-1


class Person(Base):
    __tablename__ = "persons"

    id: Mapped[str] = mapped_column(primary_key=True)


class Track(Base):
    """One tracker ID on one camera.

    The person belongs to the track, not to each event, so a match made late also
    applies to the events that arrived before it.
    """

    __tablename__ = "tracks"
    __table_args__ = (UniqueConstraint("camera_id", "track_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"))
    track_id: Mapped[int]
    person_id: Mapped[str | None] = mapped_column(ForeignKey("persons.id"), index=True)


class Event(Base):
    __tablename__ = "events"
    # Makes re-sending a batch harmless, and serves the ordered per-track reads.
    __table_args__ = (UniqueConstraint("track_pk", "time"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    track_pk: Mapped[int] = mapped_column(ForeignKey("tracks.id"))
    time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    foot_x: Mapped[float]
    foot_y: Mapped[float]
    bbox: Mapped[list | None] = mapped_column(JSONB(none_as_null=True))
    snapshot: Mapped[str | None]
