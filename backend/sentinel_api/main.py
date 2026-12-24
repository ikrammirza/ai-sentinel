"""HTTP API. Start with: uvicorn sentinel_api.main:app --port 8010"""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine, delete, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from . import schemas, settings
from .db import make_engine
from .models import Base, Camera, Event, Person, Track, Zone
from .service import build_timelines, store_events


def get_session(request: Request):
    # Commits before the response is sent, so a client never sees success for a failed save.
    with Session(request.app.state.engine) as session, session.begin():
        yield session


Db = Annotated[Session, Depends(get_session, scope="function")]


def _require_cameras(session: Session, camera_ids: set[str]) -> None:
    known = set(session.scalars(select(Camera.id)))
    if unknown := camera_ids - known:
        raise HTTPException(
            422, f"Unknown camera_id: {sorted(unknown)}. Known cameras: {sorted(known)}."
        )


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or make_engine()
        Base.metadata.create_all(app.state.engine)
        with app.state.engine.begin() as connection:
            connection.execute(
                insert(Camera).on_conflict_do_nothing(),
                [{"id": id, "name": name} for id, name in settings.CAMERAS.items()],
            )
        yield
        app.state.engine.dispose()

    app = FastAPI(title="AI Sentinel API", lifespan=lifespan)

    @app.get("/api/health")
    def health(db: Db) -> dict:
        db.execute(text("select 1"))
        return {"status": "ok"}

    @app.get("/api/cameras")
    def list_cameras(db: Db) -> list[schemas.CameraOut]:
        return db.scalars(select(Camera).order_by(Camera.id)).all()

    # ---------- events ----------
    @app.post("/api/events")
    def add_events(batch: schemas.EventBatch, db: Db) -> schemas.IngestResult:
        _require_cameras(db, {e.camera_id for e in batch.events})
        return store_events(db, batch.events)

    @app.delete("/api/events", status_code=204)
    def clear_events(db: Db) -> None:
        """Delete all events, tracks and persons before re-running a video. Keeps zones."""
        for table in (Event, Track, Person):
            db.execute(delete(table))

    @app.get("/api/tracks")
    def list_tracks(db: Db) -> list[schemas.TrackOut]:
        """All tracks. person_id is null while a track has no match yet."""
        return db.scalars(select(Track).order_by(Track.camera_id, Track.track_id)).all()

    # ---------- zones ----------
    def zone_or_404(zone_id: int, db: Db) -> Zone:
        zone = db.get(Zone, zone_id)
        if zone is None:
            raise HTTPException(404, "Zone not found.")
        return zone

    ZoneById = Annotated[Zone, Depends(zone_or_404)]

    @app.get("/api/zones")
    def list_zones(db: Db, camera_id: str | None = None) -> list[schemas.ZoneOut]:
        query = select(Zone).order_by(Zone.id)
        if camera_id is not None:
            query = query.where(Zone.camera_id == camera_id)
        return db.scalars(query).all()

    @app.post("/api/zones", status_code=201)
    def add_zone(body: schemas.ZoneIn, db: Db) -> schemas.ZoneOut:
        _require_cameras(db, {body.camera_id})
        zone = Zone(**body.model_dump())
        db.add(zone)
        db.flush()
        return zone

    @app.put("/api/zones/{zone_id}")
    def replace_zone(body: schemas.ZoneIn, zone: ZoneById, db: Db) -> schemas.ZoneOut:
        _require_cameras(db, {body.camera_id})
        for field, value in body.model_dump().items():
            setattr(zone, field, value)
        return zone

    @app.delete("/api/zones/{zone_id}", status_code=204)
    def remove_zone(zone: ZoneById, db: Db) -> None:
        db.delete(zone)

    # ---------- persons ----------
    @app.get("/api/persons")
    def list_persons(db: Db) -> list[schemas.PersonSummary]:
        return build_timelines(db)

    @app.get("/api/persons/{person_id}/timeline")
    def person_timeline(person_id: str, db: Db) -> schemas.PersonTimeline:
        if found := build_timelines(db, person_id):
            return found[0]
        raise HTTPException(404, "No events for this person.")

    settings.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/snapshots", StaticFiles(directory=settings.SNAPSHOT_DIR), name="snapshots")
    return app


app = create_app()
