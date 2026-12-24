"""Database engine creation."""

from pathlib import Path

from sqlalchemy import Engine, create_engine

from . import settings


def start_embedded_postgres(data_dir: Path) -> str:
    """Start (or join) a local PostgreSQL and return its URL. It stops on process exit."""
    try:
        import pgserver
    except ImportError:
        raise RuntimeError(
            "Set DATABASE_URL, or run 'pip install -r requirements-dev.txt' "
            "to use the embedded PostgreSQL."
        ) from None
    return pgserver.get_server(data_dir).get_uri()


def make_engine(url: str | None = None) -> Engine:
    url = url or settings.DATABASE_URL or start_embedded_postgres(settings.EMBEDDED_DB_DIR)
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg://" + url[len(prefix):]
    # GMT rather than UTC: it is built in, and the embedded server has no time zone files.
    return create_engine(url, pool_pre_ping=True, connect_args={"options": "-c timezone=GMT"})
