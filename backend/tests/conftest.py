import os

import pytest
from fastapi.testclient import TestClient

from sentinel_api.db import make_engine, start_embedded_postgres
from sentinel_api.main import create_app
from sentinel_api.models import Base


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    # Never falls back to DATABASE_URL: these tests wipe the database.
    url = os.environ.get("TEST_DATABASE_URL") or start_embedded_postgres(
        tmp_path_factory.mktemp("pg")
    )
    return make_engine(url)


@pytest.fixture
def client(engine):
    Base.metadata.drop_all(engine)
    with TestClient(create_app(engine)) as client:
        yield client
