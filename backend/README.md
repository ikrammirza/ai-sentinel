# AI Sentinel platform

FastAPI and PostgreSQL service that stores events from the vision side and reports a
timeline and time per zone for each person. This is a demo with no login: keep it on
localhost.

## Run (Windows, PowerShell)

```powershell
cd backend
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn sentinel_api.main:app --port 8010
```

Then, in a second terminal, send made-up events and print the resulting timelines:

```powershell
python -m sentinel_api.fake_events --reset
```

`--reset` deletes all stored events first. API docs: http://127.0.0.1:8010/docs

Without `DATABASE_URL`, a local PostgreSQL from the `pgserver` package starts by itself and
keeps its data in `backend/.pgdata`. To use another server, set for example
`DATABASE_URL=postgresql://user:password@localhost:5432/sentinel`.

Tables are created on startup but never altered. After changing `models.py`, recreate the
database (for the local one: stop the API and delete `backend/.pgdata`).

## Test

```powershell
python -m pytest
```

Tests use their own temporary PostgreSQL. If you set `TEST_DATABASE_URL`, that database is
wiped.

## Event format

This is what the vision side sends. See [docs/event-format.md](../docs/event-format.md).
