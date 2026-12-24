"""Settings, all overridable with environment variables."""

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent

# Leave DATABASE_URL unset to use the embedded development PostgreSQL.
DATABASE_URL = os.environ.get("DATABASE_URL")
EMBEDDED_DB_DIR = BACKEND_DIR / ".pgdata"

# The vision side writes snapshots here; the API serves them at /snapshots/.
SNAPSHOT_DIR = Path(
    os.environ.get("SNAPSHOT_DIR", BACKEND_DIR.parent / "outputs" / "snapshots")
)

# Same meaning as TRANSITION_FRAMES and LOST_TRACK_TIMEOUT_S in the root config.py.
CONFIRM_SAMPLES = int(os.environ.get("CONFIRM_SAMPLES", "3"))
LOST_TRACK_TIMEOUT_S = float(os.environ.get("LOST_TRACK_TIMEOUT_S", "2.0"))

CAMERAS = {"cam1": "Camera 1", "cam2": "Camera 2"}
