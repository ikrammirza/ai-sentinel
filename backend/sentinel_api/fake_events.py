"""Sends made-up events, so the platform can be built and tested without the vision side.

P1 walks through camera 1, then appears on camera 2, where the tracker switches ID halfway.
P2 stays on camera 1 and spends time in the restricted zone.

Usage: python -m sentinel_api.fake_events [--url http://127.0.0.1:8010] [--reset]
"""

import argparse
import random
from datetime import datetime, timedelta, timezone

import httpx

EVENTS_PER_SECOND = 5

ZONES = [
    {
        "camera_id": "cam1",
        "name": "Entrance",
        "restricted": False,
        "polygon": [[0.0, 0.5], [0.4, 0.5], [0.4, 1.0], [0.0, 1.0]],
    },
    {
        "camera_id": "cam1",
        "name": "Server room",
        "restricted": True,
        "polygon": [[0.6, 0.5], [1.0, 0.5], [1.0, 0.75], [0.6, 0.75]],
    },
    {
        "camera_id": "cam2",
        "name": "Work area",
        "restricted": False,
        "polygon": [[0.3, 0.4], [0.9, 0.4], [0.9, 1.0], [0.3, 1.0]],
    },
]

# camera, track, person, start second, end second, start foot, end foot
WALKS = [
    ("cam1", 1, "P1", 0, 10, (0.05, 0.9), (0.95, 0.9)),
    ("cam2", 1, "P1", 14, 22, (0.05, 0.8), (0.5, 0.8)),
    ("cam2", 2, "P1", 22.6, 30, (0.5, 0.8), (0.6, 0.8)),
    ("cam1", 2, "P2", 3, 9, (0.3, 0.6), (0.7, 0.6)),
    ("cam1", 2, "P2", 9, 20, (0.7, 0.6), (0.8, 0.6)),
    ("cam1", 2, "P2", 20, 26, (0.8, 0.6), (0.3, 0.6)),
]


def make_events(start: datetime, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    events = []
    for camera, track, person, begin, end, (x1, y1), (x2, y2) in WALKS:
        steps = round((end - begin) * EVENTS_PER_SECOND)
        for step in range(steps):
            x = x1 + (x2 - x1) * step / steps + rng.uniform(-0.004, 0.004)
            y = y1 + (y2 - y1) * step / steps + rng.uniform(-0.004, 0.004)
            seconds = begin + step / EVENTS_PER_SECOND
            events.append(
                {
                    "camera_id": camera,
                    "track_id": track,
                    # Matching needs a moment, so the first second of a track has no person.
                    "person_id": person if step >= EVENTS_PER_SECOND else None,
                    "time": (start + timedelta(seconds=seconds)).isoformat(),
                    "foot": {"x": x, "y": y},
                    "bbox": [max(0, x - 0.05), y - 0.4, min(1, x + 0.05), y],
                    "snapshot": None,
                }
            )
    return sorted(events, key=lambda e: e["time"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Send made-up events to the API.")
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--reset", action="store_true", help="delete ALL stored events first")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=30) as client:

        def call(method: str, path: str, **kwargs):
            response = client.request(method, path, **kwargs)
            if response.is_error:
                raise SystemExit(f"{method} {path}: {response.status_code} {response.text}")
            return response.json() if response.content else None

        if args.reset:
            call("DELETE", "/api/events")
        if not call("GET", "/api/zones"):
            for zone in ZONES:
                call("POST", "/api/zones", json=zone)

        events = make_events(datetime.now(timezone.utc) - timedelta(seconds=30))
        for i in range(0, len(events), 100):
            call("POST", "/api/events", json={"events": events[i : i + 100]})
        print(f"Sent {len(events)} events.")

        for person in call("GET", "/api/persons"):
            timeline = call("GET", f"/api/persons/{person['person_id']}/timeline")
            print(f"\n{timeline['person_id']}")
            for a in timeline["appearances"]:
                print(f"  {a['start'][11:19]} to {a['end'][11:19]}  {a['camera_id']}")
            for z in timeline["zone_times"]:
                flag = " (restricted)" if z["restricted"] else ""
                print(f"  {z['seconds']:6.1f} s in {z['zone_name']}{flag}, visits: {z['visits']}")


if __name__ == "__main__":
    main()
