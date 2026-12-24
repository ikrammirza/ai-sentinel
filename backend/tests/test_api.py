from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from sentinel_api.fake_events import ZONES, make_events

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def event(second=0, **changes):
    base = {
        "camera_id": "cam1",
        "track_id": 1,
        "person_id": "P1",
        "time": (T0 + timedelta(seconds=second)).isoformat(),
        "foot": {"x": 0.5, "y": 0.5},
    }
    return base | changes


def send(client, *events):
    response = client.post("/api/events", json={"events": list(events)})
    assert response.status_code == 200, response.text
    return response.json()


def test_day_one_gate_single_timeline_across_cameras(client):
    for zone in ZONES:
        assert client.post("/api/zones", json=zone).status_code == 201
    send(client, *make_events(T0))

    people = client.get("/api/persons").json()
    assert [p["person_id"] for p in people] == ["P1", "P2"]

    p1 = client.get("/api/persons/P1/timeline").json()
    # The ID switch on camera 2 must not split the appearance or the zone visit.
    assert [a["camera_id"] for a in p1["appearances"]] == ["cam1", "cam2"]
    assert [(z["zone_name"], z["visits"]) for z in p1["zone_times"]] == [
        ("Entrance", 1),
        ("Work area", 1),
    ]
    # Entrance: x from 0.05 to 0.4 at 0.09 per second. Work area: from 18.4 s to 30 s.
    assert [z["seconds"] for z in p1["zone_times"]] == pytest.approx([3.9, 11.4], abs=0.4)

    restricted = [z for z in people[1]["zone_times"] if z["restricted"]]
    # Enters x > 0.6 at 7.5 s and leaves at 22.4 s.
    assert [z["seconds"] for z in restricted] == pytest.approx([14.9], abs=0.4)


def test_resending_a_batch_is_harmless(client):
    assert send(client, event(0), event(1)) == {"accepted": 2, "duplicates": 0}
    assert send(client, event(1), event(2)) == {"accepted": 1, "duplicates": 1}


def test_late_match_covers_earlier_events_and_null_does_not_clear_it(client):
    send(client, event(0, person_id=None))
    assert client.get("/api/persons").json() == []
    send(client, event(1))
    send(client, event(2, person_id=None))
    [person] = client.get("/api/persons").json()
    first, last = (datetime.fromisoformat(person[k]) for k in ("first_seen", "last_seen"))
    assert (first, last) == (T0, T0 + timedelta(seconds=2))


def test_rematch_moves_the_whole_track(client):
    send(client, event(0), event(1, person_id="P2"))
    assert [p["person_id"] for p in client.get("/api/persons").json()] == ["P2"]
    assert client.get("/api/persons/P1/timeline").status_code == 404


def test_same_track_id_on_two_cameras_is_two_tracks(client):
    send(client, event(0), event(0, camera_id="cam2", person_id="P2"))
    assert len(client.get("/api/tracks").json()) == 2
    assert len(client.get("/api/persons").json()) == 2


def test_two_cameras_posting_at_once(client):
    def post(n):
        camera = "cam1" if n % 2 else "cam2"
        people = ["P1", "P2"] if n % 2 else ["P2", "P1"]
        batch = [
            event(n + i / 10, camera_id=camera, track_id=i, person_id=p)
            for i, p in enumerate(people)
        ]
        return send(client, *batch)["accepted"]

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(post, range(40))) == 80


@pytest.mark.parametrize(
    "bad",
    [
        {"camera_id": "cam9"},
        {"time": "2026-01-01T00:00:00"},  # no time zone
        {"foot": {"x": 640, "y": 360}},  # pixels
        {"bbox": [0.5, 0.1, 0.4, 0.9]},
        {"snapshot": "../secret.jpg"},
        {"snapshot": "C:/secret.jpg"},
        {"personid": "P1"},
    ],
)
def test_bad_event_rejects_the_whole_batch(client, bad):
    response = client.post("/api/events", json={"events": [event(0), event(1, **bad)]})
    assert response.status_code == 422
    assert client.get("/api/tracks").json() == []


def test_zone_edits_recompute_time_and_reset_keeps_zones(client):
    send(client, *(event(n) for n in range(5)))
    zone = {
        "camera_id": "cam1",
        "name": "Lab",
        "restricted": True,
        "polygon": [[0.6, 0], [1, 0], [1, 1]],
    }
    zone_id = client.post("/api/zones", json=zone).json()["id"]
    assert client.get("/api/persons").json()[0]["zone_times"] == []

    zone["polygon"] = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert client.put(f"/api/zones/{zone_id}", json=zone).status_code == 200
    assert client.get("/api/persons").json()[0]["zone_times"][0]["seconds"] == 4

    assert client.delete("/api/events").status_code == 204
    assert client.get("/api/persons").json() == []
    assert len(client.get("/api/zones", params={"camera_id": "cam1"}).json()) == 1
    assert client.get("/api/zones", params={"camera_id": "cam2"}).json() == []

    assert client.delete(f"/api/zones/{zone_id}").status_code == 204
    assert client.delete(f"/api/zones/{zone_id}").status_code == 404


def test_crossing_polygon_and_unknown_camera_are_rejected(client):
    zone = {"camera_id": "cam1", "name": "Bow tie", "polygon": [[0, 0], [1, 1], [1, 0], [0, 1]]}
    assert client.post("/api/zones", json=zone).status_code == 422
    zone |= {"camera_id": "cam9", "polygon": [[0, 0], [1, 0], [1, 1]]}
    assert client.post("/api/zones", json=zone).status_code == 422
