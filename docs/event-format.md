# Event format (proposal, to be agreed by A and B)

The vision side sends one event per tracked person per sampled frame:
`POST http://127.0.0.1:8010/api/events`, 1 to 1000 events per call.

```json
{
  "events": [
    {
      "camera_id": "cam1",
      "track_id": 7,
      "person_id": "P1",
      "time": "2026-01-01T10:00:03.200Z",
      "foot": {"x": 0.42, "y": 0.88},
      "bbox": [0.37, 0.41, 0.47, 0.88],
      "snapshot": "cam1/7_3200.jpg"
    }
  ]
}
```

| Field | Rule |
|---|---|
| `camera_id` | `cam1` or `cam2`. |
| `track_id` | ByteTrack ID. Unique per camera only. Skip boxes that have no ID yet. |
| `person_id` | The same ID on both cameras. `null` or omitted until matched. Letters, digits, `_`, `-`. |
| `time` | When the frame was filmed, with time zone: shared video start time + frame index / FPS. Not the processing time. |
| `foot` | Bottom center of the box, 0 to 1. Divide pixels by frame width and height. |
| `bbox` | Optional `[x1, y1, x2, y2]`, 0 to 1. Needed to draw boxes on the dashboard. |
| `snapshot` | Optional path relative to `outputs/snapshots`, with forward slashes. |

Rules

- Send about 5 events per second per person. A gap over 2 seconds counts as a lost track,
  and entering or leaving a zone needs 3 samples in a row.
- A person belongs to the whole track. A match sent late also covers the track's earlier
  events, the newest non-null `person_id` wins, and `null` never clears a match.
- Re-sending events is safe: same camera, track and time is stored once.
- If any event in a call is invalid, the whole call is rejected with status 422 and a reason.
- Before processing a video again, call `DELETE /api/events`. It removes all events and
  persons and keeps the zones. Otherwise reused track IDs mix with the previous run.
