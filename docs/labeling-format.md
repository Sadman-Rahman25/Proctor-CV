# Clip labeling format

Each recorded clip has a JSON metadata file at `evals/clips/CLIP_ID.json`. The
recorder creates it with an empty `events` list. You fill in events by editing
the JSON directly.

## Event schema

Each event has:
- `start_sec` (float): when the event begins in the clip
- `end_sec` (float): when the event ends
- `type` (string): one of the values below
- `notes` (string, optional): free-text for your future self

## Event types

| Type | When to use |
|---|---|
| `looking_away` | Student is not looking at the screen (head turned OR eyes turned) |
| `phone_visible` | A phone is visible in frame |
| `book_visible` | A book / notebook is visible in frame |
| `second_person` | Another person is in frame |
| `no_face` | Student's face is not detectable |
| `obscured_face` | Face partially covered / turned so far no landmarks visible |
| `normal` | NOTHING is suspicious. This is the counterexample class for false-positive scoring. |

## Example — filled in

```json
{
  "clip_id": "smoke_test_01",
  "video_path": "evals\\clips\\smoke_test_01.mp4",
  "duration_sec": 15.0,
  "fps": 15.0,
  "frame_width": 1280,
  "frame_height": 720,
  "events": [
    {
      "start_sec": 0.5,
      "end_sec": 4.0,
      "type": "normal",
      "notes": "sitting still looking at camera"
    },
    {
      "start_sec": 5.0,
      "end_sec": 8.5,
      "type": "looking_away",
      "notes": "glanced at lap"
    },
    {
      "start_sec": 9.0,
      "end_sec": 12.0,
      "type": "phone_visible",
      "notes": "held phone up at chest level"
    }
  ],
  "scenario_notes": "brief looking away and phone glance for smoke test"
}
```

## Rules to keep the eval meaningful

1. `start_sec < end_sec` always
2. Don't overlap events of the SAME type (overlaps between different types are fine)
3. Every `normal` window should be a period where NOTHING was happening — even a brief glance during a "normal" window will look like a false positive
4. Aim for at least 2-3 events per clip so eval numbers mean something
