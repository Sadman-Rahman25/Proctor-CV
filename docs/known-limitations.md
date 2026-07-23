# Known limitations

## Distance / face size
- FaceMesh reliably detects faces from ~30cm to ~1m at 640x480 webcam resolution.
- At 1280x720 with min_detection_confidence=0.3, this extends to ~1.5m.
- Beyond that, detection drops out and gaze/head-pose signals go silent.
- Proctoring implication: students sitting far back from their camera will not be monitored effectively. This is a coverage gap that should be surfaced to the reviewer explicitly (e.g., a "student out of range" event, distinct from "student left the frame").

## To investigate on Day 10
- Whether this failure mode disproportionately affects certain groups (e.g., students in small rooms with laptop on a desk vs. students with dedicated webcams at close range) — this could be a fairness issue, not just a technical one.

## Camera angle sensitivity
Detection thresholds are sensitive to webcam mounting angle:
- Webcam looking up at student's face (laptop on lap, low desk): pitch angles under-read for downward gaze, making "looking at lap" harder to detect via head pose alone.
- Webcam at eye level: pitch angles read accurately.
- Webcam above eye level (external monitor): pitch over-reads for downward gaze, may false-flag looking at keyboard.

Implication: a single fixed pitch threshold cannot serve all camera setups. Production system should either calibrate per-student (detect neutral pose at exam start) or use a wider threshold with the gaze signal as a supplement.
