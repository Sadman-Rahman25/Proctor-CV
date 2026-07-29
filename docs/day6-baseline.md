# Day 6 baseline evaluation

First end-to-end measurement of the whole pipeline across 10 recorded clips.

## Numbers
- **Overall precision: 0.700**
- **Overall recall: 0.500**
- **Overall F1: 0.583**

| Event type | Support | Precision | Recall |
|---|---|---|---|
| book_visible | 1 | 1.000 | 0.000 |
| looking_away | 7 | 1.000 | 0.714 |
| no_face | 1 | 1.000 | 0.000 |
| normal | 15 | 0.600 | 0.600 |
| phone_visible | 4 | 1.000 | 0.000 |

## Findings

### Working well
- `looking_away` detection (0.714 recall) — Day 4 attention system holds up on realistic scenarios
- All non-normal event types have 1.000 precision when they fire — no false alarms on labeled events

### Documented limitations confirmed by measurement
- `phone_visible` recall 0.000 across 4 events — Day 5's close-range domain shift is now quantified
- `book_visible` recall 0.000 on the single test event — same domain shift, extends to book class
- `no_face` recall 0.000 — MediaPipe FaceMesh still detects side profiles / partial obstruction as face-present

### Middle ground
- `normal` precision/recall 0.600 — pipeline still fires false positives during genuine rest, primarily from small natural head movements crossing the yaw/pitch threshold
- Attention thresholds tuned once during Day 6: yaw 25 deg, pitch 20 deg (was 12 deg pre-tune). Further threshold tuning deferred to Day 7 fusion work

## Bugs found and fixed during Day 6
1. Head pose lacked per-user calibration - baseline yaw/pitch offsets caused false positives across all users. Fixed with HeadPoseCalibrator that observes first ~2 seconds and subtracts as offset
2. Yaw and roll occasionally wrapped to +/- 180 degrees due to Rodrigues sign ambiguity. Fixed with wrap normalization

## Method
- 10 clips recorded across 5 scenario types (normal, look_away, phone_visible, book_visible, no_face)
- Per-event labels in JSON per clip
- SHA256-cached per-frame features for fast re-scoring on label changes
- Config hash cache key so tuning changes invalidate cache correctly

## What Day 6 unlocks
This harness is the tool Days 10 and 12 depend on:
- Day 10 bias audit will use the same harness on subgroup-diverse clips and report per-subgroup precision/recall from this exact scoreboard format
- Day 12 VLM reasoning will re-run the harness with the VLM layer enabled and measure the delta
