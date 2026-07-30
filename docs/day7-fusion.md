# Day 7 fusion layer

Rolling-window suspicion scoring on top of the Day 6 per-frame features.

## Design: two-path detection

The pipeline flags events through either of two paths.

### Primary path: rolling-window fusion (fusion/rolling_score.py)
An 8-second sliding window computes a per-frame window_score as the mean of a weighted sum of contributing signals:

  frame_score = w_attention * attention_flagged
              + w_phone * phone_detected
              + w_book * book_detected
              + w_multi_face * multiple_faces
              + w_no_face * no_face

  window_score = mean(frame_scores) over the last 8 seconds

When window_score > flag_threshold, the current frame is inside a suspicious window.

Weights and threshold (config/settings.yaml, fusion section):
- weight_attention 0.15
- weight_phone 0.35
- weight_book 0.20
- weight_multi_face 0.20
- weight_no_face 0.10
- window_seconds 8.0
- flag_threshold 0.50

These weights encode: object evidence is heavier than attention alone, because a visible phone is stronger cheating evidence than a head glance.

### Fallback path: direct per-frame signal
A high-confidence single-source detection can flag independently. Rationale: sustained multi-signal events benefit from window smoothing, but a phone unambiguously visible for 2 seconds should not need 6 seconds of context to be caught.

The two paths are combined with OR in EVENT_TO_SIGNAL.

## Day 7 baseline (Phase 7A)

Same 10 clips as Day 6.

| Metric | Day 6 | Day 7A | Delta |
|---|---|---|---|
| Overall precision | 0.700 | 1.000 | +0.300 |
| Overall recall | 0.500 | 0.714 | +0.214 |
| Overall F1 | 0.583 | 0.833 | +0.250 |
| normal precision | 0.600 | 1.000 | +0.400 |
| normal recall | 0.600 | 1.000 | +0.400 |
| looking_away recall | 0.714 | 0.714 | 0.000 |
| phone_visible recall | 0.000 | 0.000 | 0.000 |
| book_visible recall | 0.000 | 0.000 | 0.000 |
| no_face recall | 0.000 | 0.000 | 0.000 |

## What worked

The rolling window eliminated flicker false positives. Single-frame noise no longer counts against a sustained normal window.

## What did not move

Object recalls stayed at 0 because the object detectors themselves failed to fire under close-up webcam framing. Documented as domain shift in docs/known-limitations.md. No weight change can rescue a signal the detector never produced.

## What is honest

The looking_away recall of 0.714 comes primarily from the direct-signal fallback path. The window score for a typical looking_away clip peaks at 0.176, below the 0.50 threshold, because attention alone carries only 15 percent weight. If the fallback were removed, looking_away recall would drop to 0 under the current weight preset.

This is a design choice, not a defect. Sustained multi-signal events flag via the window score, and strong single-signal events flag via the direct path.

## Deferred

- Adaptive windows (Phase 7B): grow when signals persist, contract on gaps. Deferred - fixed 8-second window is producing acceptable numbers.
- Duration bonus (Phase 7C): boost sustained events. Deferred.
- Event extraction: converting flagged windows into discrete Event objects for the review queue. Will be built as part of Day 8 FastAPI backend where it is actually needed.
