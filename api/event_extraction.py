"""Convert per-frame parquet into discrete Event objects.

Detection is two-path (same as fusion/frame_features.EVENT_TO_SIGNAL):
  Primary:  window_flagged from rolling-window scorer
  Fallback: direct per-frame signals (attention_or_flag, phone_detected,
            book_detected, multiple_faces, no_face)

An event is a run of frames where EITHER path fires, with hysteresis to
reject noise (minimum duration, small-gap merging).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


CONTRIBUTION_COLS = [
    ("contrib_attention", "attention"),
    ("contrib_phone", "phone"),
    ("contrib_book", "book"),
    ("contrib_multi_face", "multi_face"),
    ("contrib_no_face", "no_face"),
]

DIRECT_FLAG_COLS = [
    "attention_or_flag",
    "phone_detected",
    "book_detected",
    "multiple_faces",
    "no_face",
]


@dataclass
class ExtractedEvent:
    start_sec: float
    end_sec: float
    duration_sec: float
    peak_score: float
    mean_score: float
    contributing_signals: list[str] = field(default_factory=list)
    detection_path: str = "window"  # window | direct | mixed


def _build_any_flag(df: pd.DataFrame) -> pd.Series:
    n = len(df)
    if n == 0:
        return pd.Series([], dtype=bool)
    combined = pd.Series([False] * n, index=df.index)
    if "window_flagged" in df.columns:
        combined |= df["window_flagged"].fillna(False).astype(bool)
    for col in DIRECT_FLAG_COLS:
        if col in df.columns:
            combined |= df[col].fillna(False).astype(bool)
    return combined


def _classify_detection_path(seg: pd.DataFrame) -> str:
    window_any = False
    direct_any = False
    if "window_flagged" in seg.columns:
        window_any = bool(seg["window_flagged"].fillna(False).any())
    for col in DIRECT_FLAG_COLS:
        if col in seg.columns and seg[col].fillna(False).any():
            direct_any = True
            break
    if window_any and direct_any:
        return "mixed"
    if window_any:
        return "window"
    return "direct"


def extract_events(
    df: pd.DataFrame,
    min_duration_sec: float = 0.5,
    merge_gap_sec: float = 0.3,
    signal_contribution_threshold: float = 0.05,
) -> list[ExtractedEvent]:
    if len(df) == 0:
        return []

    df = df.sort_values("timestamp_sec").reset_index(drop=True)
    flags = _build_any_flag(df).to_numpy()
    if not flags.any():
        return []

    runs: list[tuple[int, int]] = []
    i = 0
    n = len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        start = i
        while i < n and flags[i]:
            i += 1
        end = i - 1
        runs.append((start, end))

    if not runs:
        return []

    merged: list[tuple[int, int]] = [runs[0]]
    for start, end in runs[1:]:
        prev_start, prev_end = merged[-1]
        gap_start_sec = float(df["timestamp_sec"].iat[prev_end])
        gap_end_sec = float(df["timestamp_sec"].iat[start])
        if gap_end_sec - gap_start_sec <= merge_gap_sec:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    events: list[ExtractedEvent] = []
    for start_idx, end_idx in merged:
        seg = df.iloc[start_idx:end_idx + 1]
        start_sec = float(seg["timestamp_sec"].iat[0])
        end_sec = float(seg["timestamp_sec"].iat[-1])
        duration = end_sec - start_sec
        if duration < min_duration_sec:
            continue

        if "window_score" in seg.columns:
            peak_score = float(seg["window_score"].max())
            mean_score = float(seg["window_score"].mean())
        else:
            peak_score = 1.0
            mean_score = 1.0

        contributing: list[str] = []
        for col, name in CONTRIBUTION_COLS:
            if col in seg.columns:
                mean = float(seg[col].mean())
                if mean >= signal_contribution_threshold:
                    contributing.append(name)
        if not contributing:
            for col in DIRECT_FLAG_COLS:
                if col in seg.columns and seg[col].fillna(False).any():
                    name = col.replace("_or_flag", "").replace("_detected", "")
                    contributing.append(name)

        events.append(ExtractedEvent(
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=duration,
            peak_score=peak_score,
            mean_score=mean_score,
            contributing_signals=contributing,
            detection_path=_classify_detection_path(seg),
        ))

    return events
