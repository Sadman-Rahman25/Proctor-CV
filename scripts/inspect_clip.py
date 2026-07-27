"""Inspect a specific clip's cached frame features for debugging.

Usage:
  python -m scripts.inspect_clip smoke_test_01 --start 1 --end 4
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from evals.schema import Clip


CACHE_ROOT = Path("evals/cache")
CLIPS_ROOT = Path("evals/clips")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("clip_id")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=999.0)
    args = p.parse_args()

    # Find the most recent parquet for this clip
    matches = sorted(CACHE_ROOT.glob(f"{args.clip_id}_*.parquet"))
    if not matches:
        print(f"No cached parquet for {args.clip_id}")
        return
    parquet_path = matches[-1]
    print(f"Reading {parquet_path}\n")
    df = pd.read_parquet(parquet_path)

    window = df[(df["timestamp_sec"] >= args.start) & (df["timestamp_sec"] < args.end)]
    if window.empty:
        print("No frames in that window")
        return

    print(f"Frames in window [{args.start:.1f}s - {args.end:.1f}s]: {len(window)}")
    print(f"  no_face:           {int(window['no_face'].sum())}")
    print(f"  multiple_faces:    {int(window['multiple_faces'].sum())}")
    print(f"  head_offscreen:    {int(window['head_offscreen'].sum())}")
    print(f"  gaze_offscreen:    {int(window['gaze_offscreen'].fillna(False).sum())}")
    print(f"  attention_flagged: {int(window['attention_flagged'].sum())}")
    print(f"  phone_detected:    {int(window['phone_detected'].sum())}")
    print(f"  book_detected:     {int(window['book_detected'].sum())}")
    print(f"  person_count > 1:  {int((window['person_count'] > 1).sum())}")
    print(f"  smartwatch:        {int(window['smartwatch_detected'].sum())}")
    print(f"  earbud:            {int(window['earbud_detected'].sum())}")
    print(f"  tablet:            {int(window['tablet_detected'].sum())}")
    print(f"  any_flag total:    {int(window['any_flag'].sum())} / {len(window)}")

    # Show the flagged frames
    flagged = window[window["any_flag"]]
    if not flagged.empty:
        print(f"\nFlagged frames:")
        cols = ["timestamp_sec", "attention_flagged", "phone_detected", "book_detected",
                "multiple_faces", "smartwatch_detected", "tablet_detected", "person_count"]
        available = [c for c in cols if c in flagged.columns]
        print(flagged[available].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
