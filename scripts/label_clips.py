"""Placeholder for the labeling workflow.

Interactive GUI labeling was removed in Day 6 due to Windows OpenCV+terminal
interaction bugs. For now, label clips by editing evals/clips/CLIP_ID.json
directly. See docs/labeling-format.md for the schema.
"""
from __future__ import annotations

import argparse
from pathlib import Path

CLIPS_ROOT = Path("evals/clips")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("clip_id")
    args = p.parse_args()
    meta = CLIPS_ROOT / f"{args.clip_id}.json"
    if not meta.exists():
        print(f"ERROR: {meta} not found. Record the clip first.")
        return
    print(f"Open this file in your editor and fill in the 'events' list:")
    print(f"  {meta}")
    print("See docs/labeling-format.md for the schema.")


if __name__ == "__main__":
    main()
