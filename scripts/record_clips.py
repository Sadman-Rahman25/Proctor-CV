"""Record a labeled test clip from webcam.

Usage:
  python -m scripts.record_clips CLIP_ID [--duration 20] [--scenario "phone glances"]

Creates:
  evals/clips/CLIP_ID.mp4         (video file)
  evals/clips/CLIP_ID.json        (Clip metadata with empty events list; you label after)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from config.loader import load_settings
from evals.schema import Clip

CLIPS_ROOT = Path("evals/clips")


def record(clip_id: str, duration_sec: int, scenario: str) -> None:
    settings = load_settings()
    pipe_cfg = settings["pipeline"]

    CLIPS_ROOT.mkdir(parents=True, exist_ok=True)
    video_path = CLIPS_ROOT / f"{clip_id}.mp4"
    meta_path  = CLIPS_ROOT / f"{clip_id}.json"

    if video_path.exists():
        overwrite = input(f"{video_path} exists. Overwrite? [y/N] ").strip().lower()
        if overwrite != "y":
            print("aborted")
            return

    cap = cv2.VideoCapture(pipe_cfg["webcam_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, pipe_cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, pipe_cfg["frame_height"])
    if not cap.isOpened():
        print("ERROR: could not open webcam")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = pipe_cfg["target_fps"]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))

    print(f"Recording {clip_id} for {duration_sec}s at {fps} fps (window shown, press q to stop early)")
    print(f"Scenario: {scenario}")
    print(f"Countdown...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)
    print("RECORDING")

    t0 = time.time()
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        n += 1

        elapsed = time.time() - t0
        remaining = max(0, duration_sec - elapsed)
        overlay = frame.copy()
        cv2.putText(overlay, f"REC {clip_id}  {remaining:4.1f}s remaining  {n} frames",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.circle(overlay, (w - 40, 40), 12, (0, 0, 255), -1)
        cv2.imshow(f"Recording {clip_id} (q to stop)", overlay)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if elapsed >= duration_sec:
            break

    duration = time.time() - t0
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    clip = Clip(
        clip_id=clip_id,
        video_path=video_path,
        duration_sec=float(duration),
        fps=float(fps),
        frame_width=w,
        frame_height=h,
        events=[],   # empty, you fill via label_clips.py
        scenario_notes=scenario,
    )
    clip.save(meta_path)

    print(f"\nSaved {n} frames ({duration:.1f}s) to {video_path}")
    print(f"Metadata saved to {meta_path}")
    print(f"Next: python -m scripts.label_clips {clip_id}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("clip_id")
    p.add_argument("--duration", type=int, default=20)
    p.add_argument("--scenario", type=str, default="unspecified")
    args = p.parse_args()
    record(args.clip_id, args.duration, args.scenario)


if __name__ == "__main__":
    main()
