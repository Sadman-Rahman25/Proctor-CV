"""Day 3 demo. Extends Day 2 with head pose axes + attention state overlay.

Run: python -m scripts.demo_head_pose
Quit: press q in the video window.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config.loader import load_settings
from detectors.face import KEY_LANDMARKS, FaceDetector
from detectors.head_pose import (
    AttentionTracker,
    HeadPoseEstimator,
    draw_pose_axes,
)

LOG_DIR = Path("data/landmark_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def draw_attention_bar(frame_bgr, tracker_state, x=20, y=100, width=300, height=20):
    """Horizontal bar showing rolling off-screen fraction. Turns red past 50%."""
    fraction = tracker_state["window_offscreen_fraction"]
    # Background bar.
    cv2.rectangle(frame_bgr, (x, y), (x + width, y + height), (60, 60, 60), -1)
    # Filled portion.
    fill_w = int(width * fraction)
    color = (0, 0, 255) if fraction > 0.5 else (0, 200, 255) if fraction > 0.25 else (0, 200, 0)
    cv2.rectangle(frame_bgr, (x, y), (x + fill_w, y + height), color, -1)
    # Border.
    cv2.rectangle(frame_bgr, (x, y), (x + width, y + height), (200, 200, 200), 1)
    # Label.
    cv2.putText(
        frame_bgr, f"off-screen (5s): {fraction*100:4.0f}%",
        (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
    )


def draw_streak_indicator(frame_bgr, tracker_state, x=20, y=145):
    """Show 'looking away for Ns' when in an off-screen streak."""
    streak = tracker_state["current_streak_sec"]
    if tracker_state["offscreen_now"] and streak > 0.3:
        cv2.putText(
            frame_bgr, f"LOOKING AWAY  {streak:4.1f}s",
            (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )


def draw_pose_readout(frame_bgr, pose, x=20, y=180):
    """Print yaw/pitch/roll numerically. Helps calibrate thresholds by eye."""
    if not pose.valid:
        cv2.putText(frame_bgr, "pose: invalid", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        return
    lines = [
        f"yaw   (shake):  {pose.yaw_deg:+6.1f} deg",
        f"pitch (nod):    {pose.pitch_deg:+6.1f} deg",
        f"roll  (tilt):   {pose.roll_deg:+6.1f} deg",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame_bgr, line, (x, y + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def main():
    settings = load_settings()
    face_cfg = settings["face"]
    pipe_cfg = settings["pipeline"]
    hp_cfg = settings["head_pose"]

    cap = cv2.VideoCapture(pipe_cfg["webcam_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, pipe_cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, pipe_cfg["frame_height"])
    if not cap.isOpened():
        print("ERROR: could not open webcam. Check pipeline.webcam_index in settings.yaml.")
        return

    estimator = HeadPoseEstimator()
    tracker = AttentionTracker(
        yaw_threshold_deg=hp_cfg["offscreen_yaw_threshold_deg"],
        pitch_threshold_deg=hp_cfg["offscreen_pitch_threshold_deg"],
        window_seconds=hp_cfg["rolling_window_seconds"],
        assumed_fps=pipe_cfg["target_fps"],
    )

    session_id = time.strftime("%Y%m%d_%H%M%S")
    log_rows: list[dict] = []
    print(f"Starting head pose demo. Session id: {session_id}")
    print("Try: sit still (~0,0,0), shake your head (yaw), nod (pitch), tilt (roll).")

    fps_window = []
    last_t = time.time()

    with FaceDetector(
        max_num_faces=face_cfg["max_num_faces"],
        refine_landmarks=face_cfg["refine_landmarks"],
        min_detection_confidence=face_cfg["min_detection_confidence"],
        min_tracking_confidence=face_cfg["min_tracking_confidence"],
    ) as detector:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                print("Webcam read failed.")
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detection = detector.detect(frame_rgb)
            pose = estimator.estimate(detection)
            now = time.time()
            state = tracker.update(pose, now)

            # Log row.
            row = {
                "session_id": session_id,
                "timestamp": now,
                "no_face": detection.no_face,
                "multiple_faces": detection.multiple_faces,
                "num_faces": detection.num_faces,
                "pose_valid": pose.valid,
                "yaw_deg": pose.yaw_deg if pose.valid else None,
                "pitch_deg": pose.pitch_deg if pose.valid else None,
                "roll_deg": pose.roll_deg if pose.valid else None,
                "offscreen_now": state["offscreen_now"],
                "current_streak_sec": state["current_streak_sec"],
                "window_offscreen_fraction": state["window_offscreen_fraction"],
            }
            for name in KEY_LANDMARKS:
                if name in detection.landmarks:
                    x, y, z = detection.landmarks[name]
                    row[f"{name}_x"] = x
                    row[f"{name}_y"] = y
                    row[f"{name}_z"] = z
                else:
                    row[f"{name}_x"] = None
                    row[f"{name}_y"] = None
                    row[f"{name}_z"] = None
            log_rows.append(row)

            # Overlays.
            if not detection.no_face:
                h, w = frame_bgr.shape[:2]
                # Faint mesh dots (same as Day 2).
                if detection.all_landmarks is not None:
                    for i in range(min(468, detection.all_landmarks.shape[0])):
                        px = int(detection.all_landmarks[i, 0] * w)
                        py = int(detection.all_landmarks[i, 1] * h)
                        cv2.circle(frame_bgr, (px, py), 1, (100, 100, 100), -1)
                # 3D axes at nose.
                draw_pose_axes(frame_bgr, pose)

            # Top-left status.
            status_color = (0, 165, 255) if detection.multiple_faces else (0, 255, 0)
            status = f"faces={detection.num_faces}"
            if detection.no_face:
                status = "NO FACE"
                status_color = (0, 0, 255)
            elif detection.multiple_faces:
                status += "  MULTIPLE"
            cv2.putText(frame_bgr, status, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            # FPS.
            fps_window.append(now - last_t)
            last_t = now
            if len(fps_window) > 30:
                fps_window.pop(0)
            fps = 1.0 / (sum(fps_window) / len(fps_window)) if fps_window else 0.0
            cv2.putText(frame_bgr, f"FPS: {fps:4.1f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            # Attention bar + streak.
            draw_attention_bar(frame_bgr, state)
            draw_streak_indicator(frame_bgr, state)
            draw_pose_readout(frame_bgr, pose)

            cv2.imshow("Proctor-CV | Head pose demo (press q to quit)", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    if log_rows:
        df = pd.DataFrame(log_rows)
        out_path = LOG_DIR / f"headpose_{session_id}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Logged {len(df)} frames to {out_path}")
        valid = df["pose_valid"].sum()
        print(f"Valid pose frames: {int(valid)} / {len(df)}")
        offscreen = df["offscreen_now"].sum()
        print(f"Off-screen frames (single-frame flag): {int(offscreen)}")
        if valid > 0:
            valid_df = df[df["pose_valid"]]
            print(f"Yaw   range: {valid_df['yaw_deg'].min():+6.1f} .. {valid_df['yaw_deg'].max():+6.1f}")
            print(f"Pitch range: {valid_df['pitch_deg'].min():+6.1f} .. {valid_df['pitch_deg'].max():+6.1f}")
            print(f"Roll  range: {valid_df['roll_deg'].min():+6.1f} .. {valid_df['roll_deg'].max():+6.1f}")


if __name__ == "__main__":
    main()
