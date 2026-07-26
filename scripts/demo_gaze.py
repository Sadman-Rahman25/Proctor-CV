"""Day 4 demo. Head pose + iris gaze + combined attention.

Run: python -m scripts.demo_gaze
Quit: press q in the video window.
"""
from __future__ import annotations

import time
from pathlib import Path
from collections import deque

import cv2
import pandas as pd

from config.loader import load_settings
from detectors.face import KEY_LANDMARKS, FaceDetector
from detectors.head_pose import HeadPoseEstimator, draw_pose_axes
from detectors.gaze import (
    AttentionFuser,
    GazeEstimator,
    draw_gaze_overlay,
)

LOG_DIR = Path("data/landmark_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def draw_attention_bar(frame_bgr, score, flagged, x=20, y=100, width=300, height=20):
    """Combined attention bar. Colored by score, thick border if flagged."""
    cv2.rectangle(frame_bgr, (x, y), (x + width, y + height), (60, 60, 60), -1)
    fill_w = int(width * score)
    color = (0, 0, 255) if score > 0.66 else (0, 200, 255) if score > 0.33 else (0, 200, 0)
    cv2.rectangle(frame_bgr, (x, y), (x + fill_w, y + height), color, -1)
    border_col = (0, 0, 255) if flagged else (200, 200, 200)
    border_thick = 3 if flagged else 1
    cv2.rectangle(frame_bgr, (x, y), (x + width, y + height), border_col, border_thick)
    label = f"attention: {score*100:4.0f}%"
    if flagged:
        label += "  FLAGGED"
    cv2.putText(frame_bgr, label, (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)


def draw_streak(frame_bgr, streak_sec, x=20, y=145):
    if streak_sec > 0.3:
        cv2.putText(frame_bgr, f"OFF-SCREEN  {streak_sec:4.1f}s",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def draw_readout(frame_bgr, pose, gaze, attn, x=20, y=180):
    lines = []
    if pose.valid:
        lines.append(f"head  yaw {pose.yaw_deg:+5.1f}  pitch {pose.pitch_deg:+5.1f}  roll {pose.roll_deg:+5.1f}")
    else:
        lines.append("head  invalid")
    if gaze.valid:
        lines.append(f"gaze  h {gaze.h_disp:+.2f}  v {gaze.v_disp:+.2f}")
    else:
        lines.append("gaze  invalid")
    lines.append(f"attn  head={attn.head_contribution:.0f}  gaze={attn.gaze_contribution:.0f}  "
                 f"or={int(attn.or_flag)}  score={attn.weighted_score:.2f}")
    for i, line in enumerate(lines):
        cv2.putText(frame_bgr, line, (x, y + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    settings = load_settings()
    face_cfg = settings["face"]
    pipe_cfg = settings["pipeline"]
    hp_cfg = settings["head_pose"]
    gaze_cfg = settings["gaze"]
    attn_cfg = settings["attention"]

    cap = cv2.VideoCapture(pipe_cfg["webcam_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, pipe_cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, pipe_cfg["frame_height"])
    if not cap.isOpened():
        print("ERROR: could not open webcam.")
        return

    head_estimator = HeadPoseEstimator()
    gaze_estimator = GazeEstimator(
        h_threshold=gaze_cfg["offscreen_h_threshold"],
        v_threshold=gaze_cfg["offscreen_v_threshold"],
    )
    fuser = AttentionFuser(
        head_weight=attn_cfg["head_weight"],
        gaze_weight=attn_cfg["gaze_weight"],
        flag_threshold=attn_cfg["flag_threshold"],
    )

    # Track continuous streak on the fused signal.
    streak_start_ts = None

    session_id = time.strftime("%Y%m%d_%H%M%S")
    log_rows: list[dict] = []
    print(f"Starting gaze demo. Session id: {session_id}")
    print("Try 4 tests:")
    print("  1. Look straight at camera")
    print("  2. Turn head fully aside (head-only signal)")
    print("  3. Keep head still, look sideways/down with EYES ONLY (gaze-only signal)")
    print("  4. Do the 'side glance at phone' motion (this is the whole point)")

    fps_window = deque(maxlen=30)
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
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detection = detector.detect(frame_rgb)
            pose = head_estimator.estimate(detection)
            gaze = gaze_estimator.estimate(detection)

            # Per-frame head-offscreen from thresholds in settings (mirroring Day 3).
            head_offscreen = (
                pose.valid
                and (abs(pose.yaw_deg) > hp_cfg["offscreen_yaw_threshold_deg"]
                     or abs(pose.pitch_deg) > hp_cfg["offscreen_pitch_threshold_deg"])
            )
            attn = fuser.fuse(
                head_offscreen=head_offscreen,
                gaze_offscreen=gaze.offscreen_now,
                head_valid=pose.valid,
                gaze_valid=gaze.valid,
            )

            now = time.time()
            if attn.flagged:
                if streak_start_ts is None:
                    streak_start_ts = now
                streak_sec = now - streak_start_ts
            else:
                streak_start_ts = None
                streak_sec = 0.0

            # Log row.
            row = {
                "session_id": session_id,
                "timestamp": now,
                "no_face": detection.no_face,
                "num_faces": detection.num_faces,
                "pose_valid": pose.valid,
                "yaw_deg": pose.yaw_deg if pose.valid else None,
                "pitch_deg": pose.pitch_deg if pose.valid else None,
                "roll_deg": pose.roll_deg if pose.valid else None,
                "head_offscreen": head_offscreen,
                "gaze_valid": gaze.valid,
                "gaze_h_disp": gaze.h_disp if gaze.valid else None,
                "gaze_v_disp": gaze.v_disp if gaze.valid else None,
                "gaze_offscreen": gaze.offscreen_now if gaze.valid else None,
                "attn_or_flag": attn.or_flag,
                "attn_weighted_score": attn.weighted_score,
                "attn_flagged": attn.flagged,
                "attn_streak_sec": streak_sec,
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
                if detection.all_landmarks is not None:
                    for i in range(min(468, detection.all_landmarks.shape[0])):
                        px = int(detection.all_landmarks[i, 0] * w)
                        py = int(detection.all_landmarks[i, 1] * h)
                        cv2.circle(frame_bgr, (px, py), 1, (80, 80, 80), -1)
                draw_pose_axes(frame_bgr, pose)
                draw_gaze_overlay(frame_bgr, gaze, pose)

            # Status text.
            status_color = (0, 165, 255) if detection.multiple_faces else (0, 255, 0)
            status = f"faces={detection.num_faces}"
            if detection.no_face:
                status = "NO FACE"
                status_color = (0, 0, 255)
            elif detection.multiple_faces:
                status += "  MULTIPLE"
            cv2.putText(frame_bgr, status, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            fps_window.append(now - last_t)
            last_t = now
            fps = 1.0 / (sum(fps_window) / len(fps_window)) if fps_window else 0.0
            cv2.putText(frame_bgr, f"FPS: {fps:4.1f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            draw_attention_bar(frame_bgr, attn.weighted_score, attn.flagged)
            draw_streak(frame_bgr, streak_sec)
            draw_readout(frame_bgr, pose, gaze, attn)

            cv2.imshow("Proctor-CV | Gaze + attention (press q to quit)", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    if log_rows:
        df = pd.DataFrame(log_rows)
        out_path = LOG_DIR / f"gaze_{session_id}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Logged {len(df)} frames to {out_path}")
        valid_gaze = int(df["gaze_valid"].sum())
        print(f"Valid gaze frames: {valid_gaze} / {len(df)}")
        print(f"Head-offscreen frames: {int(df['head_offscreen'].sum())}")
        print(f"Gaze-offscreen frames: {int(df['gaze_offscreen'].fillna(False).sum())}")
        print(f"Combined flagged frames: {int(df['attn_flagged'].sum())}")
        if valid_gaze > 0:
            valid_df = df[df["gaze_valid"]]
            print(f"Gaze h range: {valid_df['gaze_h_disp'].min():+.2f} .. {valid_df['gaze_h_disp'].max():+.2f}")
            print(f"Gaze v range: {valid_df['gaze_v_disp'].min():+.2f} .. {valid_df['gaze_v_disp'].max():+.2f}")


if __name__ == "__main__":
    main()
