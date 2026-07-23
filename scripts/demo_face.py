"""Day 2 demo. Live webcam with FaceMesh landmarks + iris overlay + Parquet logging.

Run: python -m scripts.demo_face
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

# Where landmark logs go. Not committed to git (data/ is in .gitignore).
LOG_DIR = Path("data/landmark_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def draw_overlay(frame_bgr, detection):
    """Draw landmarks + iris + status text on the frame in-place."""
    h, w = frame_bgr.shape[:2]

    if detection.no_face:
        cv2.putText(
            frame_bgr, "NO FACE", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
        )
        return

    # Draw all key landmarks as small circles.
    iris_names = {"left_iris_center", "right_iris_center", "left_iris_top",
                  "left_iris_bottom", "right_iris_top", "right_iris_bottom"}
    for name, (x, y, _z) in detection.landmarks.items():
        px, py = int(x * w), int(y * h)
        if name in iris_names:
            # Iris landmarks get a bigger, brighter marker.
            cv2.circle(frame_bgr, (px, py), 3, (0, 255, 255), -1)
        else:
            cv2.circle(frame_bgr, (px, py), 2, (0, 255, 0), -1)

    # Draw full 468-mesh as faint dots so you can visually confirm coverage.
    if detection.all_landmarks is not None:
        for i in range(min(468, detection.all_landmarks.shape[0])):
            x, y = detection.all_landmarks[i, 0], detection.all_landmarks[i, 1]
            cv2.circle(frame_bgr, (int(x * w), int(y * h)), 1, (100, 100, 100), -1)

    # Status text.
    color = (0, 165, 255) if detection.multiple_faces else (0, 255, 0)
    status = f"faces={detection.num_faces}"
    if detection.multiple_faces:
        status += "  MULTIPLE FACES"
    cv2.putText(frame_bgr, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    settings = load_settings()
    face_cfg = settings["face"]
    pipe_cfg = settings["pipeline"]

    cap = cv2.VideoCapture(pipe_cfg["webcam_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, pipe_cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, pipe_cfg["frame_height"])

    if not cap.isOpened():
        print("ERROR: could not open webcam. Check pipeline.webcam_index in settings.yaml.")
        return

    # Log buffer - flushed to Parquet on quit.
    log_rows: list[dict] = []
    session_id = time.strftime("%Y%m%d_%H%M%S")

    print("Starting FaceMesh demo. Press q in the video window to quit.")
    print(f"Session id: {session_id}")

    # FPS tracking.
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

            # MediaPipe wants RGB.
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            detection = detector.detect(frame_rgb)

            # Build a flat row for logging. Only key landmarks + flags, per Day 2 decision.
            row = {
                "session_id": session_id,
                "timestamp": time.time(),
                "no_face": detection.no_face,
                "multiple_faces": detection.multiple_faces,
                "num_faces": detection.num_faces,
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

            # Overlay + display.
            draw_overlay(frame_bgr, detection)

            # FPS counter (rolling 30-frame average).
            now = time.time()
            fps_window.append(now - last_t)
            last_t = now
            if len(fps_window) > 30:
                fps_window.pop(0)
            fps = 1.0 / (sum(fps_window) / len(fps_window)) if fps_window else 0.0
            cv2.putText(frame_bgr, f"FPS: {fps:4.1f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Proctor-CV | FaceMesh demo (press q to quit)", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    # Flush log.
    if log_rows:
        df = pd.DataFrame(log_rows)
        out_path = LOG_DIR / f"face_{session_id}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Logged {len(df)} frames to {out_path}")
        print(f"Frames with no face: {int(df['no_face'].sum())}")
        print(f"Frames with multiple faces: {int(df['multiple_faces'].sum())}")
        if not df.empty:
            iris_hits = df["left_iris_center_x"].notna().sum()
            print(f"Frames with iris landmarks detected: {iris_hits} "
                  f"(critical for Day 4 gaze — should be high)")
    else:
        print("No frames logged.")


if __name__ == "__main__":
    main()
