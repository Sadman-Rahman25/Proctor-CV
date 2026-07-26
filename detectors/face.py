"""FaceMesh wrapper. Downstream modules call FaceDetector.detect(frame), not raw MediaPipe."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import mediapipe as mp
import numpy as np


# Key landmark indices for the proctoring pipeline.
# Full FaceMesh has 468 mesh landmarks + 10 iris landmarks (indices 468-477 when
# refine_landmarks=True). We only log the ones downstream stages actually use.
KEY_LANDMARKS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "right_eye_outer": 263,
    "right_eye_inner": 362,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
    "forehead": 10,
    "left_eye_top": 159,
    "left_eye_bottom": 145,
    "right_eye_top": 386,
    "right_eye_bottom": 374,
    # Iris centers (require refine_landmarks=True at FaceMesh init)
    "left_iris_center": 468,
    "right_iris_center": 473,
    # Iris edges for gaze vector calculation on Day 4
    "left_iris_top": 470,
    "left_iris_bottom": 472,
    "right_iris_top": 475,
    "right_iris_bottom": 477,
}


@dataclass
class FaceDetection:
    """One frame worth of face detection output."""
    no_face: bool
    multiple_faces: bool
    num_faces: int
    # Key landmarks as {name: (x, y, z)} in normalized [0, 1] image coords.
    # Empty dict when no_face is True.
    landmarks: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Full 478-landmark array kept in memory for the current frame only (not logged).
    # None when no_face. Downstream head-pose module uses this directly.
    all_landmarks: Optional[np.ndarray] = None
    # Frame dimensions carried through so downstream can un-normalize.
    frame_width: int = 0
    frame_height: int = 0


class FaceDetector:
    """Encapsulates MediaPipe FaceMesh. Reusable across the demo script and the pipeline."""

    def __init__(
        self,
        max_num_faces: int = 2,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._refine_landmarks = refine_landmarks

    def detect(self, frame_rgb: np.ndarray) -> FaceDetection:
        """Run FaceMesh on an RGB frame. Input must be RGB, not BGR."""
        h, w = frame_rgb.shape[:2]
        results = self._face_mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return FaceDetection(
                no_face=True,
                multiple_faces=False,
                num_faces=0,
                landmarks={},
                all_landmarks=None,
                frame_width=w,
                frame_height=h,
            )

        num_faces = len(results.multi_face_landmarks)
        # For proctoring we care about the primary (closest / most confident) face.
        # MediaPipe returns them in detection order which correlates with confidence.
        primary = results.multi_face_landmarks[0]

        # Convert protobuf landmarks -> numpy (N, 3) array in normalized coords.
        all_lm = np.array(
            [[lm.x, lm.y, lm.z] for lm in primary.landmark],
            dtype=np.float32,
        )

        # Extract keyed subset.
        key_lm = {}
        max_valid_idx = all_lm.shape[0] - 1
        for name, idx in KEY_LANDMARKS.items():
            if idx > max_valid_idx:
                # Iris landmarks (468-477) only present when refine_landmarks=True.
                # If someone constructs with refine_landmarks=False, silently skip.
                continue
            key_lm[name] = (float(all_lm[idx, 0]), float(all_lm[idx, 1]), float(all_lm[idx, 2]))

        return FaceDetection(
            no_face=False,
            multiple_faces=num_faces > 1,
            num_faces=num_faces,
            landmarks=key_lm,
            all_landmarks=all_lm,
            frame_width=w,
            frame_height=h,
        )

    def close(self):
        self._face_mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
