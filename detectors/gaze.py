"""Iris-based gaze estimation + combined attention (head + gaze) fusion.

Approach: measure normalized iris displacement within each eye box.
Not full 3D gaze vector estimation - that needs a learned model (L2CS-Net etc).
Normalized displacement is honest, fast, and sufficient for the "eyes are looking
away from the screen" flag we need for proctoring.

Sign convention (image space, no mirror):
  h_disp > 0: iris shifted to viewer's right of eye center (student's left)
  v_disp > 0: iris shifted downward
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from detectors.face import FaceDetection
from detectors.head_pose import HeadPose


@dataclass
class GazeState:
    valid: bool
    h_disp: float = 0.0       # horizontal iris displacement, normalized to [-1, 1]-ish
    v_disp: float = 0.0       # vertical iris displacement, normalized to [-1, 1]-ish
    offscreen_now: bool = False
    # Pixel positions used for drawing the arrow / iris circles in the demo.
    left_iris_px: Optional[tuple[int, int]] = None
    right_iris_px: Optional[tuple[int, int]] = None


@dataclass
class AttentionState:
    """Combined head + gaze attention signal.

    Both `or_flag` and `weighted_score` are exposed because Day 7 fusion needs
    the continuous score, but the per-frame demo + Parquet log wants the boolean.
    """
    or_flag: bool             # true if EITHER head OR gaze says off-screen
    weighted_score: float     # in [0, 1]; higher = more attention off-screen
    flagged: bool             # weighted_score > threshold
    head_contribution: float  # 0 or 1
    gaze_contribution: float  # 0 or 1


class GazeEstimator:
    """Compute normalized iris displacement per eye, average both eyes."""

    def __init__(
        self,
        h_threshold: float = 0.35,
        v_threshold: float = 0.30,
    ):
        self.h_threshold = h_threshold
        self.v_threshold = v_threshold

    @staticmethod
    def _single_eye_disp(
        iris_xy: tuple[float, float],
        outer_xy: tuple[float, float],
        inner_xy: tuple[float, float],
        top_xy: tuple[float, float],
        bottom_xy: tuple[float, float],
    ) -> tuple[float, float]:
        """Normalized (h, v) displacement of iris within eye box. Range roughly [-1, 1]."""
        eye_center_x = (outer_xy[0] + inner_xy[0]) / 2.0
        eye_center_y = (top_xy[1] + bottom_xy[1]) / 2.0
        half_w = max(abs(outer_xy[0] - inner_xy[0]) / 2.0, 1e-6)
        half_h = max(abs(top_xy[1] - bottom_xy[1]) / 2.0, 1e-6)
        h_disp = (iris_xy[0] - eye_center_x) / half_w
        v_disp = (iris_xy[1] - eye_center_y) / half_h
        return h_disp, v_disp

    def estimate(self, detection: FaceDetection) -> GazeState:
        if detection.no_face:
            return GazeState(valid=False)

        required = [
            "left_iris_center", "left_eye_outer", "left_eye_inner",
            "left_eye_top", "left_eye_bottom",
            "right_iris_center", "right_eye_outer", "right_eye_inner",
            "right_eye_top", "right_eye_bottom",
        ]
        for name in required:
            if name not in detection.landmarks:
                return GazeState(valid=False)

        lm = {k: (detection.landmarks[k][0], detection.landmarks[k][1])
              for k in required}

        lh, lv = self._single_eye_disp(
            lm["left_iris_center"],
            lm["left_eye_outer"], lm["left_eye_inner"],
            lm["left_eye_top"], lm["left_eye_bottom"],
        )
        rh, rv = self._single_eye_disp(
            lm["right_iris_center"],
            lm["right_eye_outer"], lm["right_eye_inner"],
            lm["right_eye_top"], lm["right_eye_bottom"],
        )

        # Average both eyes - more robust than either alone. Sign convention
        # in image coords is consistent between eyes (iris moves same direction
        # relative to eye center when both eyes look the same way).
        h_disp = (lh + rh) / 2.0
        v_disp = (lv + rv) / 2.0

        offscreen = (abs(h_disp) > self.h_threshold
                     or abs(v_disp) > self.v_threshold)

        w, h = detection.frame_width, detection.frame_height
        left_iris_px = (
            int(lm["left_iris_center"][0] * w),
            int(lm["left_iris_center"][1] * h),
        )
        right_iris_px = (
            int(lm["right_iris_center"][0] * w),
            int(lm["right_iris_center"][1] * h),
        )

        return GazeState(
            valid=True,
            h_disp=float(h_disp),
            v_disp=float(v_disp),
            offscreen_now=bool(offscreen),
            left_iris_px=left_iris_px,
            right_iris_px=right_iris_px,
        )


class AttentionFuser:
    """Per-frame combination of head pose + gaze into a single attention signal.

    This is NOT the rolling-window fusion from Day 7. This is just the per-frame
    merge of two component signals into one number the rolling window can consume.
    """

    def __init__(
        self,
        head_weight: float = 0.5,
        gaze_weight: float = 0.5,
        flag_threshold: float = 0.5,
    ):
        total = head_weight + gaze_weight
        if total <= 0:
            raise ValueError("head_weight + gaze_weight must be > 0")
        self.head_weight = head_weight / total
        self.gaze_weight = gaze_weight / total
        self.flag_threshold = flag_threshold

    def fuse(
        self,
        head_offscreen: bool,
        gaze_offscreen: bool,
        head_valid: bool = True,
        gaze_valid: bool = True,
    ) -> AttentionState:
        # If a signal is invalid (no face, missing landmarks), it contributes 0.
        # This is safer than treating it as off-screen and firing false positives.
        head_c = 1.0 if (head_valid and head_offscreen) else 0.0
        gaze_c = 1.0 if (gaze_valid and gaze_offscreen) else 0.0

        weighted = self.head_weight * head_c + self.gaze_weight * gaze_c
        or_flag = bool(head_c > 0 or gaze_c > 0)
        flagged = bool(weighted > self.flag_threshold)

        return AttentionState(
            or_flag=or_flag,
            weighted_score=float(weighted),
            flagged=flagged,
            head_contribution=float(head_c),
            gaze_contribution=float(gaze_c),
        )


def draw_gaze_overlay(
    frame_bgr,
    gaze: GazeState,
    head_pose: Optional[HeadPose] = None,
    arrow_scale: float = 60.0,
) -> None:
    """Draw iris circles (color-coded) + gaze arrows.

    Circle color:
      green - gaze on-screen
      red   - gaze off-screen
    Arrow: from iris center, pointing in direction of gaze displacement.
    """
    if not gaze.valid or gaze.left_iris_px is None or gaze.right_iris_px is None:
        return

    color = (0, 0, 255) if gaze.offscreen_now else (0, 255, 0)
    for iris_px in (gaze.left_iris_px, gaze.right_iris_px):
        cv2.circle(frame_bgr, iris_px, 8, color, 2)
        # Arrow: displacement scaled up for visibility.
        end_x = int(iris_px[0] - gaze.h_disp * arrow_scale)
        end_y = int(iris_px[1] - gaze.v_disp * arrow_scale)
        cv2.arrowedLine(frame_bgr, iris_px, (end_x, end_y),
                        color, 2, tipLength=0.35)
