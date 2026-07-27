"""Head pose estimation via OpenCV solvePnP + per-user calibration.

Sign convention (all in degrees):
  yaw   > 0: face turned to student's right
  pitch > 0: face tilted down
  roll  > 0: right ear approaching right shoulder

Rodrigues wrap-around normalization applied so values stay in [-90, +90].

Calibration:
  HeadPoseCalibrator accumulates the first N valid poses (typically ~30 frames = 2s),
  computes their median (robust to a stray wrap-around), and subtracts that as an
  offset from every subsequent pose. After calibration, "looking at camera" reads
  as ~(0, 0, 0) regardless of physical webcam angle.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Optional

import cv2
import numpy as np

from detectors.face import FaceDetection


_MODEL_POINTS_3D = np.array([
    (   0.0,    0.0,    0.0),
    (   0.0, -330.0,  -65.0),
    (-225.0,  170.0, -135.0),
    ( 225.0,  170.0, -135.0),
    (-150.0, -150.0, -125.0),
    ( 150.0, -150.0, -125.0),
], dtype=np.float64)

_KEY_2D_ORDER = [
    "nose_tip",
    "chin",
    "left_eye_outer",
    "right_eye_outer",
    "left_mouth_corner",
    "right_mouth_corner",
]


def _wrap_deg(angle: float) -> float:
    """Bring any rotation angle into the [-90, +90] range using 180-degree wrap."""
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    return angle


@dataclass
class HeadPose:
    valid: bool
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    camera_matrix: Optional[np.ndarray] = None
    # Marks whether this pose has been calibrated against a resting baseline
    calibrated: bool = False


class HeadPoseEstimator:
    def __init__(self):
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        self._last_frame_shape: Optional[tuple[int, int]] = None

    def _build_camera_matrix(self, w: int, h: int) -> np.ndarray:
        focal_length = float(w)
        center = (w / 2.0, h / 2.0)
        return np.array([
            [focal_length, 0.0,          center[0]],
            [0.0,          focal_length, center[1]],
            [0.0,          0.0,          1.0],
        ], dtype=np.float64)

    def estimate(self, detection: FaceDetection) -> HeadPose:
        if detection.no_face:
            return HeadPose(valid=False)

        w, h = detection.frame_width, detection.frame_height
        if self._last_frame_shape != (w, h):
            self._camera_matrix = self._build_camera_matrix(w, h)
            self._last_frame_shape = (w, h)

        try:
            image_points = np.array([
                (
                    detection.landmarks[name][0] * w,
                    detection.landmarks[name][1] * h,
                )
                for name in _KEY_2D_ORDER
            ], dtype=np.float64)
        except KeyError:
            return HeadPose(valid=False)

        ok, rvec, tvec = cv2.solvePnP(
            _MODEL_POINTS_3D,
            image_points,
            self._camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return HeadPose(valid=False)

        rmat, _ = cv2.Rodrigues(rvec)
        sy = float(np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2))
        singular = sy < 1e-6
        if not singular:
            pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
            yaw   = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
            roll  = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
        else:
            pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
            yaw   = 0.0
            roll  = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))

        # Wrap all three axes: solvePnP occasionally returns ~180 due to
        # rotation-matrix sign ambiguity. Fold back into [-90, +90].
        pitch = _wrap_deg(pitch)
        yaw   = _wrap_deg(yaw)
        roll  = _wrap_deg(roll)

        return HeadPose(
            valid=True,
            yaw_deg=float(yaw),
            pitch_deg=float(pitch),
            roll_deg=float(roll),
            rvec=rvec,
            tvec=tvec,
            camera_matrix=self._camera_matrix,
        )


class HeadPoseCalibrator:
    """Per-user resting-pose calibration.

    Feed each frame's HeadPose into `observe()`. Once `n_samples` valid poses
    have been collected, calibration is considered complete. Then call `apply()`
    on subsequent poses to get calibrated (offset-subtracted) values.

    Uses median rather than mean so a single wrap-around outlier does not
    poison the baseline.
    """

    def __init__(self, n_samples: int = 30):
        self.n_samples = n_samples
        self._yaws: list[float] = []
        self._pitches: list[float] = []
        self._rolls: list[float] = []
        self.baseline_yaw: float = 0.0
        self.baseline_pitch: float = 0.0
        self.baseline_roll: float = 0.0
        self._calibrated: bool = False

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def progress(self) -> float:
        if self._calibrated:
            return 1.0
        return min(1.0, len(self._yaws) / self.n_samples)

    def observe(self, pose: HeadPose) -> None:
        """Feed one raw pose into the calibration accumulator."""
        if self._calibrated or not pose.valid:
            return
        self._yaws.append(pose.yaw_deg)
        self._pitches.append(pose.pitch_deg)
        self._rolls.append(pose.roll_deg)
        if len(self._yaws) >= self.n_samples:
            self.baseline_yaw = median(self._yaws)
            self.baseline_pitch = median(self._pitches)
            self.baseline_roll = median(self._rolls)
            self._calibrated = True

    def apply(self, pose: HeadPose) -> HeadPose:
        """Return a new HeadPose with baseline offsets subtracted."""
        if not pose.valid:
            return pose
        if not self._calibrated:
            # Return pose as-is but mark it uncalibrated so downstream can decide
            return replace(pose, calibrated=False)
        return replace(
            pose,
            yaw_deg=_wrap_deg(pose.yaw_deg - self.baseline_yaw),
            pitch_deg=_wrap_deg(pose.pitch_deg - self.baseline_pitch),
            roll_deg=_wrap_deg(pose.roll_deg - self.baseline_roll),
            calibrated=True,
        )

    def summary(self) -> dict:
        return {
            "calibrated": self._calibrated,
            "n_samples_collected": len(self._yaws),
            "n_samples_target": self.n_samples,
            "baseline_yaw": self.baseline_yaw,
            "baseline_pitch": self.baseline_pitch,
            "baseline_roll": self.baseline_roll,
        }


class AttentionTracker:
    """Rolling-window off-screen attention detection.

    Reads CALIBRATED pose values. Thresholds are relative to at-rest, not absolute.
    """

    def __init__(
        self,
        yaw_threshold_deg: float = 25.0,
        pitch_threshold_deg: float = 20.0,
        window_seconds: float = 5.0,
        assumed_fps: float = 15.0,
    ):
        self.yaw_threshold = yaw_threshold_deg
        self.pitch_threshold = pitch_threshold_deg
        self.window_seconds = window_seconds
        maxlen = max(int(window_seconds * assumed_fps), 5)
        self._offscreen_flags: deque[bool] = deque(maxlen=maxlen)
        self._offscreen_start_ts: Optional[float] = None

    def update(self, pose: HeadPose, timestamp: float) -> dict:
        if not pose.valid:
            offscreen_now = False
        else:
            offscreen_now = (
                abs(pose.yaw_deg) > self.yaw_threshold
                or abs(pose.pitch_deg) > self.pitch_threshold
            )
        self._offscreen_flags.append(offscreen_now)

        if offscreen_now:
            if self._offscreen_start_ts is None:
                self._offscreen_start_ts = timestamp
            current_streak_sec = timestamp - self._offscreen_start_ts
        else:
            self._offscreen_start_ts = None
            current_streak_sec = 0.0

        if self._offscreen_flags:
            window_offscreen_fraction = sum(self._offscreen_flags) / len(self._offscreen_flags)
        else:
            window_offscreen_fraction = 0.0

        return {
            "offscreen_now": bool(offscreen_now),
            "current_streak_sec": float(current_streak_sec),
            "window_offscreen_fraction": float(window_offscreen_fraction),
        }


def draw_pose_axes(frame_bgr, pose: HeadPose, axis_length: float = 100.0) -> None:
    if not pose.valid or pose.rvec is None or pose.tvec is None or pose.camera_matrix is None:
        return
    axis_points = np.array([
        (0.0, 0.0, 0.0),
        (axis_length, 0.0, 0.0),
        (0.0, axis_length, 0.0),
        (0.0, 0.0, axis_length),
    ], dtype=np.float64)
    projected, _ = cv2.projectPoints(
        axis_points, pose.rvec, pose.tvec,
        pose.camera_matrix, np.zeros((4, 1)),
    )
    origin = tuple(projected[0].ravel().astype(int))
    x_end  = tuple(projected[1].ravel().astype(int))
    y_end  = tuple(projected[2].ravel().astype(int))
    z_end  = tuple(projected[3].ravel().astype(int))
    cv2.line(frame_bgr, origin, x_end, (0,   0,   255), 3)
    cv2.line(frame_bgr, origin, y_end, (0,   255, 0),   3)
    cv2.line(frame_bgr, origin, z_end, (255, 0,   0),   3)
