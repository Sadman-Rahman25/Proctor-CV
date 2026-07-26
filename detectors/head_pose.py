"""Head pose estimation via OpenCV solvePnP.

Face-relative convention:
  yaw   = shaking head left/right    (like saying "no")
  pitch = nodding head up/down       (like saying "yes")
  roll  = tilting head shoulder-ward (like a puppy's confused tilt)

All angles in degrees. Positive/negative sign conventions:
  yaw   > 0: face turned to student's right (viewer's left in mirror-image webcam)
  pitch > 0: face tilted down
  roll  > 0: face tilted so student's right ear approaches right shoulder

`compute_attention_state()` uses configurable thresholds from settings.yaml
to decide if the head pose implies attention is off-screen.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from detectors.face import FaceDetection


# Generic 3D face model coordinates (in mm, arbitrary units).
# These are canonical positions on an average human face, used as the reference
# frame for solvePnP. Origin is at the nose tip. Order MUST match _KEY_2D_ORDER below.
_MODEL_POINTS_3D = np.array([
    (   0.0,    0.0,    0.0),   # nose tip
    (   0.0, -330.0,  -65.0),   # chin
    (-225.0,  170.0, -135.0),   # left eye outer corner
    ( 225.0,  170.0, -135.0),   # right eye outer corner
    (-150.0, -150.0, -125.0),   # left mouth corner
    ( 150.0, -150.0, -125.0),   # right mouth corner
], dtype=np.float64)

# Map to detectors.face.KEY_LANDMARKS names, same order as _MODEL_POINTS_3D.
_KEY_2D_ORDER = [
    "nose_tip",
    "chin",
    "left_eye_outer",
    "right_eye_outer",
    "left_mouth_corner",
    "right_mouth_corner",
]


@dataclass
class HeadPose:
    """One frame worth of head pose output."""
    valid: bool
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    # Rotation and translation vectors, kept for drawing 3D axes on the frame.
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    # The camera matrix used, kept for the same reason.
    camera_matrix: Optional[np.ndarray] = None


class HeadPoseEstimator:
    """Compute head pose from a FaceDetection.

    We build a plausible pinhole camera model from the frame dimensions the first
    time we see them. This is a standard approximation when no real calibration
    exists — accurate enough for proctoring where relative angle changes matter
    more than absolute precision.
    """

    def __init__(self):
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        self._last_frame_shape: Optional[tuple[int, int]] = None

    def _build_camera_matrix(self, w: int, h: int) -> np.ndarray:
        """Approximate a camera matrix from frame dimensions.

        Focal length ~= frame width is a common assumption for uncalibrated webcams
        that works well enough for pose estimation. Principal point = frame center.
        """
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

        # Assemble the 2D image points in the same order as _MODEL_POINTS_3D.
        try:
            image_points = np.array([
                (
                    detection.landmarks[name][0] * w,
                    detection.landmarks[name][1] * h,
                )
                for name in _KEY_2D_ORDER
            ], dtype=np.float64)
        except KeyError:
            # A required landmark is missing (rare, but possible on partial faces).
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

        # Convert rotation vector -> rotation matrix -> Euler angles.
        rmat, _ = cv2.Rodrigues(rvec)

        # Extract yaw / pitch / roll from the rotation matrix.
        # Using the ZYX Tait-Bryan convention which matches "face-relative" intuition.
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

        # Empirical fix-ups so the numbers match the face-relative convention docs.
        # solvePnP's raw outputs differ by camera coordinate handedness; these shifts
        # normalize them to intuitive values (looking straight ahead ~ 0, 0, 0).
        # Pitch tends to come out offset; wrap to [-90, 90].
        if pitch > 90:
            pitch -= 180
        elif pitch < -90:
            pitch += 180
        # Roll wraps around ±180 when facing camera. Bring to [-90, 90].
        if roll > 90:
            roll -= 180
        elif roll < -90:
            roll += 180

        return HeadPose(
            valid=True,
            yaw_deg=float(yaw),
            pitch_deg=float(pitch),
            roll_deg=float(roll),
            rvec=rvec,
            tvec=tvec,
            camera_matrix=self._camera_matrix,
        )


class AttentionTracker:
    """Rolling-window off-screen attention detection.

    We consider attention "off-screen" for a frame if either yaw or pitch
    exceeds its threshold. We then track the fraction of the last N seconds
    where this was true. A sustained fraction crosses the "flag" condition.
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
        # Circular buffer sized to the window at assumed FPS.
        maxlen = max(int(window_seconds * assumed_fps), 5)
        self._offscreen_flags: deque[bool] = deque(maxlen=maxlen)
        self._offscreen_start_ts: Optional[float] = None

    def update(self, pose: HeadPose, timestamp: float) -> dict:
        """Feed the tracker one frame. Returns a state dict for logging + overlay."""
        if not pose.valid:
            # No valid pose = treat as attention undetermined, not off-screen.
            # Better to fail closed here than fire false positives on face-lost frames.
            offscreen_now = False
        else:
            offscreen_now = (
                abs(pose.yaw_deg) > self.yaw_threshold
                or abs(pose.pitch_deg) > self.pitch_threshold
            )

        self._offscreen_flags.append(offscreen_now)

        # Track continuous off-screen duration.
        if offscreen_now:
            if self._offscreen_start_ts is None:
                self._offscreen_start_ts = timestamp
            current_streak_sec = timestamp - self._offscreen_start_ts
        else:
            self._offscreen_start_ts = None
            current_streak_sec = 0.0

        # Fraction of the rolling window spent off-screen.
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
    """Draw 3D coordinate axes on the frame, anchored at the nose tip.

    X (red) = right, Y (green) = up, Z (blue) = out of screen toward camera.
    This is the SHOWCASE VISUAL of Day 3 — watch it rotate as you turn your head.
    """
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

    cv2.line(frame_bgr, origin, x_end, (0,   0,   255), 3)  # X: red
    cv2.line(frame_bgr, origin, y_end, (0,   255, 0),   3)  # Y: green
    cv2.line(frame_bgr, origin, z_end, (255, 0,   0),   3)  # Z: blue
