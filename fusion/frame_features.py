"""Unified per-frame feature vector combining all detectors."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from detectors.face import FaceDetection
from detectors.head_pose import HeadPose
from detectors.gaze import GazeState, AttentionState
from detectors.objects import ObjectDetectionResult


@dataclass
class FrameFeatures:
    timestamp_sec: float
    frame_idx: int

    no_face: bool = True
    multiple_faces: bool = False
    num_faces: int = 0

    head_pose_valid: bool = False
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    roll_deg: Optional[float] = None

    gaze_valid: bool = False
    gaze_h: Optional[float] = None
    gaze_v: Optional[float] = None

    head_offscreen: bool = False
    gaze_offscreen: bool = False
    attention_or_flag: bool = False
    attention_weighted_score: float = 0.0
    attention_flagged: bool = False

    phone_detected: bool = False
    phone_confidence: float = 0.0
    book_detected: bool = False
    book_confidence: float = 0.0
    person_count: int = 0
    smartwatch_detected: bool = False
    earbud_detected: bool = False
    tablet_detected: bool = False

    any_flag: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def build_frame_features(
    timestamp_sec: float,
    frame_idx: int,
    face: FaceDetection,
    head_pose: HeadPose,
    gaze: GazeState,
    attention: AttentionState,
    objects: ObjectDetectionResult,
    head_offscreen: bool,
) -> FrameFeatures:
    features = FrameFeatures(
        timestamp_sec=timestamp_sec,
        frame_idx=frame_idx,
        no_face=face.no_face,
        multiple_faces=face.multiple_faces,
        num_faces=face.num_faces,
        head_pose_valid=head_pose.valid,
        yaw_deg=head_pose.yaw_deg if head_pose.valid else None,
        pitch_deg=head_pose.pitch_deg if head_pose.valid else None,
        roll_deg=head_pose.roll_deg if head_pose.valid else None,
        gaze_valid=gaze.valid,
        gaze_h=gaze.h_disp if gaze.valid else None,
        gaze_v=gaze.v_disp if gaze.valid else None,
        head_offscreen=head_offscreen,
        gaze_offscreen=gaze.offscreen_now,
        attention_or_flag=attention.or_flag,
        attention_weighted_score=attention.weighted_score,
        attention_flagged=attention.flagged,
    )

    max_phone_conf = 0.0
    max_book_conf = 0.0
    person_count = 0
    smartwatch = False
    earbud = False
    tablet = False
    for det in objects.detections:
        if det.class_name == "phone":
            if det.confidence > max_phone_conf:
                max_phone_conf = det.confidence
        elif det.class_name == "book":
            if det.confidence > max_book_conf:
                max_book_conf = det.confidence
        elif det.class_name == "person":
            person_count += 1
        elif det.class_name == "smartwatch":
            smartwatch = True
        elif det.class_name == "earbud":
            earbud = True
        elif det.class_name == "tablet":
            tablet = True

    features.phone_detected = max_phone_conf > 0
    features.phone_confidence = float(max_phone_conf)
    features.book_detected = max_book_conf > 0
    features.book_confidence = float(max_book_conf)
    features.person_count = person_count
    features.smartwatch_detected = smartwatch
    features.earbud_detected = earbud
    features.tablet_detected = tablet

    features.any_flag = bool(
        attention.flagged
        or features.phone_detected
        or features.book_detected
        or features.multiple_faces
        or features.smartwatch_detected
        or features.earbud_detected
        or features.tablet_detected
    )

    return features


# Two-path fusion signal mapping:
#   Primary path: window_flagged from rolling-window weighted scorer (fusion/rolling_score.py)
#   Fallback path: high-confidence per-frame signal
# An event is detected if either path fires. This lets sustained multi-signal
# events flag via the window score AND strong single-signal events flag via
# the direct-signal branch. Documented design in docs/day7-fusion.md.
EVENT_TO_SIGNAL = {
    "looking_away":  lambda f: bool(getattr(f, "window_flagged", False)) or bool(getattr(f, "attention_or_flag", False)),
    "phone_visible": lambda f: bool(getattr(f, "window_flagged", False)) or bool(getattr(f, "phone_detected", False)),
    "book_visible":  lambda f: bool(getattr(f, "window_flagged", False)) or bool(getattr(f, "book_detected", False)),
    "second_person": lambda f: bool(getattr(f, "multiple_faces", False)) or bool(getattr(f, "person_count", 0) > 1),
    "no_face":       lambda f: bool(getattr(f, "no_face", False)),
    "obscured_face": lambda f: bool(getattr(f, "no_face", False)),
    "normal":        lambda f: not bool(getattr(f, "window_flagged", False)),
}
