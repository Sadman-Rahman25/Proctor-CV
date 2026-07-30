"""Deterministic evaluation harness.

Caching design:
  Cached: per-frame features Parquet (expensive - full pipeline pass)
  Re-run every time: per-event scoring (cheap - filter DataFrame by time windows)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import pandas as pd

from config.loader import load_settings
from detectors.face import FaceDetector
from detectors.gaze import AttentionFuser, GazeEstimator
from detectors.head_pose import HeadPoseCalibrator, HeadPoseEstimator
from detectors.objects import ObjectDetector
from evals.schema import Clip, ClipResult
from fusion.frame_features import EVENT_TO_SIGNAL, build_frame_features
from fusion.rolling_score import RollingScorer, SignalWeights


CACHE_ROOT = Path("evals/cache")
RESULTS_ROOT = Path("evals/results")


def _config_hash(settings: dict) -> str:
    """Hash the parts of settings that affect frame-feature outputs."""
    relevant = {
        "face": settings.get("face"),
        "head_pose": settings.get("head_pose"),
        "gaze": settings.get("gaze"),
        "attention": settings.get("attention"),
        "objects": {
            k: v for k, v in settings.get("objects", {}).items()
            if k not in ("model_path", "coco_model_path", "world_model_path")
        },
        "fusion": settings.get("fusion"),  # NEW - so fusion tuning invalidates cache
    }
    blob = json.dumps(relevant, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _clip_hash(video_path: Path) -> str:
    h = hashlib.sha256()
    size = video_path.stat().st_size
    with open(video_path, "rb") as f:
        h.update(f.read(min(size, 1024 * 1024)))
        if size > 2 * 1024 * 1024:
            f.seek(-1024 * 1024, 2)
            h.update(f.read(1024 * 1024))
    h.update(str(size).encode())
    return h.hexdigest()[:16]


def _compute_per_frame(
    clip: Clip,
    settings: dict,
    parquet_path: Path,
    verbose: bool,
) -> pd.DataFrame:
    face_cfg = settings["face"]
    hp_cfg = settings["head_pose"]
    gaze_cfg = settings["gaze"]
    attn_cfg = settings["attention"]
    obj_cfg = settings["objects"]
    fusion_cfg = settings.get("fusion", {})

    face_det = FaceDetector(
        max_num_faces=face_cfg["max_num_faces"],
        refine_landmarks=face_cfg["refine_landmarks"],
        min_detection_confidence=face_cfg["min_detection_confidence"],
        min_tracking_confidence=face_cfg["min_tracking_confidence"],
    )
    head_est = HeadPoseEstimator()
    calib_samples = max(int(clip.fps * 2), 15)
    calibrator = HeadPoseCalibrator(n_samples=calib_samples)
    gaze_est = GazeEstimator(
        h_threshold=gaze_cfg["offscreen_h_threshold"],
        v_threshold=gaze_cfg["offscreen_v_threshold"],
    )
    fuser = AttentionFuser(
        head_weight=attn_cfg["head_weight"],
        gaze_weight=attn_cfg["gaze_weight"],
        flag_threshold=attn_cfg["flag_threshold"],
    )
    obj_det = ObjectDetector(
        model_path=obj_cfg["model_path"],
        confidence_threshold=obj_cfg["confidence_threshold"],
        iou_threshold=obj_cfg["iou_threshold"],
        device="cpu",
        use_coco_fallback=obj_cfg.get("use_coco_fallback", False),
        coco_model_path=obj_cfg.get("coco_model_path", "yolo26n.pt"),
        coco_confidence_threshold=obj_cfg.get("coco_confidence_threshold", 0.35),
        coco_class_mapping=obj_cfg.get("coco_class_mapping"),
        use_world=obj_cfg.get("use_world", False),
        world_model_path=obj_cfg.get("world_model_path", "yolov8s-world.pt"),
        world_confidence_threshold=obj_cfg.get("world_confidence_threshold", 0.15),
        world_prompts=obj_cfg.get("world_prompts"),
        world_class_mapping=obj_cfg.get("world_class_mapping"),
    )

    # Phase 7A: rolling-window suspicion scorer
    scorer = RollingScorer(
        weights=SignalWeights(
            attention=fusion_cfg.get("weight_attention", 0.15),
            phone=fusion_cfg.get("weight_phone", 0.35),
            book=fusion_cfg.get("weight_book", 0.20),
            multi_face=fusion_cfg.get("weight_multi_face", 0.20),
            no_face=fusion_cfg.get("weight_no_face", 0.10),
        ),
        window_seconds=fusion_cfg.get("window_seconds", 8.0),
        assumed_fps=clip.fps if clip.fps > 0 else 15.0,
        flag_threshold=fusion_cfg.get("flag_threshold", 0.50),
    )

    cap = cv2.VideoCapture(str(clip.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {clip.video_path}")

    rows = []
    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        face = face_det.detect(frame_rgb)
        raw_pose = head_est.estimate(face)
        calibrator.observe(raw_pose)
        pose = calibrator.apply(raw_pose)
        gaze = gaze_est.estimate(face)
        head_off = (
            pose.valid
            and (abs(pose.yaw_deg) > hp_cfg["offscreen_yaw_threshold_deg"]
                 or abs(pose.pitch_deg) > hp_cfg["offscreen_pitch_threshold_deg"])
        )
        attn = fuser.fuse(
            head_offscreen=head_off,
            gaze_offscreen=gaze.offscreen_now,
            head_valid=pose.valid,
            gaze_valid=gaze.valid,
        )
        objects = obj_det.detect(frame_rgb)

        ts = frame_idx / clip.fps if clip.fps > 0 else frame_idx / 30.0
        features = build_frame_features(
            timestamp_sec=ts,
            frame_idx=frame_idx,
            face=face,
            head_pose=pose,
            gaze=gaze,
            attention=attn,
            objects=objects,
            head_offscreen=head_off,
        )
        window = scorer.update(features)
        row = features.to_dict()
        row["window_score"] = window.window_score
        row["frame_score"] = window.frame_score
        row["window_flagged"] = window.window_flagged
        row["contrib_attention"] = window.contrib_attention
        row["contrib_phone"] = window.contrib_phone
        row["contrib_book"] = window.contrib_book
        row["contrib_multi_face"] = window.contrib_multi_face
        row["contrib_no_face"] = window.contrib_no_face
        rows.append(row)
        frame_idx += 1

        if verbose and frame_idx % 50 == 0:
            elapsed = time.time() - t0
            fps_proc = frame_idx / elapsed if elapsed > 0 else 0
            print(f"    [{clip.clip_id}] frame {frame_idx}, {fps_proc:.1f} fps")

    cap.release()
    face_det.close()

    df = pd.DataFrame(rows)
    df.to_parquet(parquet_path, index=False)
    return df


def _score_events(df: pd.DataFrame, clip: Clip) -> list[dict]:
    per_event = []
    for evt in clip.events:
        signal_fn = EVENT_TO_SIGNAL.get(evt.type.value)
        if signal_fn is None:
            per_event.append({
                "type": evt.type.value,
                "start_sec": evt.start_sec,
                "end_sec": evt.end_sec,
                "detected": None,
                "coverage": None,
                "reason": "no_signal_mapping",
            })
            continue
        in_window = df[(df["timestamp_sec"] >= evt.start_sec)
                       & (df["timestamp_sec"] < evt.end_sec)]
        if len(in_window) == 0:
            detected = False
            coverage = 0.0
        else:
            hits = in_window.apply(
                lambda row: bool(signal_fn(type("F", (), row.to_dict()))), axis=1
            )
            detected = bool(hits.any())
            coverage = float(hits.mean())
        per_event.append({
            "type": evt.type.value,
            "start_sec": evt.start_sec,
            "end_sec": evt.end_sec,
            "detected": detected,
            "coverage": coverage,
        })
    return per_event


def _build_result(df: pd.DataFrame, clip: Clip, parquet_path: Path) -> ClipResult:
    per_event = _score_events(df, clip)
    return ClipResult(
        clip_id=clip.clip_id,
        num_frames_processed=len(df),
        num_frames_flagged=int(df["any_flag"].sum()) if "any_flag" in df else 0,
        per_frame_features_path=parquet_path,
        per_event=per_event,
        n_gaze_off=int(df["gaze_offscreen"].fillna(False).sum()),
        n_head_off=int(df["head_offscreen"].fillna(False).sum()),
        n_multi_face=int(df["multiple_faces"].fillna(False).sum()),
        n_no_face=int(df["no_face"].fillna(False).sum()),
        n_phone_detected=int(df["phone_detected"].fillna(False).sum()),
        n_book_detected=int(df["book_detected"].fillna(False).sum()),
        n_smartwatch_or_earbud=int(
            (df["smartwatch_detected"].fillna(False) | df["earbud_detected"].fillna(False)).sum()
        ),
    )


def run_clip(
    clip: Clip,
    settings: Optional[dict] = None,
    force: bool = False,
    verbose: bool = True,
) -> ClipResult:
    settings = settings or load_settings()
    cfg_hash = _config_hash(settings)
    clip_hash = _clip_hash(clip.video_path)
    cache_key = f"{clip.clip_id}_{cfg_hash}_{clip_hash}"

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    parquet_path = CACHE_ROOT / f"{cache_key}.parquet"
    result_path = CACHE_ROOT / f"{cache_key}.json"

    if not force and parquet_path.exists():
        if verbose:
            print(f"  [{clip.clip_id}] per-frame cache hit, re-scoring events")
        df = pd.read_parquet(parquet_path)
    else:
        if verbose:
            print(f"  [{clip.clip_id}] processing (this may take a bit)...")
        df = _compute_per_frame(clip, settings, parquet_path, verbose)
        if verbose:
            print(f"  [{clip.clip_id}] {len(df)} frames processed")

    result = _build_result(df, clip, parquet_path)
    result_path.write_text(json.dumps(result.to_dict(), indent=2))
    return result
