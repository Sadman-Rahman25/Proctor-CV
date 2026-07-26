"""Triple YOLO26 object detection:
  1. Fine-tuned proctor model (specialist for classroom-scene proctoring)
  2. COCO-pretrained YOLO26n (generalist for close-up webcam framing)
  3. YOLO-World open-vocabulary (long-tail: smartwatches, earbuds, etc.)

Trained metrics on TEST set (proctor model):
  all mAP50: 0.905  (phone: 0.817, person: 0.945, book: 0.953)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    source: str = "unknown"  # "proctor" | "coco" | "world"

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return max(0, (self.x2 - self.x1)) * max(0, (self.y2 - self.y1))


@dataclass
class ObjectDetectionResult:
    valid: bool
    detections: list[Detection] = field(default_factory=list)
    frame_width: int = 0
    frame_height: int = 0

    def by_class(self, class_name: str) -> list[Detection]:
        return [d for d in self.detections if d.class_name == class_name]

    @property
    def has_phone(self) -> bool:
        return any(d.class_name == "phone" for d in self.detections)

    @property
    def has_book(self) -> bool:
        return any(d.class_name == "book" for d in self.detections)

    @property
    def person_count(self) -> int:
        return sum(1 for d in self.detections if d.class_name == "person")


def _iou(a: Detection, b: Detection) -> float:
    xi1 = max(a.x1, b.x1)
    yi1 = max(a.y1, b.y1)
    xi2 = min(a.x2, b.x2)
    yi2 = min(a.y2, b.y2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _merge_detections(*sources: list[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    """Union across all detector outputs, deduplicating same-class overlaps by IoU.

    Priority order = argument order: earlier detectors "win" ties, later ones only
    survive if they don't overlap something already accepted from the same class.
    Higher confidence within the SAME source overrules.
    """
    merged: list[Detection] = []
    for source in sources:
        for det in source:
            overlaps = False
            for i, existing in enumerate(merged):
                if existing.class_name != det.class_name:
                    continue
                if _iou(existing, det) > iou_threshold:
                    overlaps = True
                    if det.confidence > existing.confidence:
                        merged[i] = det
                    break
            if not overlaps:
                merged.append(det)
    return merged


class ObjectDetector:
    """Triple detector: proctor + COCO + YOLO-World.

    Configuration knobs from config/settings.yaml let you disable any of them.
    """

    def __init__(
        self,
        # Proctor (fine-tuned)
        model_path: str = "weights/yolo26_proctor.pt",
        confidence_threshold: float = 0.50,
        iou_threshold: float = 0.45,
        device: str | int = "cpu",
        # COCO fallback
        use_coco_fallback: bool = False,
        coco_model_path: str = "yolo26n.pt",
        coco_confidence_threshold: float = 0.35,
        coco_class_mapping: Optional[dict[int, str]] = None,
        # YOLO-World open-vocabulary
        use_world: bool = False,
        world_model_path: str = "yolov8s-world.pt",
        world_confidence_threshold: float = 0.15,
        world_prompts: Optional[list[str]] = None,
        world_class_mapping: Optional[dict[str, str]] = None,
    ):
        # ---- Proctor ----
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Proctor weights not found at {model_path}")
        self.proctor_model = YOLO(str(model_path))
        self.proctor_class_names = self.proctor_model.names
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        # ---- COCO fallback ----
        self.use_coco_fallback = use_coco_fallback
        self.coco_model: Optional[YOLO] = None
        self.coco_confidence_threshold = coco_confidence_threshold
        self.coco_class_mapping = coco_class_mapping or {0: "person", 67: "phone", 73: "book"}
        if use_coco_fallback:
            self.coco_model = YOLO(coco_model_path)

        # ---- YOLO-World open-vocabulary ----
        self.use_world = use_world
        self.world_model = None
        self.world_confidence_threshold = world_confidence_threshold
        # Default prompt list geared toward proctoring long-tail objects.
        self.world_prompts = world_prompts or [
            "smartwatch",
            "wireless earbud",
            "earpiece",
            "small mirror",
            "tablet",
            "sticky note",
            "cheat sheet",
        ]
        # Map open-vocab prompts to our unified class names.
        # Any prompt not in this map is reported under the prompt itself.
        self.world_class_mapping = world_class_mapping or {
            "smartwatch": "smartwatch",
            "wireless earbud": "earbud",
            "earpiece": "earbud",
            "small mirror": "mirror",
            "tablet": "tablet",
            "sticky note": "note",
            "cheat sheet": "note",
        }
        if use_world:
            from ultralytics import YOLOWorld
            self.world_model = YOLOWorld(world_model_path)
            self.world_model.set_classes(self.world_prompts)

    # ---------- inference helpers ----------
    def _run_proctor(self, frame_rgb: np.ndarray) -> list[Detection]:
        try:
            results = self.proctor_model.predict(
                frame_rgb,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception:
            return []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        cids = results[0].boxes.cls.cpu().numpy().astype(int)
        out = []
        for xyxy, c, ci in zip(boxes, confs, cids):
            x1, y1, x2, y2 = xyxy
            out.append(Detection(
                class_id=int(ci),
                class_name=self.proctor_class_names.get(int(ci), f"class_{ci}"),
                confidence=float(c),
                x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                source="proctor",
            ))
        return out

    def _run_coco(self, frame_rgb: np.ndarray) -> list[Detection]:
        if self.coco_model is None:
            return []
        try:
            results = self.coco_model.predict(
                frame_rgb,
                conf=self.coco_confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                classes=list(self.coco_class_mapping.keys()),
                verbose=False,
            )
        except Exception:
            return []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        cids = results[0].boxes.cls.cpu().numpy().astype(int)
        out = []
        for xyxy, c, ci in zip(boxes, confs, cids):
            mapped = self.coco_class_mapping.get(int(ci))
            if mapped is None:
                continue
            x1, y1, x2, y2 = xyxy
            out.append(Detection(
                class_id=int(ci),
                class_name=mapped,
                confidence=float(c),
                x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                source="coco",
            ))
        return out

    def _run_world(self, frame_rgb: np.ndarray) -> list[Detection]:
        if self.world_model is None:
            return []
        try:
            results = self.world_model.predict(
                frame_rgb,
                conf=self.world_confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception:
            return []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        cids = results[0].boxes.cls.cpu().numpy().astype(int)
        # YOLO-World's class_id corresponds to index in the prompt list
        out = []
        for xyxy, c, ci in zip(boxes, confs, cids):
            if ci < 0 or ci >= len(self.world_prompts):
                continue
            prompt = self.world_prompts[int(ci)]
            mapped = self.world_class_mapping.get(prompt, prompt)
            x1, y1, x2, y2 = xyxy
            out.append(Detection(
                class_id=int(ci),
                class_name=mapped,
                confidence=float(c),
                x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                source="world",
            ))
        return out

    # ---------- public API ----------
    def detect(self, frame_rgb: np.ndarray) -> ObjectDetectionResult:
        h, w = frame_rgb.shape[:2]
        proctor = self._run_proctor(frame_rgb)
        coco = self._run_coco(frame_rgb) if self.use_coco_fallback else []
        world = self._run_world(frame_rgb) if self.use_world else []
        merged = _merge_detections(proctor, coco, world, iou_threshold=0.5)
        return ObjectDetectionResult(valid=True, detections=merged,
                                     frame_width=w, frame_height=h)


# ---------- rendering helpers ----------
CLASS_COLORS_BGR = {
    "phone":      (0, 63, 255),      # red-orange
    "person":     (255, 128, 0),     # cyan-orange
    "book":       (255, 255, 0),     # yellow
    "smartwatch": (183, 148, 244),   # violet (open-vocab class)
    "earbud":     (183, 148, 244),
    "tablet":     (183, 148, 244),
    "mirror":     (183, 148, 244),
    "note":       (183, 148, 244),
}

_SOURCE_TAG = {"proctor": "pro", "coco": "coc", "world": "wor"}


def draw_detections(frame_bgr: np.ndarray, result: ObjectDetectionResult,
                    show_conf: bool = True, show_source: bool = True) -> None:
    import cv2
    if not result.valid:
        return
    for det in result.detections:
        color = CLASS_COLORS_BGR.get(det.class_name, (200, 200, 200))
        thickness = 3 if det.source == "proctor" else 2
        cv2.rectangle(frame_bgr, (det.x1, det.y1), (det.x2, det.y2), color, thickness)
        label = det.class_name
        if show_conf:
            label = f"{det.class_name} {det.confidence:.2f}"
        if show_source:
            tag = _SOURCE_TAG.get(det.source, det.source[:3])
            label = f"[{tag}] {label}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame_bgr, (det.x1, det.y1 - th - 8),
                      (det.x1 + tw + 6, det.y1), color, -1)
        cv2.putText(frame_bgr, label, (det.x1 + 3, det.y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
