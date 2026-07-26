"""Day 5 demo. Triple detector (proctor + COCO + YOLO-World).

Run: python -m scripts.demo_objects
Quit: press q in the video window.
"""
from __future__ import annotations

import time
from collections import deque

import cv2

from config.loader import load_settings
from detectors.objects import ObjectDetector, draw_detections


def draw_summary(frame_bgr, result, fps):
    counts = {}
    sources = {}
    for det in result.detections:
        counts[det.class_name] = counts.get(det.class_name, 0) + 1
        sources[det.source] = sources.get(det.source, 0) + 1

    y = 30
    cv2.putText(frame_bgr, f"FPS: {fps:4.1f}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    y += 25
    for cname in ["phone", "person", "book"]:
        c = counts.get(cname, 0)
        color = (0, 100, 255) if c > 0 and cname != "person" else (0, 200, 0)
        cv2.putText(frame_bgr, f"{cname}: {c}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 22

    y += 8
    cv2.putText(frame_bgr,
                f"pro:{sources.get('proctor', 0)}  coc:{sources.get('coco', 0)}  wor:{sources.get('world', 0)}",
                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    y += 20

    # Open-vocab hits (violet)
    open_vocab_hits = [d for d in result.detections if d.source == "world"]
    if open_vocab_hits:
        names = sorted(set(d.class_name for d in open_vocab_hits))
        cv2.putText(frame_bgr, f"open-vocab: {', '.join(names)}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (183, 148, 244), 1)
        y += 22

    if result.has_phone:
        cv2.putText(frame_bgr, "PHONE DETECTED", (20, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if result.person_count > 1:
        cv2.putText(frame_bgr, f"{result.person_count} PEOPLE", (20, y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def main():
    settings = load_settings()
    obj_cfg = settings["objects"]
    pipe_cfg = settings["pipeline"]

    print("Loading detectors...")
    detector = ObjectDetector(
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
    print(f"Proctor classes: {detector.proctor_class_names}")
    print(f"COCO fallback:   {detector.use_coco_fallback}")
    print(f"YOLO-World:      {detector.use_world}")
    if detector.use_world:
        print(f"World prompts:   {detector.world_prompts}")

    cap = cv2.VideoCapture(pipe_cfg["webcam_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, pipe_cfg["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, pipe_cfg["frame_height"])
    if not cap.isOpened():
        print("ERROR: could not open webcam.")
        return

    print("\nTest scenarios:")
    print("  1. Wear a smartwatch, show it to camera - [wor] tag")
    print("  2. Show a tablet - [wor] tag")
    print("  3. Show phone - [pro] or [coc] tag")
    print("  4. FPS will drop to ~2-4 with 3 models on CPU\n")

    fps_window = deque(maxlen=30)
    last_t = time.time()

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = detector.detect(frame_rgb)

        now = time.time()
        fps_window.append(now - last_t)
        last_t = now
        fps = 1.0 / (sum(fps_window) / len(fps_window)) if fps_window else 0.0

        draw_detections(frame_bgr, result, show_conf=True, show_source=True)
        draw_summary(frame_bgr, result, fps)

        cv2.imshow("Proctor-CV | Triple detector (proctor + COCO + world)", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
