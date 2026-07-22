"""Day 1 sanity check. Run: python -m scripts.verify_env"""
from __future__ import annotations
import sys


def check(name, fn):
    try:
        result = fn()
        print(f"  OK   {name}: {result}")
        return True
    except Exception as e:
        print(f"  FAIL {name}: {type(e).__name__}: {e}")
        return False


def main() -> int:
    print("Proctor-CV environment check")
    print("=" * 50)
    print(f"Python: {sys.version}")
    print()

    results = []
    print("[imports]")
    results.append(check("numpy", lambda: __import__("numpy").__version__))
    results.append(check("cv2", lambda: __import__("cv2").__version__))
    results.append(check("mediapipe", lambda: __import__("mediapipe").__version__))
    results.append(check("ultralytics", lambda: __import__("ultralytics").__version__))
    results.append(check("fastapi", lambda: __import__("fastapi").__version__))
    results.append(check("streamlit", lambda: __import__("streamlit").__version__))
    results.append(check("onnxruntime", lambda: __import__("onnxruntime").__version__))

    print()
    print("[functional checks]")

    def mp_facemesh():
        import mediapipe as mp
        mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
        return "FaceMesh instantiated"
    results.append(check("MediaPipe FaceMesh", mp_facemesh))

    def yolo_import():
        from ultralytics import YOLO
        return "YOLO importable"
    results.append(check("Ultralytics YOLO", yolo_import))

    def config_load():
        from config.loader import load_settings
        s = load_settings()
        return f"loaded {len(s)} sections"
    results.append(check("Config loader", config_load))

    print()
    if all(results):
        print("ALL CHECKS PASSED. Day 1 is done.")
        return 0
    else:
        print(f"{sum(results)}/{len(results)} passed. Fix failures before Day 2.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
