"""MediaPipe Hand Landmarker (current Tasks API, not the old mp.solutions.hands).
Extracts 21 landmarks and normalizes them with the SHARED function.
Handedness is recorded but images are NEVER mirrored."""
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from src import config as C
from src.preprocessing import normalize_landmarks

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = C.ROOT / "models" / "hand_landmarker.task"


def ensure_model() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print("Downloading hand_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class LandmarkExtractor:
    def __init__(self, min_confidence: float = 0.5):
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(opts)

    def _detect(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            return None
        pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        return pts, result.handedness[0][0].category_name

    def extract(self, bgr: np.ndarray):
        """Returns (features (63,), handedness str) or None if no hand is found."""
        det = self._detect(bgr)
        if det is None:
            return None
        pts, side = det
        return normalize_landmarks(pts), side

    def extract_with_box(self, bgr: np.ndarray, margin: float = 0.25):
        """Returns (features, handedness, (x0, y0, x1, y1)) or None.
        The box is a square around the hand (pixels), used to save a HAND-ONLY crop."""
        det = self._detect(bgr)
        if det is None:
            return None
        pts, side = det
        h, w = bgr.shape[:2]
        xs, ys = pts[:, 0] * w, pts[:, 1] * h
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * margin) / 2
        box = (int(max(cx - half, 0)), int(max(cy - half, 0)),
               int(min(cx + half, w)), int(min(cy + half, h)))
        return normalize_landmarks(pts), side, box


if __name__ == "__main__":
    # Quick test: python -m src.landmarks path\to\hand_photo.jpg
    import sys
    img = cv2.imread(sys.argv[1])
    out = LandmarkExtractor().extract(img)
    print("No hand found" if out is None else f"OK: {out[0].shape}, hand={out[1]}")