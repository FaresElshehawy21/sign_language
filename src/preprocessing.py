"""ONE shared preprocessing module. Training AND inference both import from here (Hard Rule 4).

Image path: any image -> grayscale -> square resize (28x28 by default) -> float32 in [0,1].
Scaling is a fixed /255 (no statistics fitted on data), so no test information leaks.
No horizontal flip anywhere: it can change handedness / sign meaning (Hard Rule 5).
Landmark path: 21 points -> wrist at origin -> divided by hand size -> 63 numbers.
"""
import cv2
import numpy as np
from src import config as C


def preprocess_image(img: np.ndarray, image_size: int = C.IMG_SIZE) -> np.ndarray:
    """Resize a grayscale or BGR image to a square float32 array with one channel."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float32) / 255.0)[..., None]


def preprocess_batch(X: np.ndarray, image_size: int = C.IMG_SIZE) -> np.ndarray:
    """Apply the same image preprocessing to every sample in a batch."""
    return np.stack([preprocess_image(x, image_size) for x in X])


def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """points: (21,3) raw MediaPipe x,y,z. Returns (63,) float32.
    Translation: wrist (point 0) moved to the origin.
    Scale: divided by the largest distance from the wrist, so hand size/distance don't matter."""
    pts = np.asarray(points, dtype=np.float32).reshape(21, 3)
    pts = pts - pts[0]
    scale = np.linalg.norm(pts, axis=1).max()
    if scale < 1e-6:
        raise ValueError("Degenerate hand (all points identical).")
    return (pts / scale).reshape(-1)
