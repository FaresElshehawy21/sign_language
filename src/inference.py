"""Inference: image -> MediaPipe landmarks -> MLP -> decision (ok / uncertain / no_hand).

SAME preprocessing as training: LandmarkExtractor.extract() calls the shared
src.preprocessing.normalize_landmarks. No horizontal flip anywhere (Hard Rule 5).
Model run and threshold come from reports/final_config.json (chosen on validation data only).
Images are never stored or logged here.
Scope: ONLY the 24 static ASL letters in config.LETTERS. Not a translator."""
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from src import config as C
from src.landmarks import LandmarkExtractor


def _ms(a, b):
    return round((b - a) * 1000, 2)


class SignRecognizer:
    def __init__(self, run=None, threshold=None):
        cfg = json.loads((C.ROOT / "reports" / "final_config.json").read_text())["landmark_mlp"]
        self.run = run or cfg["run"]
        self.threshold = float(cfg["threshold"] if threshold is None else threshold)
        model = keras.models.load_model(C.ROOT / "models" / f"{self.run}.keras")

        @tf.function(input_signature=[tf.TensorSpec((1, 63), tf.float32)])
        def fn(x):
            return model(x, training=False)

        self._fn = fn
        self.extractor = LandmarkExtractor()
        self._fn(tf.zeros((1, 63)))                      # warm-up so the first request is not slow

    def predict(self, bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        out = self.extractor.extract(bgr)
        t1 = time.perf_counter()
        if out is None:
            lat = {"mediapipe_ms": _ms(t0, t1), "model_ms": 0.0, "total_ms": _ms(t0, t1)}
            return {"status": "no_hand", "sign": None, "confidence": None, "top3": [],
                    "handedness": None, "latency_ms": lat}
        feats, side = out
        probs = self._fn(tf.constant(feats[None, :], tf.float32)).numpy()[0]
        t2 = time.perf_counter()
        order = np.argsort(-probs)[:3]
        top3 = [{"sign": C.INDEX_TO_LETTER[int(i)], "confidence": round(float(probs[i]), 4)} for i in order]
        conf = float(probs[order[0]])
        ok = conf >= self.threshold
        return {"status": "ok" if ok else "uncertain",
                "sign": top3[0]["sign"] if ok else None,     # no letter is claimed when uncertain
                "confidence": round(conf, 4), "top3": top3, "handedness": side,
                "latency_ms": {"mediapipe_ms": _ms(t0, t1), "model_ms": _ms(t1, t2), "total_ms": _ms(t0, t2)}}