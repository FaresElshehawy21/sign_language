"""Latency benchmark: compiled model, single sample, after warm-up, CPU only.
Also times MediaPipe (image mode, 640x480 frame) and the 28x28 preprocessing.
The frame is a stand-in: an ASL Alphabet image resized to 640x480 (hand is large in it).
Usage: python -m src.benchmark --runs cnn_advanced_v3 landmark_mlp_v1"""
import argparse
import json
import time
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from src import config as C
from src.landmarks import LandmarkExtractor
from src.preprocessing import preprocess_image
from src.train import MODELS_DIR


def time_fn(fn, n=300, warm=30):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(t)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2)}


def make_fn(model, shape):
    @tf.function(input_signature=[tf.TensorSpec((1,) + shape, tf.float32)])
    def f(x):
        return model(x, training=False)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()

    img = cv2.imread(str(C.RAW_DIR / "asl_alphabet_train" / "asl_alphabet_train" / "A" / "A1.jpg"))
    frame = cv2.resize(img, (640, 480))
    ext = LandmarkExtractor()
    res = {"note": "CPU only, single sample, warm-up excluded. Stand-in frame, not a live webcam.",
           "mediapipe_extract_640x480": time_fn(lambda: ext.extract(frame), n=200, warm=20),
           "image_preprocess_28x28": time_fn(lambda: preprocess_image(frame)),
           "models": {}}
    for name in a.runs:
        model = keras.models.load_model(MODELS_DIR / f"{name}.keras")
        shape = tuple(model.input_shape[1:])
        f = make_fn(model, shape)
        x = tf.constant(np.random.rand(1, *shape).astype(np.float32))
        m = time_fn(lambda: f(x).numpy())
        pre = res["mediapipe_extract_640x480"] if len(shape) == 1 else res["image_preprocess_28x28"]
        m["pipeline_median_ms_estimate"] = round(m["median_ms"] + pre["median_ms"], 2)
        res["models"][name] = m
    (C.ROOT / "reports" / "latency_benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()