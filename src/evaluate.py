"""Evaluate a trained model on the VALIDATION set only (the test set is not touched until Part 4).

Outputs (in reports/eval/<run-name>/):
  per_class.csv, confusion_matrix.png, top_confusions.json, threshold_table.json,
  latency.json, error_gallery.png, summary.json
Latency here is MODEL-ONLY (batch of 1). MediaPipe's time is measured later in the API.
The confidence threshold table is for choosing the "uncertain" rule on VAL data only.

Usage: python -m src.evaluate --run-name landmark_mlp_v1 --model landmark_mlp
"""
import argparse
import json
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from tensorflow import keras
from src import config as C
from src.train import MODELS_DIR, load_data

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
        (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", required=True, choices=["cnn_baseline", "cnn_advanced", "landmark_mlp"])
    ap.add_argument("--split-version", default="grouped")
    a = ap.parse_args()

    model = keras.models.load_model(MODELS_DIR / f"{a.run_name}.keras")
    _, _, X, y = load_data(a.model, a.split_version)       # VAL only
    probs = model.predict(X, batch_size=256, verbose=0)
    pred, conf = probs.argmax(1), probs.max(1)
    out = C.ROOT / "reports" / "eval" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(C.LETTERS)))

    # per-class precision / recall / F1
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    df = pd.DataFrame({"letter": C.LETTERS, "precision": p, "recall": r, "f1": f, "support": s}).round(4)
    df.to_csv(out / "per_class.csv", index=False)

    # confusion matrix (rows normalized: each row = one true letter)
    cm = confusion_matrix(y, pred, labels=labels)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(9, 8))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(labels, C.LETTERS); plt.yticks(labels, C.LETTERS)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.colorbar(label="fraction of true letter")
    plt.title(f"Confusion matrix (validation) - {a.run_name}")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()

    # most confused pairs (check M/N, A/E/S, U/V/R here)
    pairs = [(C.LETTERS[i], C.LETTERS[j], int(cm[i, j])) for i in labels for j in labels
             if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: -t[2])
    top = [{"true": t, "predicted": q, "count": c} for t, q, c in pairs[:10]]
    (out / "top_confusions.json").write_text(json.dumps(top, indent=2))

    # confidence threshold table (for the 'uncertain' rule)
    table = []
    for t in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        keep = conf >= t
        table.append({"threshold": t, "coverage": round(float(keep.mean()), 4),
                      "accuracy_on_kept": round(float((pred[keep] == y[keep]).mean()), 4) if keep.any() else None})
    (out / "threshold_table.json").write_text(json.dumps(table, indent=2))

    # latency: model only, one sample at a time, after warm-up
    for i in range(20):
        model(X[i:i + 1], training=False)
    times = []
    for i in range(200):
        t0 = time.perf_counter()
        model(X[i:i + 1], training=False).numpy()
        times.append((time.perf_counter() - t0) * 1000)
    lat = {"median_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
           "note": "model only, batch of 1, CPU; excludes MediaPipe and image decoding"}
    (out / "latency.json").write_text(json.dumps(lat, indent=2))

    # error gallery: the most confident mistakes
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:20]
    if len(wrong):
        fig, axes = plt.subplots(4, 5, figsize=(12, 10))
        for ax, i in zip(axes.ravel(), wrong):
            if a.model == "landmark_mlp":
                pts = X[i].reshape(21, 3)
                for u, v in HAND:
                    ax.plot([pts[u, 0], pts[v, 0]], [-pts[u, 1], -pts[v, 1]], "b-", lw=1)
                ax.scatter(pts[:, 0], -pts[:, 1], s=6, c="r")
                ax.set_aspect("equal")
            else:
                ax.imshow(X[i, ..., 0], cmap="gray")
            ax.set_title(f"true {C.LETTERS[y[i]]} -> pred {C.LETTERS[pred[i]]} ({conf[i]:.2f})", fontsize=8)
            ax.axis("off")
        for ax in axes.ravel()[len(wrong):]:
            ax.axis("off")
        plt.tight_layout(); plt.savefig(out / "error_gallery.png", dpi=120); plt.close()

    summary = {
        "run_name": a.run_name, "evaluated_on": "validation (NOT the test set)", "samples": int(len(y)),
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "weakest_5_by_recall": df.sort_values("recall").head(5)[["letter", "recall", "support"]].to_dict("records"),
        "top_confusions": top[:5], "latency": lat, "errors": int((pred != y).sum()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Threshold table:"); print(pd.DataFrame(table).to_string(index=False))
    print("Files saved in", out)


if __name__ == "__main__":
    main()