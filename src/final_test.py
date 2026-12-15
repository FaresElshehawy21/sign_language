"""FINAL held-out evaluation. RUN ONCE.
- Image models: Kaggle test file (sign_mnist_test.csv). NOT signer-independent.
- Landmark MLP: test blocks of ASL Alphabet (cache + same block rules as make_block_split).
  NOT signer-independent either. The signer-independent test is the consented recordings.
- Images where MediaPipe found no hand are counted as 'no hand' in the end-to-end numbers.
- A LOCK file stops a second run. Deleting it and re-running means the test set is no longer
  untouched: report that honestly if you ever do it.
Thresholds come from reports/final_config.json (chosen on validation only)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from tensorflow import keras
from src import config as C
from src.data import load_csv
from src.evaluate import HAND
from src.make_block_split import ASSIGN, BLOCK, EDGE
from src.preprocessing import preprocess_batch
from src.train import MODELS_DIR

OUT = C.ROOT / "reports" / "final_test"
LOCK = OUT / "LOCK.txt"
MODELS = [("landmark_mlp", "mlp_h512-256_d0.3_lr0.0003"),
          ("cnn_advanced", "cnnadv_d0.5_lr0.0003_t20"),
          ("cnn_baseline", "cnn_baseline_v3"),
          ("cnn_advanced", "mobilenet_v1")]     # kind only selects the 28x28 image data


def landmark_test():
    d = np.load(C.PROCESSED_DIR / "landmarks_asl_cache.npz")
    block, within = d["pos"] // BLOCK, d["pos"] % BLOCK
    split_all = np.array([ASSIGN[b] for b in block])
    cand = (within >= EDGE) & (within < BLOCK - EDGE) & (split_all == "test")
    sel = cand & d["found"]
    return d["X"][sel], d["y"][sel], int(cand.sum()), int(sel.sum())


def report(run, kind, X, y, thr, extra):
    out = OUT / run
    out.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(MODELS_DIR / f"{run}.keras")
    probs = model.predict(X, batch_size=256, verbose=0)
    pred, conf = probs.argmax(1), probs.max(1)
    labels = list(range(len(C.LETTERS)))

    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    df = pd.DataFrame({"letter": C.LETTERS, "precision": p, "recall": r, "f1": f, "support": s}).round(4)
    df.to_csv(out / "per_class.csv", index=False)

    cm = confusion_matrix(y, pred, labels=labels)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(9, 8))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(labels, C.LETTERS); plt.yticks(labels, C.LETTERS)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.colorbar(label="fraction of true letter")
    plt.title(f"Confusion matrix (TEST) - {run}")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()

    pairs = sorted(((C.LETTERS[i], C.LETTERS[j], int(cm[i, j])) for i in labels for j in labels
                    if i != j and cm[i, j] > 0), key=lambda t: -t[2])
    top = [{"true": a, "predicted": b, "count": c} for a, b, c in pairs[:10]]

    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:20]
    if len(wrong):
        fig, axes = plt.subplots(4, 5, figsize=(12, 10))
        for ax, i in zip(axes.ravel(), wrong):
            if kind == "landmark_mlp":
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

    summary = {"run": run, "evaluated_on": "TEST (final, run once)", "samples": int(len(y)),
               "accuracy": round(float((pred == y).mean()), 4),
               "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
               "weakest_5_by_recall": df.sort_values("recall").head(5)[["letter", "recall", "support"]].to_dict("records"),
               "top_confusions": top[:5], **extra}
    if thr is not None:
        keep = conf >= thr
        summary["selective_at_validation_threshold"] = {
            "threshold": thr, "coverage": round(float(keep.mean()), 4),
            "accuracy_on_kept": round(float((pred[keep] == y[keep]).mean()), 4) if keep.any() else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        raise SystemExit("Final test was already run (LOCK.txt exists). Re-running would break the "
                         "'test set is untouched' rule. Use the saved results.")
    cfg = json.loads((C.ROOT / "reports" / "final_config.json").read_text())
    Xl, yl, n_cand, n_sel = landmark_test()
    Xc, yc = load_csv("sign_mnist_test.csv")
    Xc = preprocess_batch(Xc)
    print(f"ASL test blocks: {n_cand} images, hand found in {n_sel}; Kaggle test file: {len(yc)} images")

    results = []
    for kind, run in MODELS:
        thr = cfg.get(kind, {}).get("threshold") if cfg.get(kind, {}).get("run") == run else None
        if kind == "landmark_mlp":
            extra = {"data": "ASL Alphabet test blocks (images with a hand found)",
                     "test_images_total": n_cand, "hand_found": n_sel,
                     "hand_found_rate": round(n_sel / n_cand, 4)}
            s = report(run, kind, Xl, yl, thr, extra)
            s["end_to_end_correct_fraction"] = round(s["accuracy"] * n_sel / n_cand, 4)
            (OUT / run / "summary.json").write_text(json.dumps(s, indent=2))
        else:
            s = report(run, kind, Xc, yc, thr, {"data": "Kaggle sign_mnist_test.csv"})
        results.append(s)
        print(json.dumps(s, indent=2), flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    LOCK.write_text("Final test run completed. Do not run again.\n")
    print("\nrun | data | accuracy | macro_f1")
    for s in results:
        print(s["run"], "|", s["data"], "|", s["accuracy"], "|", s["macro_f1"])


if __name__ == "__main__":
    main()