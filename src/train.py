"""Train one model and log it to MLflow.

LEAKAGE RULES enforced here:
- Only TRAIN and VAL data are loaded. The test sets are never opened in this file.
- VAL is used for early stopping and tuning. Final test numbers come only from evaluate.py (Part 4).
- Image models use the shared preprocess_batch (same code as inference).
- CNN default split is "grouped" (near-duplicates kept together); "random" = the leaky v1 split.
"""
import argparse
import json
import mlflow
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tensorflow import keras
from src import config as C
from src.models import build_cnn_advanced, build_cnn_baseline, build_landmark_mlp
from src.preprocessing import preprocess_batch

MODELS_DIR = C.ROOT / "models"
RUNS_DIR = C.ROOT / "reports" / "runs"


def load_data(model_name: str, split_version: str = "grouped"):
    if model_name == "landmark_mlp":
        d = np.load(C.PROCESSED_DIR / "landmarks_asl.npz")
        tr, va = d["split"] == "train", d["split"] == "val"      # test block is NOT touched
        return d["X"][tr], d["y"][tr], d["X"][va], d["y"][va]
    suffix = "" if split_version == "random" else f"_{split_version}"
    tr = np.load(C.PROCESSED_DIR / f"train{suffix}.npz")
    va = np.load(C.PROCESSED_DIR / f"val{suffix}.npz")
    return preprocess_batch(tr["X"]), tr["y"], preprocess_batch(va["X"]), va["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn_baseline", "cnn_advanced", "landmark_mlp"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--hidden", default="256,128", help="MLP hidden layer sizes, e.g. 256,128")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--split-version", default="grouped")
    ap.add_argument("--run-name", required=True)
    a = ap.parse_args()

    keras.utils.set_random_seed(C.SEED)
    X_tr, y_tr, X_va, y_va = load_data(a.model, a.split_version)
    n = len(C.LETTERS)
    if a.model == "cnn_baseline":
        model = build_cnn_baseline(n)
    elif a.model == "cnn_advanced":
        model = build_cnn_advanced(n, a.dropout)
    else:
                model = build_landmark_mlp(n, hidden=tuple(int(h) for h in a.hidden.split(",")), dropout=a.dropout)
    model.compile(optimizer=keras.optimizers.Adam(a.lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    MODELS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(C.ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("sign-language")

    with mlflow.start_run(run_name=a.run_name):
        mlflow.log_params({**vars(a), "train_samples": len(y_tr), "val_samples": len(y_va)})
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=a.patience,
                                             restore_best_weights=True)
        hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=a.epochs,
                         batch_size=a.batch, callbacks=[stop], verbose=2)
        for k, vals in hist.history.items():
            for step, v in enumerate(vals):
                mlflow.log_metric(k, float(v), step=step)

        pred = model.predict(X_va, verbose=0).argmax(1)
        result = {
            "run_name": a.run_name, "model": a.model, "split_evaluated": "val",
            "split_version": a.split_version,
            "epochs_run": len(hist.history["loss"]),
            "val_accuracy": round(float(accuracy_score(y_va, pred)), 4),
            "val_macro_f1": round(float(f1_score(y_va, pred, average="macro")), 4),
            "per_class": classification_report(y_va, pred, target_names=C.LETTERS,
                                               output_dict=True, zero_division=0),
        }
        mlflow.log_metrics({"val_accuracy_final": result["val_accuracy"],
                            "val_macro_f1_final": result["val_macro_f1"]})
        model_path = MODELS_DIR / f"{a.run_name}.keras"
        model.save(model_path)
        report_path = RUNS_DIR / f"{a.run_name}.json"
        report_path.write_text(json.dumps(result, indent=2))
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(report_path))
        print(f"\n{a.run_name}: val_accuracy={result['val_accuracy']}  val_macro_f1={result['val_macro_f1']}"
              f"  epochs_run={result['epochs_run']}")


if __name__ == "__main__":
    main()