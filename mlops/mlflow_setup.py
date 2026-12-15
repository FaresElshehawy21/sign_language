"""Registers the DEPLOYED model in the MLflow registry and writes a version record.

The model, threshold and stabilizer are the ones fixed before the final test (reports/final_config.json).
Metrics come ONLY from files your own runs produced; nothing is typed in by hand.
Usage:  python -m mlops.mlflow_setup
Then:   mlflow ui --backend-store-uri sqlite:///mlflow.db   (Models tab shows the versions)
"""
import json
import hashlib
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient
from src import config as C

MODEL_NAME = "sign-landmark-mlp"
VERSIONS_DIR = C.ROOT / "reports" / "versions"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = json.loads((C.ROOT / "reports" / "final_config.json").read_text())["landmark_mlp"]
    run = cfg["run"]
    model_file = C.ROOT / "models" / f"{run}.keras"
    val = json.loads((C.ROOT / "reports" / "runs" / f"{run}.json").read_text())
    test_path = C.ROOT / "reports" / "final_test" / run / "summary.json"
    test = json.loads(test_path.read_text()) if test_path.exists() else None

    mlflow.set_tracking_uri(f"sqlite:///{(C.ROOT / 'mlflow.db').as_posix()}")
    client = MlflowClient()
    mlflow.set_experiment("sign-language")

    with mlflow.start_run(run_name=f"register_{run}") as r:
        mlflow.log_artifact(str(model_file), artifact_path="model")
        mlflow.log_params({"source_run_name": run, "threshold": cfg["threshold"],
                           "stabilizer": "5 of last 7 frames", "scope": "24 static ASL letters"})
        mlflow.log_metrics({"val_accuracy": val["val_accuracy"], "val_macro_f1": val["val_macro_f1"]})
        if test:
            mlflow.log_metrics({"test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"]})
        run_id = r.info.run_id

    try:
        client.create_registered_model(MODEL_NAME)
    except Exception:
        pass                                              # it already exists
    mv = client.create_model_version(MODEL_NAME, f"runs:/{run_id}/model", run_id)
    client.set_registered_model_alias(MODEL_NAME, "production", mv.version)
    client.set_model_version_tag(MODEL_NAME, mv.version, "scope", "24 static ASL letters, not a translator")

    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "model_name": MODEL_NAME, "version": int(mv.version), "alias": "production",
        "registered_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "training_run": run, "file": f"models/{run}.keras", "sha256": sha256(model_file),
        "threshold": cfg["threshold"], "stabilizer": "5 of last 7 frames",
        "data": "ASL Alphabet landmarks, block split (see reports/landmark_split_stats.json)",
        "val": {"accuracy": val["val_accuracy"], "macro_f1": val["val_macro_f1"]},
        "test_blocks": ({"accuracy": test["accuracy"], "macro_f1": test["macro_f1"],
                         "hand_found_rate": test.get("hand_found_rate")} if test else "not available"),
        "signer_independent_test": "see reports/recordings_eval/results.json (needs recordings)",
        "known_limitations": ["no signer IDs in either dataset", "never trained on mirrored hands",
                              "hand detection fails on about a third of dataset images",
                              "needs good light and a hand at about 50 cm"],
    }
    out = VERSIONS_DIR / f"v{mv.version}_{run}.json"
    out.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()