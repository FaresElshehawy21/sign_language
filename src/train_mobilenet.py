"""OPTIONAL transfer learning: MobileNetV2 (ImageNet weights) on the grouped_t20 split.
Scaling, resizing and channel repeat are INSIDE the model, so inference uses the same saved model
with the same shared 28x28 preprocessing. Needs internet once, to download the weights.
Phase 1: frozen base, train the head. Phase 2: unfreeze the top layers at a low learning rate.
Only train and val are loaded; the test sets are never opened."""
import argparse
import json
import mlflow
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tensorflow import keras
from tensorflow.keras import layers
from src import config as C
from src.models import augment_block
from src.train import MODELS_DIR, RUNS_DIR, load_data


def build(size, n, dropout):
    inputs = keras.Input((28, 28, 1))
    x = augment_block()(inputs)                      # no horizontal flip
    x = layers.Resizing(size, size)(x)
    x = layers.Concatenate()([x, x, x])              # gray -> 3 channels
    x = layers.Rescaling(2.0, offset=-1.0)(x)        # [0,1] -> [-1,1], what MobileNetV2 expects
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2"), base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs-head", type=int, default=8)
    ap.add_argument("--epochs-finetune", type=int, default=15)
    ap.add_argument("--unfreeze", type=int, default=30)
    ap.add_argument("--split-version", default="grouped_t20")
    a = ap.parse_args()

    keras.utils.set_random_seed(C.SEED)
    X_tr, y_tr, X_va, y_va = load_data("cnn_advanced", a.split_version)
    model, base = build(a.size, len(C.LETTERS), a.dropout)
    MODELS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(C.ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("sign-language")

    with mlflow.start_run(run_name=a.run_name):
        mlflow.log_params({**vars(a), "model": "mobilenetv2", "train_samples": len(y_tr), "val_samples": len(y_va)})
        stop = lambda p: keras.callbacks.EarlyStopping(monitor="val_loss", patience=p, restore_best_weights=True)
        step = 0

        model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
        h1 = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=a.epochs_head,
                       batch_size=64, callbacks=[stop(3)], verbose=2)

        base.trainable = True
        for layer in base.layers[:-a.unfreeze]:
            layer.trainable = False
        model.compile(keras.optimizers.Adam(1e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=a.epochs_finetune,
                       batch_size=64, callbacks=[stop(4)], verbose=2)

        for h in (h1, h2):
            for i in range(len(h.history["loss"])):
                for k, vals in h.history.items():
                    mlflow.log_metric(k, float(vals[i]), step=step + i)
            step += len(h.history["loss"])

        pred = model.predict(X_va, verbose=0).argmax(1)
        result = {"run_name": a.run_name, "model": "mobilenetv2", "split_evaluated": "val",
                  "split_version": a.split_version, "epochs_run": step,
                  "val_accuracy": round(float(accuracy_score(y_va, pred)), 4),
                  "val_macro_f1": round(float(f1_score(y_va, pred, average="macro")), 4),
                  "per_class": classification_report(y_va, pred, target_names=C.LETTERS,
                                                     output_dict=True, zero_division=0)}
        mlflow.log_metrics({"val_accuracy_final": result["val_accuracy"],
                            "val_macro_f1_final": result["val_macro_f1"]})
        model_path = MODELS_DIR / f"{a.run_name}.keras"
        model.save(model_path)
        report_path = RUNS_DIR / f"{a.run_name}.json"
        report_path.write_text(json.dumps(result, indent=2))
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(report_path))
        print(f"\n{a.run_name}: val_accuracy={result['val_accuracy']}  val_macro_f1={result['val_macro_f1']}"
              f"  epochs_run={step}")


if __name__ == "__main__":
    main()