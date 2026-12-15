"""Loading + leakage checks for Sign Language MNIST.

LEAKAGE RULE: the dataset has NO signer IDs, so we cannot split by signer.
- train CSV  -> split into train/val (stratified). Val is only for tuning.
- test CSV   -> "benchmark test", touched ONCE at the very end.
  It is NOT signer-independent (limitation for the report).
- consented recordings of new people -> final signer-independent test (Part 2/3).
"""
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src import config as C


def find_csv(name: str):
    """Kaggle sometimes nests files in sub-folders, so search for them."""
    hits = sorted(C.RAW_DIR.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {C.RAW_DIR}. Download the dataset first.")
    return hits[0]


def load_csv(name: str):
    """Returns X (N,28,28) uint8 and y_idx (N,) in 0..23. Raises on unknown labels."""
    df = pd.read_csv(find_csv(name))
    raw = df["label"].to_numpy()
    unknown = set(np.unique(raw)) - set(C.RAW_LABEL_TO_LETTER)
    if unknown:
        raise ValueError(f"Unexpected labels (J/Z or bad data): {sorted(unknown)}")
    X = df.drop(columns=["label"]).to_numpy(dtype=np.uint8).reshape(-1, C.IMG_SIZE, C.IMG_SIZE)
    y = np.array([C.LETTER_TO_INDEX[C.RAW_LABEL_TO_LETTER[r]] for r in raw], dtype=np.int64)
    return X, y


def row_hashes(X: np.ndarray):
    return [hashlib.md5(x.tobytes()).hexdigest() for x in X]


def duplicate_report(X_train, X_test):
    """Counts exact duplicates inside train and between train and test."""
    h_tr, h_te = row_hashes(X_train), row_hashes(X_test)
    train_set = set(h_tr)
    return {
        "train_rows": len(h_tr),
        "train_exact_duplicates_inside": len(h_tr) - len(train_set),
        "test_rows": len(h_te),
        "test_rows_identical_to_a_train_row": sum(h in train_set for h in h_te),
    }


def make_train_val(X, y):
    """Stratified train/val split. Remove exact duplicates first so val is not trivially leaked.
    Scaling statistics must be computed on TRAIN only (see preprocessing, Part 2)."""
    h = np.array(row_hashes(X))
    _, keep = np.unique(h, return_index=True)
    keep = np.sort(keep)
    X, y = X[keep], y[keep]
    return train_test_split(X, y, test_size=C.VAL_FRACTION, stratify=y, random_state=C.SEED)