"""Grouped train/val split for the 28x28 CNN data (near-copies kept together).
Usage: python -m src.make_grouped_split --thresh 15
Writes train_grouped_t<T>.npz, val_grouped_t<T>.npz, grouped_split_stats_t<T>.json
RULE (fixed before looking at any new result): use the HIGHEST threshold in {10, 15, 20}
that does not trigger giant_group_warning. Never choose it from accuracy.
The Kaggle test file is NOT opened here."""
import argparse
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit
from src import config as C
from src.data import load_csv

K = 10   # compare each image with its 10 nearest neighbours


def main(thresh: float, chunk: int = 500):
    X, y = load_csv("sign_mnist_train.csv")
    N = len(X)
    A = X.reshape(N, 784).astype(np.float32)
    a2 = (A ** 2).sum(1)
    limit = (thresh ** 2) * 784
    rows, cols = [], []
    for i in range(0, N, chunk):
        b = A[i:i + chunk]
        d2 = np.maximum((b ** 2).sum(1)[:, None] + a2[None, :] - 2 * b @ A.T, 0)
        d2[np.arange(len(b)), i + np.arange(len(b))] = np.inf          # ignore self
        idx = np.argpartition(d2, K, axis=1)[:, :K]
        dd = np.take_along_axis(d2, idx, axis=1)
        keep = (dd < limit).ravel()
        rows.append(np.repeat(np.arange(i, i + len(b)), K)[keep])
        cols.append(idx.ravel()[keep])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(N, N))
    n_groups, groups = connected_components(graph, directed=False)
    sizes = np.bincount(groups)

    gss = GroupShuffleSplit(n_splits=1, test_size=C.VAL_FRACTION, random_state=C.SEED)
    tr, va = next(gss.split(X, y, groups=groups))
    tag = f"t{thresh:g}"
    np.savez_compressed(C.PROCESSED_DIR / f"train_grouped_{tag}.npz", X=X[tr], y=y[tr])
    np.savez_compressed(C.PROCESSED_DIR / f"val_grouped_{tag}.npz", X=X[va], y=y[va])

    val_counts = np.bincount(y[va], minlength=len(C.LETTERS))
    rep = {
        "threshold": thresh, "images": int(N), "groups": int(n_groups),
        "largest_group": int(sizes.max()), "singleton_groups": int((sizes == 1).sum()),
        "train": int(len(tr)), "val": int(len(va)),
        "val_min_class": {C.LETTERS[int(val_counts.argmin())]: int(val_counts.min())},
        "val_max_class": {C.LETTERS[int(val_counts.argmax())]: int(val_counts.max())},
        "giant_group_warning": bool(sizes.max() > 0.15 * N),
    }
    (C.FIG_DIR.parent / f"grouped_split_stats_{tag}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresh", type=float, required=True)
    main(ap.parse_args().thresh)