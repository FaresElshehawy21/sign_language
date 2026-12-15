"""How close is each VAL image to its nearest TRAIN image?
Usage: python -m src.val_leak_check --train train_grouped.npz --val val_grouped.npz"""
import argparse
import json
import numpy as np
from src import config as C


def main(train_file, val_file, chunk=500):
    tr = np.load(C.PROCESSED_DIR / train_file)["X"].reshape(-1, 784).astype(np.float32)
    va = np.load(C.PROCESSED_DIR / val_file)["X"].reshape(-1, 784).astype(np.float32)
    a2 = (tr ** 2).sum(1)
    m = []
    for i in range(0, len(va), chunk):
        b = va[i:i + chunk]
        d2 = (b ** 2).sum(1)[:, None] + a2[None, :] - 2 * b @ tr.T
        m.append(np.sqrt(np.maximum(d2.min(1), 0) / 784))
    m = np.concatenate(m)
    rep = {"train_file": train_file, "val_file": val_file, "val_images": int(len(m)),
           "nearest_train_rms_percentiles": {f"p{p}": round(float(np.percentile(m, p)), 2) for p in (5, 25, 50, 75, 95)},
           "val_images_with_rms_below_5": int((m < 5).sum())}
    name = val_file.replace(".npz", "")
    (C.FIG_DIR.parent / f"val_leak_check_{name}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.npz")
    ap.add_argument("--val", default="val.npz")
    a = ap.parse_args()
    main(a.train, a.val)