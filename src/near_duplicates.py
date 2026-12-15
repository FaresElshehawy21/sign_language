"""Near-duplicate check between TRAIN and TEST (exact-hash check misses shifted/brightened copies).
For every test image we find the closest train image (pixel distance). Report the numbers as-is."""
import json
import numpy as np
from src import config as C
from src.data import load_csv


def main(chunk: int = 500, close_threshold: float = 5.0):
    X_tr, _ = load_csv("sign_mnist_train.csv")
    X_te, _ = load_csv("sign_mnist_test.csv")
    A = X_tr.reshape(len(X_tr), -1).astype(np.float32)
    B = X_te.reshape(len(X_te), -1).astype(np.float32)
    a2 = (A ** 2).sum(1)
    min_rms = []
    for i in range(0, len(B), chunk):
        b = B[i:i + chunk]
        d2 = (b ** 2).sum(1)[:, None] + a2[None, :] - 2 * b @ A.T
        # RMS pixel difference (0-255 scale) to the nearest train image
        min_rms.append(np.sqrt(np.maximum(d2.min(1), 0) / A.shape[1]))
    m = np.concatenate(min_rms)
    report = {
        "test_images": int(len(m)),
        "nearest_train_rms_percentiles": {f"p{p}": round(float(np.percentile(m, p)), 2) for p in (1, 5, 25, 50, 75, 95)},
        f"test_images_with_rms_below_{close_threshold}": int((m < close_threshold).sum()),
    }
    out = C.FIG_DIR.parent / "near_duplicate_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()