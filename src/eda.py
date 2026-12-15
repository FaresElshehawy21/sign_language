"""EDA: class balance, sample grid, brightness, duplicates. Saves figures + a text summary."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src import config as C
from src.data import load_csv, duplicate_report


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr = load_csv("sign_mnist_train.csv")
    X_te, y_te = load_csv("sign_mnist_test.csv")

    # 1) class balance
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    for a, y, title in [(ax[0], y_tr, "train"), (ax[1], y_te, "test")]:
        counts = np.bincount(y, minlength=len(C.LETTERS))
        a.bar(C.LETTERS, counts)
        a.set_title(f"Class counts ({title})")
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "class_balance.png", dpi=150)
    plt.close()

    # 2) sample grid: 4 examples per letter
    rng = np.random.default_rng(C.SEED)
    fig, axes = plt.subplots(len(C.LETTERS), 4, figsize=(4, 24))
    for i in range(len(C.LETTERS)):
        idx = np.where(y_tr == i)[0]
        pick = rng.choice(idx, size=min(4, len(idx)), replace=False)
        for j in range(4):
            axes[i, j].axis("off")
            if j < len(pick):
                axes[i, j].imshow(X_tr[pick[j]], cmap="gray")
            if j == 0:
                axes[i, j].set_title(C.LETTERS[i], fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "samples.png", dpi=100)
    plt.close()

    # 3) brightness / lighting spread (mean pixel per image)
    plt.figure(figsize=(6, 4))
    plt.hist(X_tr.reshape(len(X_tr), -1).mean(axis=1), bins=50)
    plt.title("Mean brightness per image (train)")
    plt.savefig(C.FIG_DIR / "brightness.png", dpi=150)
    plt.close()

    # 4) duplicates / leakage numbers
    report = duplicate_report(X_tr, X_te)
    summary = {
        "scope": C.SCOPE_STATEMENT,
        "n_classes": len(C.LETTERS),
        "train_class_counts": {C.LETTERS[i]: int(c) for i, c in enumerate(np.bincount(y_tr, minlength=len(C.LETTERS)))},
        "test_class_counts": {C.LETTERS[i]: int(c) for i, c in enumerate(np.bincount(y_te, minlength=len(C.LETTERS)))},
        "duplicates": report,
        "signer_ids_available": False,
    }
    (C.FIG_DIR.parent / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()