"""Checks whether consecutive images in a letter folder are near-identical (sequential capture).
If yes, a random split would leak, so we must split by contiguous blocks."""
import json
import re
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import config as C

ROOT = C.RAW_DIR / "asl_alphabet_train" / "asl_alphabet_train"


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def small(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def main(letter="A", n=300):
    files = sorted((ROOT / letter).glob("*.jpg"), key=natural_key)[:n]
    imgs = [small(f) for f in files]
    consec = [np.abs(imgs[i] - imgs[i + 1]).mean() for i in range(len(imgs) - 1)]
    rng = np.random.default_rng(C.SEED)
    pairs = rng.choice(len(imgs), size=(500, 2))
    rand = [np.abs(imgs[i] - imgs[j]).mean() for i, j in pairs if i != j]

    # contact sheet of the first 20 images
    fig, ax = plt.subplots(4, 5, figsize=(10, 8))
    for a, f in zip(ax.ravel(), files[:20]):
        a.imshow(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
        a.set_title(f.name, fontsize=7)
        a.axis("off")
    plt.tight_layout()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(C.FIG_DIR / f"asl_{letter}_first20.png", dpi=100)
    plt.close()

    rep = {
        "letter": letter,
        "first_files": [f.name for f in files[:5]],
        "image_size": list(cv2.imread(str(files[0])).shape),
        "mean_abs_diff_consecutive": round(float(np.mean(consec)), 2),
        "mean_abs_diff_random_pairs": round(float(np.mean(rand)), 2),
    }
    out = C.FIG_DIR.parent / "asl_inspect.json"
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()