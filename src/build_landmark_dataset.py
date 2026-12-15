"""Builds the landmark dataset from ASL Alphabet (24 letters, no J/Z) with a BLOCK split.

LEAKAGE RULE: images are sequential captures (neighbours nearly identical), so we split each
letter into contiguous blocks with a gap, never randomly. This is NOT signer-independent
(no signer IDs). The signer-independent test is the consented recordings.
Same shared normalization as inference (src.preprocessing via LandmarkExtractor).
Images where no hand is detected are skipped and COUNTED (report the failure rate).
GPL 2 dataset: do not commit images or redistribute them.
"""
import json
import re
import cv2
import numpy as np
from src import config as C
from src.landmarks import LandmarkExtractor

ROOT = C.RAW_DIR / "asl_alphabet_train" / "asl_alphabet_train"
# (name, start, end) positions in numeric order; positions 2100-2149 and 2550-2599 are gaps
BLOCKS = [("train", 0, 2100), ("val", 2150, 2550), ("test", 2600, 3000)]


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def main():
    ext = LandmarkExtractor()
    X, y, split, hand = [], [], [], []
    stats = {}
    for letter in C.LETTERS:
        files = sorted((ROOT / letter).glob("*.jpg"), key=natural_key)
        if len(files) != 3000:
            raise SystemExit(f"{letter}: expected 3000 images, found {len(files)}")
        stats[letter] = {}
        for name, a, b in BLOCKS:
            kept = 0
            for f in files[a:b]:
                out = ext.extract(cv2.imread(str(f)))
                if out is None:
                    continue
                X.append(out[0]); y.append(C.LETTER_TO_INDEX[letter])
                split.append(name); hand.append(out[1]); kept += 1
            stats[letter][name] = {"images": b - a, "hand_found": kept}
        print(letter, stats[letter], flush=True)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.PROCESSED_DIR / "landmarks_asl.npz",
                        X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.int64),
                        split=np.array(split), hand=np.array(hand))
    (C.FIG_DIR.parent / "landmark_build_stats.json").write_text(json.dumps(stats, indent=2))
    print("Saved", len(X), "samples")


if __name__ == "__main__":
    main()