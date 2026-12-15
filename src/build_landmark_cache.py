"""Step A: run MediaPipe ONCE on all 72,000 images (24 letters x 3000) and cache the results,
INCLUDING failures, with each image's position in its folder. Splitting happens in Step B.
GPL 2 dataset: images are never copied or committed."""
import re
import cv2
import numpy as np
from src import config as C
from src.landmarks import LandmarkExtractor

ROOT = C.RAW_DIR / "asl_alphabet_train" / "asl_alphabet_train"


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def main():
    ext = LandmarkExtractor()
    X, y, pos, found, hand = [], [], [], [], []
    for letter in C.LETTERS:
        files = sorted((ROOT / letter).glob("*.jpg"), key=natural_key)
        if len(files) != 3000:
            raise SystemExit(f"{letter}: expected 3000 images, found {len(files)}")
        ok_count = 0
        for p, f in enumerate(files):
            out = ext.extract(cv2.imread(str(f)))
            y.append(C.LETTER_TO_INDEX[letter])
            pos.append(p)
            if out is None:
                X.append(np.zeros(63, dtype=np.float32)); found.append(False); hand.append("")
            else:
                X.append(out[0]); found.append(True); hand.append(out[1]); ok_count += 1
        print(letter, f"hand found in {ok_count}/3000", flush=True)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.PROCESSED_DIR / "landmarks_asl_cache.npz",
                        X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.int64),
                        pos=np.array(pos, dtype=np.int64), found=np.array(found),
                        hand=np.array(hand))
    print("Saved cache:", len(y), "images")


if __name__ == "__main__":
    main()