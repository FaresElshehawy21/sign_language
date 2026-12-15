"""Step B: block split from the cache.

LEAKAGE RULES: neighbouring images are near-identical, so we split by contiguous blocks of 300
and drop 10 images at both ends of every block (20-image gap between neighbouring blocks).
Blocks are spread over the whole folder so every split sees early AND late images.
This is NOT signer-independent (no signer IDs); the final signer-independent test is the
consented recordings. Test blocks are never used for tuning or model selection.
"""
import json
import numpy as np
from src import config as C

BLOCK = 300
EDGE = 10
ASSIGN = ["train", "train", "val", "train", "test", "train", "train", "val", "test", "train"]


def main():
    d = np.load(C.PROCESSED_DIR / "landmarks_asl_cache.npz")
    block, within = d["pos"] // BLOCK, d["pos"] % BLOCK
    split_all = np.array([ASSIGN[b] for b in block])
    in_block = (within >= EDGE) & (within < BLOCK - EDGE)   # images kept after trimming edges
    sel = d["found"] & in_block

    np.savez_compressed(C.PROCESSED_DIR / "landmarks_asl.npz",
                        X=d["X"][sel], y=d["y"][sel], split=split_all[sel], hand=d["hand"][sel])

    stats = {"detection_rate": {}, "samples": {}, "min_per_class": {}}
    for s in ("train", "val", "test"):
        cand = in_block & (split_all == s)
        stats["detection_rate"][s] = round(float(d["found"][cand].mean()), 3)
        stats["samples"][s] = int((sel & (split_all == s)).sum())
        counts = np.bincount(d["y"][sel & (split_all == s)], minlength=len(C.LETTERS))
        stats["min_per_class"][s] = {C.LETTERS[int(counts.argmin())]: int(counts.min())}
        stats[f"per_class_{s}"] = {C.LETTERS[i]: int(c) for i, c in enumerate(counts)}
    (C.FIG_DIR.parent / "landmark_split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("detection_rate", "samples", "min_per_class")}, indent=2))


if __name__ == "__main__":
    main()