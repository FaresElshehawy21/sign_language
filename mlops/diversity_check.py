"""Signer-diversity check before any retraining (see retraining_plan.md).
Looks at data/consented_recordings/P*_landmarks.npz. Prints PASS or FAIL with reasons.
Thresholds are the author's own starting values, written in the plan before use."""
import json
import sys

import numpy as np

from src import config as C

REC = C.ROOT / "data" / "consented_recordings"
MIN_PEOPLE, MAX_SHARE, MIN_SAMPLES, MIN_PEOPLE_PER_LETTER = 5, 0.30, 50, 3


def main():
    files = sorted(REC.glob("P*_landmarks.npz"))
    per = {}
    for f in files:
        d = np.load(f)
        per[f.name.split("_")[0]] = np.bincount(d["y"], minlength=len(C.LETTERS))
    problems = []
    total = sum(v.sum() for v in per.values()) if per else 0
    if len(per) < MIN_PEOPLE:
        problems.append(f"only {len(per)} people (need at least {MIN_PEOPLE})")
    for pid, v in per.items():
        if total and v.sum() / total > MAX_SHARE:
            problems.append(f"{pid} supplies {v.sum() / total:.0%} of samples (limit {MAX_SHARE:.0%})")
    for i, letter in enumerate(C.LETTERS):
        n = sum(int(v[i]) for v in per.values())
        people = sum(1 for v in per.values() if v[i] > 0)
        if n < MIN_SAMPLES or people < MIN_PEOPLE_PER_LETTER:
            problems.append(f"letter {letter}: {n} samples from {people} people")
    print(json.dumps({"people": len(per), "samples": int(total), "problems": problems}, indent=2))
    print("PASS" if not problems else "FAIL")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()