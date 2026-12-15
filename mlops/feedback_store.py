"""Consent-based feedback store.

Stored: UTC time (to the minute), model run, the letter shown, whether the user said it was correct,
and the letter they say they actually showed. NOT stored: images, video, landmarks, free text,
session IDs, IP addresses. Nothing is saved unless consent is exactly True.
Feedback is self-selected, so it is NOT a random sample and is not used as training data."""
import json
import threading
from collections import Counter
from datetime import datetime, timezone

from src import config as C

FEEDBACK_PATH = C.ROOT / "data" / "feedback" / "feedback.jsonl"
_lock = threading.Lock()


def save_feedback(consent, shown_sign, is_correct, correct_sign, run_name) -> None:
    if consent is not True:
        raise ValueError("Consent is required. Nothing was saved.")
    if shown_sign not in C.LETTERS:
        raise ValueError("shown_sign must be one of the 24 supported letters.")
    if correct_sign is not None and correct_sign not in C.LETTERS:
        raise ValueError("correct_sign must be one of the 24 supported letters.")
    if is_correct and correct_sign not in (None, shown_sign):
        raise ValueError("A correct answer cannot name a different letter.")
    if not is_correct and correct_sign == shown_sign:
        raise ValueError("A wrong answer cannot name the same letter.")
    rec = {"t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "run": run_name,
           "shown_sign": shown_sign, "is_correct": bool(is_correct), "correct_sign": correct_sign}
    with _lock:
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def summarize_feedback(path=None) -> dict:
    p = path or FEEDBACK_PATH
    rows = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    if not rows:
        return {"responses": 0}
    wrong = Counter((r["shown_sign"], r["correct_sign"]) for r in rows if not r["is_correct"])
    return {
        "responses": len(rows),
        "share_marked_correct": round(sum(r["is_correct"] for r in rows) / len(rows), 4),
        "most_reported_wrong": [{"shown": a, "actual": b, "count": c} for (a, b), c in wrong.most_common(5)],
        "responses_per_shown_letter": dict(Counter(r["shown_sign"] for r in rows)),
        "note": "self-selected feedback, not a random sample",
    }