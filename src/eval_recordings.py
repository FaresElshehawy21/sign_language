"""Score the consented recordings = the SIGNER-INDEPENDENT test (new people, never in training).

RULES:
- EVALUATION ONLY. Model, threshold (reports/final_config.json) and stabilizer settings are
  frozen. Never tune anything on these recordings; any later change must be reported as post-hoc.
- Frames of one capture are near-identical, so the honest sample size is the number of captures
  (letters x people), not frames. Per-person numbers are shown next to pooled ones.
- record_consented.py only stores frames where MediaPipe found a hand. The detection rate comes
  from the saved attempt counts. The stabilizer simulation uses stored frames only, so it is a bit
  optimistic compared with the live page, where missed frames are empty votes.
- With only a few people no confidence interval is given: it would not mean much.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from tensorflow import keras
from src import config as C
from src.stabilizer import Stabilizer

REC = C.ROOT / "data" / "consented_recordings"
OUT = C.ROOT / "reports" / "recordings_eval"


def capture_results(y, pred, conf, thr):
    """One capture = one letter (frames are stored in order). Simulates the live stabilizer."""
    out, start = [], 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[start]:
            stab, final = Stabilizer(), None
            for k in range(start, i):
                sign = C.INDEX_TO_LETTER[int(pred[k])] if conf[k] >= thr else None
                final, _ = stab.update(sign)
            truth = C.INDEX_TO_LETTER[int(y[start])]
            outcome = "correct" if final == truth else ("not_confirmed" if final is None else "wrong")
            out.append({"letter": truth, "confirmed": final, "outcome": outcome})
            start = i
    return out


def frame_metrics(y, pred, conf, thr):
    labels = sorted(set(y.tolist()))
    keep = conf >= thr
    return {"frames": int(len(y)),
            "accuracy": round(float((pred == y).mean()), 4),
            "macro_f1_over_letters_present": round(float(
                f1_score(y, pred, labels=labels, average="macro", zero_division=0)), 4),
            "coverage_at_threshold": round(float(keep.mean()), 4),
            "accuracy_on_kept": round(float((pred[keep] == y[keep]).mean()), 4) if keep.any() else None}


def summarize(y, pred, conf, hand, caps, stats_list, thr):
    e = frame_metrics(y, pred, conf, thr)
    e["captures"] = {k: sum(c["outcome"] == k for c in caps) for k in ("correct", "wrong", "not_confirmed")}
    e["captures"]["total"] = len(caps)
    e["by_handedness_label_from_mediapipe"] = {
        h: {"frames": int((hand == h).sum()), "accuracy": round(float((pred[hand == h] == y[hand == h]).mean()), 4)}
        for h in sorted(set(hand.tolist()))}
    stats_list = [s for s in stats_list if s]
    if stats_list:
        att = sum(v["attempts"] for s in stats_list for v in s.values())
        got = sum(v["hand_found"] for s in stats_list for v in s.values())
        e["detection"] = {"attempts": att, "hand_found": got, "rate": round(got / att, 4) if att else None}
        if att:
            e["end_to_end_correct_fraction"] = round(float((pred == y).sum()) / att, 4)
    return e


def main():
    files = sorted(REC.glob("P*_landmarks.npz"))
    if not files:
        raise SystemExit("No recordings found in data/consented_recordings/. Record first.")
    cfg = json.loads((C.ROOT / "reports" / "final_config.json").read_text())["landmark_mlp"]
    thr = float(cfg["threshold"])
    model = keras.models.load_model(C.ROOT / "models" / f"{cfg['run']}.keras")
    OUT.mkdir(parents=True, exist_ok=True)

    result = {"model": cfg["run"], "threshold": thr, "participants": {}}
    Y, P, CF, H, CAPS, STATS = [], [], [], [], [], []
    for f in files:
        pid = f.name.split("_")[0]
        d = np.load(f)
        X, y, hand = d["X"], d["y"], d["hand"]
        stats = json.loads(str(d["stats_json"])) if "stats_json" in d.files else None
        probs = model.predict(X, batch_size=256, verbose=0)
        pred, conf = probs.argmax(1), probs.max(1)
        caps = capture_results(y, pred, conf, thr)
        result["participants"][pid] = {**summarize(y, pred, conf, hand, caps, [stats], thr), "capture_details": caps}
        Y.append(y); P.append(pred); CF.append(conf); H.append(hand); CAPS += caps; STATS.append(stats)

    y, pred, conf, hand = map(np.concatenate, (Y, P, CF, H))
    result["pooled"] = summarize(y, pred, conf, hand, CAPS, STATS, thr)
    result["pooled"]["people"] = len(files)

    rows = []
    for i in sorted(set(y.tolist())):
        m = y == i
        rows.append({"letter": C.LETTERS[i], "frames": int(m.sum()), "frame_recall": round(float((pred[m] == i).mean()), 4),
                     "captures_correct": sum(c["letter"] == C.LETTERS[i] and c["outcome"] == "correct" for c in CAPS),
                     "captures_total": sum(c["letter"] == C.LETTERS[i] for c in CAPS)})
    pd.DataFrame(rows).to_csv(OUT / "per_letter.csv", index=False)

    labels = list(range(len(C.LETTERS)))
    cm = confusion_matrix(y, pred, labels=labels)
    pairs = sorted(((C.LETTERS[i], C.LETTERS[j], int(cm[i, j])) for i in labels for j in labels
                    if i != j and cm[i, j] > 0), key=lambda t: -t[2])
    result["pooled"]["top_confusions"] = [{"true": a, "predicted": b, "count": c} for a, b, c in pairs[:10]]
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(9, 8))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(labels, C.LETTERS); plt.yticks(labels, C.LETTERS)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.colorbar(label="fraction of true letter")
    plt.title("Signer-independent test (consented recordings)")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "participants"}, indent=2))
    for pid, e in result["participants"].items():
        print(pid, "| frames", e["frames"], "| accuracy", e["accuracy"], "| captures", e["captures"],
              "| detection", e.get("detection", {}).get("rate"))


if __name__ == "__main__":
    main()