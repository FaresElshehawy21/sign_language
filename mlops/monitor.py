"""Monitoring: privacy-aware prediction log, summary, and alerts.

Stored per request: UTC time (to the minute), model run, status, predicted letter, confidence,
handedness label, latencies. NEVER stored: images, frames, landmarks, session IDs, IP addresses.
Logging can never break a prediction (errors are caught)."""
import json
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config as C

LOG_PATH = C.ROOT / "data" / "monitoring" / "predictions.jsonl"
MAX_BYTES = 10 * 1024 * 1024        # when the log reaches 10 MB the old one becomes predictions.jsonl.1
FIELDS = ["t", "run", "status", "sign", "top1", "confidence", "hand", "mediapipe_ms", "model_ms", "server_ms"]

# Alert limits: STARTING VALUES chosen by the author, not validated. Record any change you make.
ALERTS = {
    "min_requests": 200,               # no alert is raised on less data than this
    "ok_share_drop": 0.15,             # confident share this far below the validation value
    "no_hand_share": 0.5,              # more than half of requests have no hand
    "server_p95_ms": 250,              # live p95 server time (we saw about 50-60 ms)
    "top_letter_share": 0.5,           # one letter is more than half of confirmed answers
    "min_confirmed_for_top_letter": 100,
}
_lock = threading.Lock()


def log_prediction(result: dict, server_ms: float, run_name: str) -> None:
    try:
        top = result.get("top3") or []
        lat = result["latency_ms"]
        rec = {
            "t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "run": run_name,
            "status": result["status"],
            "sign": result["sign"],                               # only set when status is "ok"
            "top1": top[0]["sign"] if top else None,              # most likely letter, even if uncertain
            "confidence": result["confidence"],
            "hand": result["handedness"],
            "mediapipe_ms": lat["mediapipe_ms"], "model_ms": lat["model_ms"], "server_ms": server_ms,
        }
        line = json.dumps(rec)
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            if LOG_PATH.exists() and LOG_PATH.stat().st_size > MAX_BYTES:
                LOG_PATH.replace(LOG_PATH.with_name(LOG_PATH.name + ".1"))
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:                                        # never break a prediction
        print("monitor: could not log a prediction:", e)


def load(path=None) -> pd.DataFrame:
    p = path or LOG_PATH
    with _lock:
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return pd.DataFrame(columns=FIELDS)
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=FIELDS) if rows else pd.DataFrame(columns=FIELDS)


def _pct(series, q):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return round(float(np.percentile(s, q)), 2) if len(s) else None


def summarize(path=None, run=None) -> dict:
    df = load(path)
    if run is not None:
        df = df[df["run"] == run]
    n = len(df)
    if n == 0:
        return {"requests": 0}
    hand = df[df["status"] != "no_hand"]
    ok = df[df["status"] == "ok"]
    conf = pd.to_numeric(hand["confidence"], errors="coerce").dropna()
    mix = ok["sign"].value_counts()
    return {
        "requests": int(n), "run": run, "since": str(df["t"].iloc[0]), "until": str(df["t"].iloc[-1]),
        "status_share": {k: round(float(v) / n, 4) for k, v in df["status"].value_counts().items()},
        "hand_requests": int(len(hand)),
        "ok_share_among_hand": round(len(ok) / len(hand), 4) if len(hand) else None,
        "no_hand_share": round(float((df["status"] == "no_hand").mean()), 4),
        "confidence": ({"median": round(float(conf.median()), 4), "p10": round(float(np.percentile(conf, 10)), 4)}
                       if len(conf) else None),
        "latency_ms": {"server_median": _pct(df["server_ms"], 50), "server_p95": _pct(df["server_ms"], 95),
                       "mediapipe_median": _pct(df["mediapipe_ms"], 50)},
        "confirmed_predictions": int(len(ok)),
        "class_mix_confirmed": {k: int(v) for k, v in mix.items()},
        "top_letter_share": round(float(mix.iloc[0]) / len(ok), 4) if len(ok) else None,
    }


def reference():
    """Validation reference for the deployed model: share of hand-found frames with confidence
    at or above the threshold (from reports/final_config.json, chosen on validation data)."""
    try:
        cfg = json.loads((C.ROOT / "reports" / "final_config.json").read_text())["landmark_mlp"]
        return {"run": cfg["run"], "threshold": cfg["threshold"], "ok_share": float(cfg["validation_row"]["coverage"])}
    except (OSError, KeyError, ValueError):
        return None


def check_alerts(summary=None) -> list:
    ref = reference()
    s = summary if summary is not None else summarize(run=ref["run"] if ref else None)
    a = ALERTS
    out = []
    if s.get("requests", 0) < a["min_requests"]:
        return out                                                # too little data to say anything
    if ref and s.get("run") == ref["run"] and s["hand_requests"] >= a["min_requests"] and s["ok_share_among_hand"] is not None:
        if s["ok_share_among_hand"] < ref["ok_share"] - a["ok_share_drop"]:
            out.append({"name": "low_confident_share",
                        "detail": f"{s['ok_share_among_hand']} of requests with a hand were confident; "
                                  f"validation value was {ref['ok_share']}"})
    if s["no_hand_share"] > a["no_hand_share"]:
        out.append({"name": "many_no_hand", "detail": f"{s['no_hand_share']} of requests had no hand"})
    p95 = s["latency_ms"]["server_p95"]
    if p95 is not None and p95 > a["server_p95_ms"]:
        out.append({"name": "slow", "detail": f"server p95 {p95} ms"})
    if (s["confirmed_predictions"] >= a["min_confirmed_for_top_letter"]
            and s["top_letter_share"] is not None and s["top_letter_share"] > a["top_letter_share"]):
        out.append({"name": "single_letter_dominates", "detail": f"top letter is {s['top_letter_share']} of confirmed answers"})
    return out


if __name__ == "__main__":
    ref = reference()
    s = summarize(run=ref["run"] if ref else None)
    print(json.dumps({"summary": s, "alerts": check_alerts(s), "alert_limits": ALERTS}, indent=2))
