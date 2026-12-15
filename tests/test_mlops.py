import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from mlops import feedback_store, monitor


def result(status="ok", sign="A", conf=0.99):
    return {"status": status, "sign": sign if status == "ok" else None,
            "confidence": None if status == "no_hand" else conf,
            "top3": [] if status == "no_hand" else [{"sign": sign, "confidence": conf}],
            "handedness": None if status == "no_hand" else "Right",
            "latency_ms": {"mediapipe_ms": 10.0, "model_ms": 1.0, "total_ms": 11.0}}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_log_has_only_safe_fields():
    monitor.log_prediction(result(), 20.0, "run_x")
    rec = json.loads(monitor.LOG_PATH.read_text().splitlines()[0])
    assert set(rec) == set(monitor.FIELDS)            # no image, landmarks, session id or IP


def test_summary_counts():
    for _ in range(3):
        monitor.log_prediction(result("ok"), 20.0, "run_x")
    monitor.log_prediction(result("uncertain", "A", 0.5), 20.0, "run_x")
    monitor.log_prediction(result("no_hand"), 15.0, "run_x")
    s = monitor.summarize()
    assert s["requests"] == 5 and s["hand_requests"] == 4
    assert s["status_share"]["ok"] == 0.6 and s["ok_share_among_hand"] == 0.75
    assert s["class_mix_confirmed"] == {"A": 3}


def test_no_alerts_with_little_data():
    for _ in range(10):
        monitor.log_prediction(result("uncertain", "A", 0.5), 20.0, "run_x")
    assert monitor.check_alerts() == []


def test_alert_when_confident_share_drops():
    for i in range(300):
        monitor.log_prediction(result("ok") if i % 2 else result("uncertain", "A", 0.5), 20.0, "run_x")
    names = [a["name"] for a in monitor.check_alerts()]
    assert "low_confident_share" in names


def test_feedback_requires_consent():
    with pytest.raises(ValueError):
        feedback_store.save_feedback(False, "A", True, "A", "run_x")
    assert not feedback_store.FEEDBACK_PATH.exists()


def test_feedback_saved_fields():
    feedback_store.save_feedback(True, "M", False, "N", "run_x")
    rec = json.loads(feedback_store.FEEDBACK_PATH.read_text().splitlines()[0])
    assert set(rec) == {"t", "run", "shown_sign", "is_correct", "correct_sign"}


def test_feedback_endpoint(client):
    ok = client.post("/feedback", json={"consent": True, "shown_sign": "M", "is_correct": False, "correct_sign": "N"})
    assert ok.status_code == 200 and ok.json()["saved"] is True
    no_consent = client.post("/feedback", json={"consent": False, "shown_sign": "M", "is_correct": True})
    assert no_consent.status_code == 400
    bad_letter = client.post("/feedback", json={"consent": True, "shown_sign": "J", "is_correct": True})
    assert bad_letter.status_code == 400
    assert len(feedback_store.FEEDBACK_PATH.read_text().splitlines()) == 1


def test_predict_is_logged_without_image(client):
    blank = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    r = client.post("/predict", files={"file": ("x.jpg", blank, "image/jpeg")})
    assert r.status_code == 200
    df = monitor.load()
    assert len(df) == 1 and df["status"].iloc[0] == "no_hand"
    assert list(df.columns) == monitor.FIELDS