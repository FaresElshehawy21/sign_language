import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.main import app
from src import config as C

SAMPLE = C.RAW_DIR / "asl_alphabet_train" / "asl_alphabet_train" / "A" / "A1.jpg"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # starts the app, so the model is loaded once
        yield c


def _blank_jpg():
    return cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert "NOT a sign-language translator" in r.json()["scope"]


def test_vocabulary(client):
    letters = client.get("/vocabulary").json()["letters"]
    assert len(letters) == 24 and "J" not in letters and "Z" not in letters


def test_wrong_content_type(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_corrupt_image(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_too_large(client):
    big = b"0" * (5 * 1024 * 1024 + 10)
    r = client.post("/predict", files={"file": ("x.jpg", big, "image/jpeg")})
    assert r.status_code == 413


def test_bad_session_id(client):
    r = client.post("/predict", files={"file": ("x.jpg", _blank_jpg(), "image/jpeg")},
                    data={"session_id": "bad id!"})
    assert r.status_code == 422


def test_blank_image_is_no_hand(client):
    r = client.post("/predict", files={"file": ("x.jpg", _blank_jpg(), "image/jpeg")})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "no_hand" and body["sign"] is None


def test_real_hand_image_and_stabilizer(client):
    if not SAMPLE.exists():
        pytest.skip("ASL Alphabet sample image not found")
    data = SAMPLE.read_bytes()
    last = None
    for _ in range(7):
        last = client.post("/predict", files={"file": ("a.jpg", data, "image/jpeg")},
                           data={"session_id": "test-session"}).json()
        assert last["status"] in ("ok", "uncertain")
    assert len(last["top3"]) == 3
    if last["status"] == "ok":
        assert last["stable_sign"] == last["sign"]       # same frame 7 times -> stable
    else:
        assert last["stable_sign"] is None