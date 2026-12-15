"""FastAPI service: image in -> sign + confidence out.
Recognizes ONLY 24 static ASL letters. It is NOT a sign-language translator.
Privacy: uploads are decoded in memory, never written to disk, never logged.
Monitoring logs numbers only (see mlops/monitor.py). Feedback needs explicit consent."""
import re
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (FeedbackRequest, FeedbackResponse, HealthResponse, PredictResponse,
                         VocabularyResponse)
from mlops import feedback_store, monitor
from src import config as C
from src.inference import SignRecognizer
from src.stabilizer import Stabilizer

WEB_DIR = C.ROOT / "web"
MAX_BYTES = 5 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_SESSIONS, SESSION_TTL = 200, 300          # keep at most 200 sessions, forget after 5 minutes
sessions = OrderedDict()                      # session_id -> (Stabilizer, last_seen)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recognizer = SignRecognizer()
    yield


app = FastAPI(title="Sign Language Recognition API", description=C.SCOPE_STATEMENT,
              version="1.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def get_stabilizer(session_id: str) -> Stabilizer:
    now = time.time()
    for k in [k for k, (_, seen) in sessions.items() if now - seen > SESSION_TTL]:
        del sessions[k]
    stab = sessions.pop(session_id)[0] if session_id in sessions else Stabilizer()
    sessions[session_id] = (stab, now)
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return stab


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health():
    r = app.state.recognizer
    return HealthResponse(status="ok", run_name=r.run, threshold=r.threshold, scope=C.SCOPE_STATEMENT)


@app.get("/vocabulary", response_model=VocabularyResponse)
def vocabulary():
    return VocabularyResponse(
        scope=C.SCOPE_STATEMENT, letters=C.LETTERS,
        unsupported=["J", "Z (need motion)", "digits", "words and sentences", "other sign languages"])


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), session_id: Optional[str] = Form(None)):
    t0 = time.perf_counter()
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Send a JPEG, PNG or WebP image.")
    if session_id is not None and not SESSION_RE.match(session_id):
        raise HTTPException(422, "session_id must be 1-64 characters: letters, digits, - or _.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 5 MB.")
    if not data:
        raise HTTPException(400, "Empty file.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode the image.")

    # Runs in the main thread on purpose (~10-15 ms): avoids sharing MediaPipe across threads.
    result = app.state.recognizer.predict(img)

    stable, votes, window = None, None, None
    if session_id:
        stab = get_stabilizer(session_id)
        stable, votes = stab.update(result["sign"])       # None (no hand / uncertain) never gets a vote
        window = stab.window
    r = app.state.recognizer
    server_ms = round((time.perf_counter() - t0) * 1000, 2)
    monitor.log_prediction(result, server_ms, r.run)      # numbers only: no image, no session id
    return PredictResponse(**result, stable_sign=stable, stable_votes=votes, stable_window=window,
                           run_name=r.run, threshold=r.threshold, server_ms=server_ms)


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(body: FeedbackRequest):
    """Consent-based feedback: only letters are stored, never an image or video."""
    try:
        feedback_store.save_feedback(
            body.consent, body.shown_sign.upper(), body.is_correct,
            body.correct_sign.upper() if body.correct_sign else None, app.state.recognizer.run)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return FeedbackResponse(saved=True, message="Thank you. Only the letters were saved, no image or video.")


@app.get("/monitoring")
def monitoring():
    """Aggregated numbers only (no per-person data)."""
    s = monitor.summarize()
    return {"summary": s, "alerts": monitor.check_alerts(s), "alert_limits": monitor.ALERTS,
            "feedback": feedback_store.summarize_feedback()}