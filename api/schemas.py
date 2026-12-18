from typing import List, Literal, Optional
from pydantic import BaseModel, Field, StrictBool


class Alt(BaseModel):
    sign: str
    confidence: float


class Latency(BaseModel):
    mediapipe_ms: float
    model_ms: float
    total_ms: float


class PredictResponse(BaseModel):
    status: Literal["ok", "uncertain", "no_hand"]
    sign: Optional[str] = Field(None, description="Letter, only when status is 'ok'")
    confidence: Optional[float] = None
    top3: List[Alt] = Field(default_factory=list)
    handedness: Optional[str] = None
    latency_ms: Latency
    stable_sign: Optional[str] = Field(None, description="Majority-vote letter (needs session_id)")
    stable_votes: Optional[int] = None
    stable_window: Optional[int] = None
    run_name: str
    threshold: float
    server_ms: float = Field(description="Server time for this request, excluding network")


class HealthResponse(BaseModel):
    status: str
    run_name: str
    threshold: float
    scope: str


class VocabularyResponse(BaseModel):
    scope: str
    letters: List[str]
    unsupported: List[str]


class FeedbackRequest(BaseModel):
    consent: StrictBool = Field(..., description="Must be true. Nothing is saved otherwise.")
    shown_sign: str = Field(..., min_length=1, max_length=1, description="The letter the page showed")
    is_correct: bool
    correct_sign: Optional[str] = Field(None, min_length=1, max_length=1,
                                        description="The letter the person says they showed")


class FeedbackResponse(BaseModel):
    saved: bool
    message: str
