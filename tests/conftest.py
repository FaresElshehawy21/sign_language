import pytest
from mlops import feedback_store, monitor


@pytest.fixture(autouse=True)
def isolate_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "LOG_PATH", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(feedback_store, "FEEDBACK_PATH", tmp_path / "feedback.jsonl")