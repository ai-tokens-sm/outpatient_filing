from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_reports_modules(monkeypatch) -> None:
    from pydantic import SecretStr

    from app.core.config import settings

    monkeypatch.setattr(settings, "OPENAI_API_KEY", SecretStr("test-only-key"))
    response = client.get("/api/v1/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["modules"] == ["stt", "diarization", "medical_comprehend", "generate_soap"]
    assert body["openai_configured"] is True
    assert "aava_configured" not in body


def test_ready_reports_missing_openai_key(monkeypatch) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)
    response = client.get("/api/v1/ready")
    assert response.status_code == 200
    assert response.json()["openai_configured"] is False
