"""Exercise the real LangChain/OpenAI HTTP serialization without network calls."""

import json

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.core.config import Settings
from app.core.errors import (
    ConfigurationError,
    UpstreamTimeout,
    UpstreamUnavailable,
    ValidationFailed,
)
from app.modules.generate_soap import llm_call
from app.modules.generate_soap.parse import parse_soap_markdown

NOTE = """# MEDICAL SOAP NOTE
## S - SUBJECTIVE
Cough for two days.
## O - OBJECTIVE
Temperature 37 C.
## A - ASSESSMENT
Cause uncertain.
## P - PLAN
Rest.
"""


@pytest.fixture(autouse=True)
def configure_key(monkeypatch):
    monkeypatch.setattr(llm_call.settings, "OPENAI_API_KEY", SecretStr("test-only-key"))
    monkeypatch.setattr(llm_call.settings, "OPENAI_MODEL", "gpt-4o-mini")


def stub_transport(monkeypatch, handler):
    def make_model(**kwargs):
        return ChatOpenAI(
            **kwargs,
            base_url="https://api.openai.com/v1",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    monkeypatch.setattr(llm_call, "ChatOpenAI", make_model)


def completion(content=NOTE, finish_reason="stop"):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o-mini-test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        },
    )


def test_sends_authenticated_request_and_returns_soap(monkeypatch):
    calls = []
    payload = {"entities": [{"Text": "cough"}], "icd10": [], "rxnorm": []}

    def handler(request):
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-only-key"
        body = json.loads(request.content)
        assert body["model"] == "gpt-4o-mini"
        assert body["max_completion_tokens"] == llm_call.settings.OPENAI_MAX_TOKENS
        assert body["messages"][0]["role"] == "system"
        assert json.loads(body["messages"][1]["content"]) == {
            "encounter": payload,
            "user_inputs": {"context": "synthetic"},
        }
        return completion()

    stub_transport(monkeypatch, handler)
    result = llm_call.generate_soap_note(payload, user_inputs={"context": "synthetic"})
    assert len(calls) == 1
    assert result["status"] == "SUCCESS"
    assert result["execution_id"] == "chatcmpl-test"
    assert result["agent_name"] == "gpt-4o-mini-test"
    assert result["usage"]["total_tokens"] == 140
    assert all(parse_soap_markdown(result["soap_markdown"]).values())


@pytest.mark.parametrize("payload", ["", "  ", [], {}])
def test_rejects_empty_input(payload):
    with pytest.raises(ValidationFailed):
        llm_call.generate_soap_note(payload)


def test_missing_key_fails_before_request(monkeypatch):
    monkeypatch.setattr(llm_call.settings, "OPENAI_API_KEY", None)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        llm_call.generate_soap_note("Synthetic encounter")


def test_reads_key_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=dotenv-test-key\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.OPENAI_API_KEY.get_secret_value() == "dotenv-test-key"
    assert "dotenv-test-key" not in repr(settings)


def test_timeout_becomes_app_error(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("Synthetic timeout", request=request)

    stub_transport(monkeypatch, handler)
    with pytest.raises(UpstreamTimeout):
        llm_call.generate_soap_note("Synthetic encounter")


def test_provider_error_is_redacted_and_not_retried(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"error": {"message": "sensitive provider detail"}})

    stub_transport(monkeypatch, handler)
    with pytest.raises(UpstreamUnavailable, match="HTTP 429") as exc:
        llm_call.generate_soap_note("Synthetic encounter")
    assert "sensitive" not in exc.value.message
    assert len(calls) == 1


@pytest.mark.parametrize("content,reason", [("", "stop"), (NOTE, "length")])
def test_rejects_empty_or_truncated_output(monkeypatch, content, reason):
    stub_transport(monkeypatch, lambda request: completion(content, reason))
    with pytest.raises(UpstreamUnavailable, match="complete SOAP note"):
        llm_call.generate_soap_note("Synthetic encounter")


@pytest.mark.parametrize(
    "content",
    [
        "Unstructured response",
        NOTE.replace("## S - SUBJECTIVE\n", ""),
        NOTE.replace("## P - PLAN\nRest.", "## P - PLAN"),
    ],
)
def test_rejects_missing_headings_or_empty_sections(monkeypatch, content):
    stub_transport(monkeypatch, lambda request: completion(content))
    with pytest.raises(UpstreamUnavailable, match="missing required sections"):
        llm_call.generate_soap_note("Synthetic encounter")


@pytest.fixture
def api_flow(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.modules.stt.schemas import TranscriptResult
    from app.modules.stt.service import STTService
    from app.schemas.api import SoapNoteOut, SoapSectionOut
    from app.services import pipeline, soap_jobs, soap_store

    payload = {"entities": [{"Text": "cough"}], "icd10": [], "rxnorm": []}
    persisted = []
    soap_jobs.reset_jobs()
    monkeypatch.setattr(llm_call.settings, "AWS_ACCESS_KEY_ID", "test-only")
    monkeypatch.setattr(llm_call.settings, "AWS_SECRET_ACCESS_KEY", "test-only")
    monkeypatch.setattr(pipeline, "build_soap_payload", lambda text: payload)
    monkeypatch.setattr(soap_jobs, "build_soap_payload", lambda text: payload)
    monkeypatch.setattr(soap_jobs, "enqueue", soap_jobs.run_job)
    monkeypatch.setattr(soap_store, "encounter_exists", lambda encounter_id: True)

    def persist(encounter_id, markdown, sections):
        persisted.append(markdown)
        return SoapNoteOut(
            id="test-note",
            status="needs_physician_review",
            soap_markdown=markdown,
            sections=[SoapSectionOut(**section) for section in sections],
        )

    monkeypatch.setattr(soap_store, "persist_soap_note", persist)

    async def transcribe_upload(self, **kwargs):
        return TranscriptResult(text="Synthetic cough encounter", language="en")

    monkeypatch.setattr(STTService, "transcribe_upload", transcribe_upload)
    yield TestClient(app), payload, persisted
    soap_jobs.reset_jobs()


@pytest.mark.parametrize(
    "endpoint",
    [
        "/soap/generate",
        "/pipeline",
        "/pipeline/upload",
        "/soap/create",
    ],
)
def test_routes_use_openai_and_preserve_response_contract(monkeypatch, api_flow, endpoint):
    client, payload, persisted = api_flow
    calls = []

    def handler(request):
        calls.append(request)
        body = json.loads(request.content)
        assert json.loads(body["messages"][1]["content"])["encounter"] == (
            payload["entities"] if endpoint == "/soap/generate" else payload
        )
        return completion()

    stub_transport(monkeypatch, handler)
    request_body = (
        {"entities": payload["entities"]}
        if endpoint == "/soap/generate"
        else {"transcript": "Synthetic cough encounter"}
    )
    if endpoint == "/pipeline/upload":
        response = client.post(
            f"/api/v1{endpoint}",
            files={"file": ("synthetic.wav", b"synthetic-audio", "audio/wav")},
        )
    else:
        response = client.post(f"/api/v1{endpoint}", json=request_body)
    assert response.status_code == (202 if endpoint == "/soap/create" else 200)
    assert len(calls) == 1
    body = response.json()
    if endpoint == "/soap/create":
        assert body["status"] == "done"
        assert body["soap_note"]["status"] == "needs_physician_review"
        assert persisted == [NOTE.strip()]
        assert client.get(f"/api/v1/soap/jobs/{body['soap_job_id']}").json()["status"] == "done"
    else:
        body = body["soap"] if endpoint.startswith("/pipeline") else body
        assert body["status"] == "SUCCESS"
        assert body["agent_name"] == "gpt-4o-mini-test"
        assert body["soap_markdown"] == NOTE.strip()
    assert body["execution_id"] == "chatcmpl-test"


@pytest.mark.parametrize("failure", ["timeout", "api_error", "invalid_note"])
def test_failed_job_does_not_persist_note(monkeypatch, api_flow, failure):
    client, _, persisted = api_flow

    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("Synthetic timeout", request=request)
        if failure == "api_error":
            return httpx.Response(500, json={"error": {"message": "Synthetic error"}})
        return completion("Missing SOAP sections")

    stub_transport(monkeypatch, handler)
    response = client.post("/api/v1/soap/create", json={"transcript": "Synthetic encounter"})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "failed"
    assert body["soap_note"] is None
    assert persisted == []
    assert body["error"]["code"] == (
        "upstream_timeout" if failure == "timeout" else "upstream_unavailable"
    )
    assert next(step for step in body["steps"] if step["id"] == "generating")["status"] == "failed"


def test_create_requires_openai_key_before_starting_job(monkeypatch, api_flow):
    client, _, persisted = api_flow
    monkeypatch.setattr(llm_call.settings, "OPENAI_API_KEY", None)
    response = client.post("/api/v1/soap/create", json={"transcript": "Synthetic encounter"})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]
    assert persisted == []
