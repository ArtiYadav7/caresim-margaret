from base64 import b64encode
import json
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from app.groq import Settings, STT_PROMPT
from app.main import create_app
from test_voice_and_groq import ENV, chat_body, make_wav, provider_reply, simulated_groq, start, upload


def payload(text):
    return {"turn_id": str(uuid4()), "text": text, "recoverable": True}


@pytest.mark.parametrize("failure_kind", ["malformed", "unexpected", "timeout"])
def test_second_turn_recovery_preserves_history_and_retry_is_idempotent(failure_kind, caplog):
    calls = []
    first = payload("I can close the door.")
    second = payload("We can wait.")

    def handle(request):
        body = json.loads(request.content)
        context = json.loads(body["messages"][-1]["content"])
        calls.append(context)
        if len(calls) == 1:
            return provider_reply(communication=(("privacy", first["text"]),))
        if len(calls) == 2:
            if failure_kind == "malformed":
                return chat_body("not-json-private-marker")
            if failure_kind == "timeout":
                raise httpx.ReadTimeout("private-marker", request=request)
            raise RuntimeError("private-marker")
        return provider_reply(communication=(("patience", second["text"]),))

    with simulated_groq(handle) as client:
        path = start(client) + "/turns"
        assert client.post(path, json=first).json()["turn_count"] == 1
        failed = client.post(path, json=second)
        assert failed.status_code == 503
        assert failed.json()["detail"]["code"] == "turn_retry_available"
        assert client.post(path, json=payload("I changed my draft.")).status_code == 409
        assert client.post(path, json={**second, "text": "Edited draft."}).status_code == 409
        response = client.post(path, json=second)
        assert response.json()["turn_count"] == 2
        assert client.post(path, json=second).json() == response.json()
        assert len(calls) == 3
        assert calls[1] == calls[2]
        assert calls[-1]["recent_turns"][0]["student"] == first["text"]
        assert "private-marker" not in caplog.text and first["text"] not in caplog.text
        assert "validation_type=" in caplog.text


def test_retry_exhaustion_blocks_roleplay_but_preserves_feedback():
    calls = []

    def handle(request):
        calls.append(request)
        return provider_reply() if len(calls) == 1 else chat_body("{")

    with simulated_groq(handle) as client:
        path = start(client)
        assert client.post(path + "/turns", json=payload("Hello.")).status_code == 200
        second = payload("Take your time.")
        assert client.post(path + "/turns", json=second).status_code == 503
        assert client.post(path + "/turns", json=second).json()["detail"]["code"] == "retry_exhausted"
        assert client.post(path + "/turns", json=second).status_code == 409
        assert client.post(path + "/end").json()["turn_count"] == 1
        assert len(calls) == 3


def test_safety_can_interrupt_a_turn_awaiting_retry():
    with simulated_groq(lambda _: chat_body("{")) as client:
        path = start(client)
        assert client.post(path + "/turns", json=payload("Take your time.")).status_code == 503
        stopped = client.post(path + "/turns", json=payload("I might hurt myself.")).json()
        assert stopped["state"] == "suspended" and stopped["safety"]["reason"] == "immediate_danger"


def test_asr_prompt_is_static_and_returned_text_is_editable_before_any_turn():
    def handle(request):
        assert request.url.path.endswith("/transcriptions")
        assert STT_PROMPT.encode() in request.content
        return httpx.Response(200, json={"text": "Hi my girl."})

    with simulated_groq(handle) as client:
        path = start(client)
        assert upload(client, path).json()["text"] == "Hi my girl."
        assert client.post(path + "/end").json()["turn_count"] == 0


def test_silence_and_empty_transcription_get_text_fallback():
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"text": " "})

    with simulated_groq(handle) as client:
        path = start(client)
        assert upload(client, path, make_wav(sample=b"\x01\x00")).status_code == 422
        assert not calls
        assert upload(client, path).json()["detail"]["code"] == "no_transcript"


def test_clear_danger_in_transcription_suspends_before_review_or_llm():
    with simulated_groq(lambda _: httpx.Response(200, json={"text": "I might hurt myself."})) as client:
        path = start(client)
        result = upload(client, path).json()
        assert result["state"] == "suspended" and "text" not in result
        assert result["safety"]["reason"] == "immediate_danger"
        assert client.post(path + "/turns", json=payload("Continue.")).status_code == 409


@pytest.mark.parametrize("status", [200, 429])
def test_optional_gemini_tts_is_stateless_and_falls_back_safely(status):
    wav = make_wav()

    def handle(request):
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "synthetic-gemini-key"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["store"] is False
        assert body["model"] == "gemini-3.8-flash-lite-tts"
        assert body["generation_config"]["speech_config"] == [{"voice": "Gacrux"}]
        return httpx.Response(status, json={"steps": [{"type": "model_output", "content": [
            {"type": "audio", "data": b64encode(wav).decode()},
        ]}]})

    settings = Settings.from_environment(ENV | {
        "CARESIM_TTS_PROVIDER": "gemini", "CARESIM_GEMINI_FREE_TIER_CONFIRMED": "true",
        "GEMINI_API_KEY": "synthetic-gemini-key",
    })
    with TestClient(create_app(settings=settings, transport=httpx.MockTransport(handle))) as client:
        assert client.get("/api/config").json()["tts_provider"] == "gemini"
        path = start(client)
        speech = client.post(path + "/speech", json={})
        assert (speech.status_code, speech.content) == ((200, wav) if status == 200 else (204, b""))
        usage = client.get(path + "/usage").json()
        assert usage["providers"][0]["requests"] == 1
        assert usage["paid_estimate_partial"]
