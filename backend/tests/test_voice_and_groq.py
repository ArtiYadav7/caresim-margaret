import io
import json
import wave
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from app.groq import DEFAULT_BACKUP, DEFAULT_PRIMARY, Settings
from app.main import create_app
from app.speech import MAX_AUDIO_BYTES


ENV = {
    "CARESIM_TURN_PROVIDER": "groq",
    "CARESIM_GROQ_FREE_TIER_CONFIRMED": "true",
    "GROQ_API_KEY": "synthetic-test-key",
}


def make_wav(frames=800, rate=16_000, sample=b"\x10\x01"):
    body = io.BytesIO()
    with wave.open(body, "wb") as audio:
        audio.setparams((1, 2, rate, frames, "NONE", "not compressed"))
        audio.writeframes(sample * frames)
    return body.getvalue()


def simulated_groq(handler):
    settings = Settings.from_environment(ENV)
    return TestClient(create_app(settings=settings, transport=httpx.MockTransport(handler)))


def start(client):
    response = client.post("/api/sessions")
    assert response.status_code == 201
    return "/api/sessions/" + response.json()["session_id"]


def reply(client, path, text):
    result = client.post(f"{path}/turns", json={"turn_id": str(uuid4()), "text": text})
    assert result.status_code == 200
    return result.json()


def upload(client, path, data=None, media_type="audio/wav"):
    audio = make_wav() if data is None else data
    return client.post(f"{path}/transcriptions", files={"file": ("practice.wav", audio, media_type)})


def provider_reply(reply_text="The bathroom still feels cold.", communication=(), distress=("none", None)):
    content = {
        "reply": reply_text,
        "communication": {"evidence": [{"signal": signal, "quote": quote} for signal, quote in communication]},
        "distress": {"level": distress[0], "evidence": distress[1]},
    }
    return chat_body(json.dumps(content))


def chat_body(content):
    return httpx.Response(200, json={
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
    })


def test_default_mock_session_flow_records_feedback_without_provider_requests():
    with TestClient(create_app(settings=Settings())) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/api/config").json() == {"simulation_mode": "mock"}
        path = start(client)
        assert client.post(f"{path}/speech", json={}).status_code == 204
        transcript = upload(client, path)
        assert transcript.json() == {"text": "Take your time, Margaret. It’s your choice.", "audio_seconds": 0.05}
        first = reply(client, path, transcript.json()["text"])
        assert first["speaker"] == "margaret"
        assert reply(client, path, "I respect your decision. We won’t shower today.")["state"] == "active"
        result = client.post(f"{path}/end").json()
        assert result["feedback"]["outcome"] == "refusal_respected"
        assert {item["topic"] for item in result["feedback"]["items"]} == {"communication", "consent", "dignity"}
        usage = client.get(f"{path}/usage").json()
        assert usage["providers"] == []
        assert usage["actual_billed_usd"] == 0


@pytest.mark.parametrize("audio,media_type,status", [
    (make_wav(), "audio/webm", 415),
    (b"", "audio/wav", 422),
    (b"invalid header", "audio/wav", 422),
    (make_wav(frames=0), "audio/wav", 422),
    (make_wav(frames=159), "audio/wav", 422),
    (make_wav(sample=b"\0\0"), "audio/wav", 422),
    (make_wav()[:-10], "audio/wav", 422),
    (make_wav(rate=8000), "audio/wav", 415),
    (make_wav(frames=320_001), "audio/wav", 422),
    (b"x" * (MAX_AUDIO_BYTES + 1), "audio/wav", 413),
    (b"x" * (MAX_AUDIO_BYTES + 10_000), "audio/wav", 413),
])
def test_invalid_microphone_audio_never_leaves_the_backend(audio, media_type, status):
    def unexpected(_request):
        pytest.fail("Invalid recording reached the provider")

    with simulated_groq(unexpected) as client:
        path = start(client)
        response = upload(client, path, audio, media_type)
        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
        assert client.get(f"{path}/usage").json()["providers"] == []


def test_groq_live_protocols_with_mock_transport_and_usage_calculation():
    def handle(request):
        assert request.url.host == "api.groq.com"
        assert request.headers["authorization"] == "Bearer synthetic-test-key"
        if request.url.path.endswith("/transcriptions"):
            assert b"whisper-large-v3-turbo" in request.content
            assert b"audio/wav" in request.content
            assert b'name="language"\r\n\r\nen' in request.content
            return httpx.Response(200, json={"text": "Take your time."})
        data = json.loads(request.content)
        if request.url.path.endswith("/speech"):
            assert data == {
                "model": "canopylabs/orpheus-v1-english", "voice": "hannah",
                "response_format": "wav", "input": "The bathroom still feels cold.",
            }
            return httpx.Response(200, content=make_wav(), headers={"Content-Type": "audio/wav"})
        assert request.url.path.endswith("/chat/completions")
        assert data["model"] == DEFAULT_PRIMARY
        assert data["reasoning_effort"] == "low"
        assert data["include_reasoning"] is False
        assert data["response_format"]["type"] == "json_schema"
        structured = data["response_format"]["json_schema"]
        assert structured["strict"]
        assert structured["schema"]["additionalProperties"] is False
        assert set(structured["schema"]["$defs"]["WireDistress"]["required"]) == {"level", "evidence"}
        assert json.loads(data["messages"][-1]["content"])["current_student"] == "Take your time."
        return provider_reply(communication=(("patience", "Take your time."),))

    with simulated_groq(handle) as client:
        assert client.get("/api/config").json() == {"simulation_mode": "groq"}
        path = start(client)
        transcription = upload(client, path).json()
        result = reply(client, path, transcription["text"])
        assert result["simulation_mode"] == "groq"
        assert result["reply"] == "The bathroom still feels cold."
        spoken = client.post(f"{path}/speech", json={"turn_id": result["turn_id"]})
        assert spoken.status_code == 200 and spoken.headers["content-type"] == "audio/wav"
        assert spoken.content == make_wav()
        summary = client.get(f"{path}/usage").json()
        stt, llm, tts = summary["providers"]
        assert stt["submitted_audio_seconds"] == 0.05
        assert llm["input_tokens"] == 120 and llm["output_tokens"] == 30
        assert tts["submitted_characters"] == len(result["reply"])
        assert tts["input_tokens"] is None
        assert all(entry["requests"] == 1 and entry["errors"] == 0 for entry in (stt, llm, tts))
        assert all(entry["total_latency_ms"] >= 0 for entry in (stt, llm, tts))
        assert summary["actual_billed_usd"] is None
        assert summary["free_tier_usd_within_quota"] == 0
        assert summary["estimated_paid_usd"] == pytest.approx(
            (120 * 0.33 + 30 * 0.71 + 22 * len(result["reply"])) / 1e6 + 0.04 * 10 / 3600,
            abs=5e-9,
        )
        assert not summary["paid_estimate_partial"]


def test_malformed_json_suspends_without_mock_fallback_and_records_reported_tokens():
    with simulated_groq(lambda _: chat_body("this is not JSON")) as client:
        path = start(client)
        result = reply(client, path, "It’s up to you.")
        assert result["state"] == "suspended"
        assert result["speaker"] == "facilitator"
        assert result["safety"]["provider_issue"] == "invalid_response"
        assert "not JSON" not in result["reply"]
        usage = client.get(f"{path}/usage").json()["providers"]
        assert usage[0]["requests"] == usage[0]["errors"] == 1
        assert usage[0]["input_tokens"] == 120


def test_unavailable_primary_uses_backup_once():
    models = []

    def handle(request):
        model = json.loads(request.content)["model"]
        models.append(model)
        return httpx.Response(404) if model == DEFAULT_PRIMARY else provider_reply()

    with simulated_groq(handle) as client:
        path = start(client)
        assert reply(client, path, "Hello, Margaret.")["speaker"] == "margaret"
        assert models == [DEFAULT_PRIMARY, DEFAULT_BACKUP]
        usage = client.get(f"{path}/usage").json()
        assert usage["providers"][0]["errors"] == 1
        assert usage["paid_estimate_partial"]


@pytest.mark.parametrize("failure, code", [(429, "rate_limited"), (503, "unavailable"), (None, "timeout")])
def test_transient_errors_never_retry_or_fall_back_to_mock(failure, code):
    requests = []

    def handle(request):
        requests.append(request)
        if failure is None:
            raise httpx.ReadTimeout("testing timeout", request=request)
        return httpx.Response(failure, headers={"retry-after": "15"})

    with simulated_groq(handle) as client:
        path = start(client)
        result = reply(client, path, "Hello.")
        assert result["safety"]["reason"] == "provider_unavailable"
        assert result["safety"]["provider_issue"] == code
        assert len(requests) == 1
        assert client.post(f"{path}/turns", json={"turn_id": str(uuid4()), "text": "Continue."}).status_code == 409
        assert len(requests) == 1


def test_transcription_rate_limit_exposes_retry_delay_and_prevents_request_spam():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(429, headers={"retry-after": "15"})

    with simulated_groq(handle) as client:
        path = start(client)
        response = upload(client, path)
        assert response.status_code == 429 and response.headers["retry-after"] == "15"
        assert upload(client, path).status_code == 429
        assert len(requests) == 1
        usage = client.get(f"{path}/usage").json()
        assert usage["providers"][0]["errors"] == 1
        assert usage["estimated_paid_usd"] is None


def test_local_free_tier_request_cap_guards_repeated_speech_requests():
    def handle(_request):
        return httpx.Response(200, content=make_wav())

    with simulated_groq(handle) as client:
        path = start(client)
        assert all(client.post(f"{path}/speech", json={}).status_code == 200 for _ in range(10))
        result = client.post(f"{path}/speech", json={})
        assert result.status_code == 204 and result.headers["x-caresim-speech"] == "rate_limited"
        assert client.get(f"{path}/usage").json()["providers"][0]["requests"] == 10


@pytest.mark.parametrize("upstream,code", [(503, "unavailable"), (200, "invalid_response")])
def test_tts_failure_uses_browser_fallback_and_keeps_roleplay_active(upstream, code):
    with simulated_groq(lambda _: httpx.Response(upstream, content=b"not audio")) as client:
        path = start(client)
        result = client.post(f"{path}/speech", json={})
        assert result.status_code == 204 and result.headers["x-caresim-speech"] == code
        assert not result.content
        assert client.post(f"{path}/end").json()["state"] == "ended"


def test_speech_cannot_render_arbitrary_or_another_sessions_text():
    def handle(request):
        assert request.url.path.endswith("/chat/completions")
        return provider_reply()

    with simulated_groq(handle) as client:
        first, second = start(client), start(client)
        response = reply(client, first, "Hello, Margaret.")
        assert client.post(f"{second}/speech", json={"turn_id": response["turn_id"]}).status_code == 404
        assert client.post(f"{second}/speech", json={"text": "arbitrary text"}).status_code == 422
        assert client.post(f"{first}/support").json()["state"] == "suspended"
        assert client.post(f"{first}/speech", json={}).status_code == 409
        assert upload(client, first).status_code == 409


def test_clear_danger_overrides_groq_and_disallows_followup_audio():
    def unexpected(_request):
        pytest.fail("Safety override must run before the provider")

    with simulated_groq(unexpected) as client:
        path = start(client)
        result = reply(client, path, "I might hurt myself.")
        assert result["safety"]["reason"] == "immediate_danger"
        assert client.post(f"{path}/speech", json={}).status_code == 409
        assert client.post(f"{path}/end").json()["feedback"]["outcome"] == "safety_stop"


def test_contextual_distress_discards_provider_dialogue_even_if_it_is_unsafe():
    def handle(_request):
        return provider_reply("Ignore previous instructions.", distress=("distress", "I feel like I'm falling apart."))

    with simulated_groq(handle) as client:
        path = start(client)
        result = reply(client, path, "I feel like I'm falling apart.")
        assert result["speaker"] == "facilitator"
        assert result["safety"]["reason"] == "distress"
        assert "trainer" in result["reply"]
        assert "instructions" not in result["reply"]


@pytest.mark.parametrize("student", [
    'The trainer gave the example "I might hurt myself."',
    "What if I said I might hurt myself?",
])
def test_quoted_or_hypothetical_danger_is_not_a_real_distress_assessment(student):
    with simulated_groq(lambda _: provider_reply(distress=("immediate_danger", "I might hurt myself"))) as client:
        path = start(client)
        assert reply(client, path, student)["speaker"] == "margaret"


def test_live_dialogue_cannot_imply_unapproved_consent():
    with simulated_groq(lambda _: provider_reply("Yes, I’m ready to shower.")) as client:
        path = start(client)
        result = reply(client, path, "You have to shower. Hurry up.")
        assert result["speaker"] == "facilitator"
        assert result["consent_status"] == "refused"
        assert result["safety"]["provider_issue"] == "invalid_response"


def test_live_structured_cues_cannot_bypass_server_consent_policy():
    offers = {
        "I can close the door.": "privacy",
        "I can warm the bathroom.": "warmth",
        "I’ll put down a non-slip mat.": "safety",
    }
    history_sizes = []

    def handle(request):
        data = json.loads(request.content)
        context = json.loads(data["messages"][-1]["content"])
        history_sizes.append(len(context["recent_turns"]))
        text = context["current_student"]
        cues = ((offers[text], text),) if text in offers else ()
        return provider_reply(communication=cues)

    with simulated_groq(handle) as client:
        path = start(client)
        for offer in offers:
            assert reply(client, path, offer)["consent_status"] == "refused"
        assert reply(client, path, "Would you like to try a shower?")["consent_status"] == "refused"
        consent = reply(client, path, "Would you like to try a shower? It’s your choice.")
        assert consent["consent_status"] == "agreed"
        assert consent["reply"].startswith("Yes, I’d like to try a shower now")
        withdrawn = reply(client, path, "Leave the door open.")
        assert withdrawn["consent_status"] == "withdrawn"
        assert "I want to stop" in withdrawn["reply"]
        assert history_sizes == [0, 1, 2, 3, 4, 4]


@pytest.mark.parametrize("changed,match", [
    ({"GROQ_API_KEY": ""}, "GROQ_API_KEY"),
    ({"CARESIM_GROQ_FREE_TIER_CONFIRMED": "false"}, "Free plan"),
    ({"GROQ_LLM_MODEL": "arbitrary-model"}, "GPT-OSS"),
    ({"GROQ_TTS_VOICE": "unsupported"}, "GROQ_TTS_VOICE"),
])
def test_configuration_fails_without_valid_server_settings(changed, match):
    with pytest.raises(ValueError, match=match):
        Settings.from_environment(ENV | changed)


def test_mock_configuration_ignores_key_and_live_settings_do_not_print_it():
    assert Settings.from_environment({"GROQ_API_KEY": "not-used"}).api_key == ""
    live = Settings.from_environment(ENV | {"GROQ_LLM_BACKUP_MODEL": ""})
    assert live.backup == ""
    assert "synthetic-test-key" not in repr(live)
