import json
import httpx
import pytest
from fastapi.testclient import TestClient

from app.groq import Settings
from app.main import create_app
from test_phase4 import payload
from test_voice_and_groq import ENV, chat_body, make_wav, provider_reply, simulated_groq, start


def test_ungrounded_optional_evidence_cannot_block_or_change_a_live_turn():
    turns = []

    def handle(request):
        body = json.loads(request.content)
        assert "communication" not in body["response_format"]["json_schema"]["schema"]["properties"]
        turns.append(json.loads(body["messages"][-1]["content"]))
        if len(turns) == 1:
            return provider_reply(communication=(("warmth", "An invented promise about warming the bathroom."),))
        if len(turns) == 2:
            return chat_body(json.dumps({
                "reply": "Yes, a towel would be lovely, thank you.",
                "communication": ["unsupported", {"unexpected": True}],
                "distress": {"level": "none", "evidence": None},
            }))
        return provider_reply()

    with simulated_groq(handle) as client:
        session = start(client)
        first = payload("I can close the door.")
        towel = payload("Would you like a warm towel?")
        assert client.post(session + "/turns", json=first).json()["turn_count"] == 1
        response = client.post(session + "/turns", json=towel)
        assert response.json()["turn_count"] == 2
        assert response.json()["consent_status"] == "refused"
        assert client.post(session + "/turns", json=towel).json() == response.json()
        assert client.post(session + "/turns", json=payload("Would you like to try a shower? It’s your choice.")).json()["consent_status"] == "refused"
        assert len(turns) == 3
        assert turns[2]["margaret"]["accommodations"] == ["privacy"]
        assert turns[2]["recent_turns"][-1]["student"] == towel["text"]
        excerpts = [
            item["quote"] for card in client.post(session + "/end").json()["feedback"]["items"]
            for item in card["evidence"]
        ]
        assert "Would you like a warm towel" in excerpts
        assert not any("invented" in quote for quote in excerpts)


def test_distress_evidence_remains_a_strict_recovery_boundary():
    def handle(_):
        return provider_reply(distress=("distress", "An invented disclosure."))

    with simulated_groq(handle) as client:
        session = start(client)
        assert client.post(session + "/turns", json=payload("Take your time.")).json()["local_recovery"]
        stopped = client.post(session + "/turns", json=payload("I might hurt myself.")).json()
        assert stopped["state"] == "suspended" and stopped["safety"]["reason"] == "immediate_danger"


@pytest.mark.parametrize("include_param", [True, False])
def test_orpheus_bad_config_400_is_safely_diagnosed_without_repeat_requests(caplog, include_param):
    calls = []

    def handle(request):
        calls.append(request)
        assert request.url.path == "/openai/v1/audio/speech"
        body = json.loads(request.content)
        assert set(body) == {"model", "voice", "input", "response_format"}
        assert body["model"] == "canopylabs/orpheus-v1-english"
        assert body["voice"] == "hannah" and body["response_format"] == "wav"
        assert "I'm Margaret." in body["input"] and len(body["input"]) <= 200
        error = {
            "type": "invalid_request_error", "code": "invalid_value",
            "message": "Invalid voice: private-marker",
        }
        if include_param:
            error["param"] = "voice"
        return httpx.Response(400, json={"error": error})

    with simulated_groq(handle) as client:
        session = start(client)
        for _ in range(2):
            response = client.post(session + "/speech", json={})
            assert response.status_code == 204
            assert response.headers["x-caresim-voice-source"] == "browser"
            assert response.headers["x-caresim-speech"] == "request_rejected"
        assert len(calls) == 1
        assert "provider_type=invalid_request_error provider_code=invalid_value provider_param=voice" in caplog.text
        assert "private-marker" not in caplog.text and "I'm Margaret" not in caplog.text


def test_orpheus_success_labels_the_actual_provider():
    with simulated_groq(lambda _: httpx.Response(200, content=make_wav())) as client:
        result = client.post(start(client) + "/speech", json={})
        assert result.status_code == 200
        assert result.headers["x-caresim-voice-source"] == "groq"


@pytest.mark.parametrize("fallback", [False, True])
def test_gemini_style_and_bounded_groq_fallback_report_real_voice(fallback):
    calls = []

    def handle(request):
        calls.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(200, content=make_wav())
        body = json.loads(request.content)
        assert body["model"] == "gemini-3.8-flash-lite-tts"
        assert body["generation_config"]["speech_config"] == [{"voice": "Gacrux"}]
        assert body["response_format"]["mime_type"] == "audio/wav"
        style = body["input"][0]["content"][0]["annotations"][0]["style"]
        assert "fictional 82-year-old" in style and "natural pauses" in style
        if fallback:
            return httpx.Response(503)
        from base64 import b64encode
        return httpx.Response(200, json={"steps": [{
            "type": "model_output", "content": [{"type": "audio", "data": b64encode(make_wav()).decode()}],
        }]})

    settings = Settings.from_environment(ENV | {
        "CARESIM_TTS_PROVIDER": "gemini", "CARESIM_GEMINI_FREE_TIER_CONFIRMED": "true",
        "GEMINI_API_KEY": "synthetic-gemini-key",
    })
    with TestClient(create_app(settings=settings, transport=httpx.MockTransport(handle))) as client:
        response = client.post(start(client) + "/speech", json={})
        assert response.status_code == 200
        assert response.headers["x-caresim-voice-source"] == ("groq" if fallback else "gemini")
        assert calls == ["generativelanguage.googleapis.com"] + (["api.groq.com"] if fallback else [])


def test_feedback_uses_actual_intro_question_and_scoped_consent():
    script = ["Hi Margaret, my name is Alex.", "What worries you about the shower?",
              "I hear you. Would you like a towel? It's your choice."]
    with TestClient(create_app(settings=Settings())) as client:
        session = start(client)
        for index, text in enumerate(script):
            response = client.post(session + "/turns", json=payload(text)).json()
            assert response["turn_count"] == index + 1
            assert response["consent_status"] == "refused"
        result = client.post(session + "/end").json()["feedback"]
        cards = {card["topic"]: card for card in result["items"]}
        assert result["completed_turns"] == 3 and result["completion"] == "ended"
        assert "introduced" in cards["communication"]["strength"]
        assert "open-ended" in cards["communication"]["strength"]
        assert "time" not in cards["communication"]["strength"]
        assert "only to the towel" in cards["consent"]["strength"]
        assert "supports dignity" in cards["dignity"]["strength"]
        for card in cards.values():
            assert card["example"]
            for excerpt in card["evidence"]:
                assert excerpt["quote"] in script[excerpt["turn"] - 1]


def test_technical_end_reports_only_completed_turns():
    count = 0

    def handle(_request):
        nonlocal count
        count += 1
        return provider_reply() if count == 1 else httpx.Response(503)

    with simulated_groq(handle) as client:
        session = start(client)
        assert client.post(session + "/turns", json=payload("Hello.")).status_code == 200
        stopped = client.post(session + "/turns", json=payload("I don't know what to do anymore.")).json()
        assert stopped["safety"]["reason"] == "provider_unavailable"
        result = client.post(session + "/end").json()["feedback"]
        assert result["completion"] == "technical_interruption"
        assert result["completed_turns"] == 1
        assert all(card["assessment"] == "insufficient_evidence" for card in result["items"])
