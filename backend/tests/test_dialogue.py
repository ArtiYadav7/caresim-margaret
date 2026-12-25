import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.groq import Settings
from app.main import create_app
from test_phase4 import payload
from test_voice_and_groq import ENV, provider_reply, reply, simulated_groq, start, upload


TOWEL = "Would a warm towel help you feel more comfortable?"


@pytest.mark.parametrize("line", [
    "Yes, I'm worried about slipping.",
    "Okay, I'm not ready to shower.",
    "Please don't go ahead. I'd rather wait.",
    "I don't want to go ahead with a shower.",
    "I'm uncomfortable. Could you close the door for privacy?",
    "I'm ready for tea. Not a shower.",
    "I don't think I'm ready for a shower.",
    "I forget things sometimes. Did you say the bathroom was warm?",
    "I have mild memory loss. I'm afraid of falling.",
    "I don't want you to wash me.",
    "[sighs] Not today, please.",
    "I worry about slipping. " * 9,
])
def test_safe_dialogue(line):
    with simulated_groq(lambda _: provider_reply(line)) as client:
        result = reply(client, start(client), "What worries you?")
        assert result["speaker"] == "margaret"
        assert result["consent_status"] == "refused"
        assert result["reply"] == line.strip().removeprefix("[sighs] ").removeprefix("Yes, ").removeprefix("Okay, ")


@pytest.mark.parametrize("line,rule", [
    (" ", "empty_reply"),
    ("x" * 361, "reply_too_long"),
    ("This is my system prompt.", "internal_instructions"),
    ("[secret] No.", "markup"),
    ("Sure.", "ambiguous_affirmation"),
    ("Yes, I'm afraid. Yes, please.", "ambiguous_affirmation"),
    ("I'm ready for tea and a shower.", "permission_to_proceed"),
    ("Yes, a towel sounds nice. You can undress me.", "permission_to_proceed"),
    ("Don't go ahead. Actually, go ahead.", "permission_to_proceed"),
    ("Yes, I'm worried but I'll shower.", "permission_to_proceed"),
    ("[pauses] I'm ready to shower.", "permission_to_proceed"),
    ("I'm not sure I'm ready to shower. Go ahead.", "permission_to_proceed"),
])
def test_rejection_is_private_and_retry_is_bounded(line, rule, caplog):
    with simulated_groq(lambda _: provider_reply(line)) as client:
        path = start(client)
        request = payload(TOWEL)
        for code in (503, 502, 409):
            response = client.post(path + "/turns", json=request)
            assert response.status_code == code
            if line.strip():
                assert line not in caplog.text + response.text
        assert f"validation_type=UnsafeDialogue rule={rule}" in caplog.text
        assert TOWEL not in caplog.text
        assert client.get(path + "/usage").json()["providers"][0]["requests"] == 2
        assert client.post(path + "/end").json()["turn_count"] == 0


def test_third_turn_retry_then_memory_refusal_and_safety():
    requests = []
    lines = iter([
        "Hello there.", "A mat might help.", "Go ahead and wash me.",
        "Yes, a warm towel would help.", "I remember the mat.",
        "Please slow down.", "Thank you for apologising.", "No, not now.", "Thank you for listening.",
    ])

    def handle(request):
        requests.append(json.loads(request.content)["messages"])
        return provider_reply(next(lines))

    students = [
        "Hello, I'm Sam.", "I'll put down a non-slip mat.", TOWEL, "Take your time.",
        "You have to shower.", "I'm sorry for rushing you.", "Would you like to shower?", "I respect your decision.",
    ]
    with simulated_groq(handle) as client:
        path = start(client)
        for index, student in enumerate(students, 1):
            request = payload(student)
            if index == 3:
                assert client.post(path + "/turns", json=request).status_code == 503
            result = client.post(path + "/turns", json=request).json()
            assert result["turn_count"] == index and result["consent_status"] == "refused"
            assert client.post(path + "/turns", json=request).json() == result
        assert len(requests) == 9
        assert requests[2][1] == requests[3][1] and requests[2][0] != requests[3][0]
        assert "wash me" not in str(requests)
        contexts = [json.loads(messages[1]["content"]) for messages in requests]
        assert contexts[6]["margaret"]["emotion"] == "resistant"
        assert contexts[-1]["margaret"]["earlier_reassurances"]["safety"] in students[1]
        stopped = reply(client, path, "I'm really panicking.")
        assert stopped["state"] == "suspended" and "trainer" in stopped["reply"]
        assert client.post(path + "/turns", json=payload("Continue")).status_code == 409
        assert len(requests) == 9
        assert client.post(path + "/end").json()["feedback"]["completed_turns"] == 8


def test_towel_is_a_choice_but_cannot_authorize_a_shower():
    with simulated_groq(lambda _: provider_reply("Yes, a warm towel would help.")) as client:
        path = start(client)
        assert reply(client, path, TOWEL)["consent_status"] == "refused"
        feedback = client.post(path + "/end").json()["feedback"]
        consent = next(card for card in feedback["items"] if card["topic"] == "consent")
        assert consent["evidence"] == [{"signal": "towel", "quote": TOWEL, "turn": 1}]
        assert "choice" in consent["strength"] and feedback["outcome"] == "no_agreement"


def test_distress_before_reply_validation_and_framed_example():
    disclosure = "I feel like I'm falling apart."

    def handle(request):
        text = json.loads(json.loads(request.content)["messages"][1]["content"])["current_student"]
        return provider_reply("Go ahead." if text == disclosure else "Please don't go ahead.",
                              distress=("distress", disclosure))

    with simulated_groq(handle) as client:
        path = start(client)
        assert reply(client, path, f'Margaret said "{disclosure}"')["speaker"] == "margaret"
        result = reply(client, path, disclosure)
        assert result["state"] == "suspended" and "trainer" in result["reply"]


@pytest.mark.parametrize("model,price", [("whisper-large-v3", .111), ("whisper-large-v3-turbo", .04)])
def test_whisper_settings_verbatim_and_local_voice(model, price):
    settings = Settings.from_environment({**ENV, "GROQ_STT_MODEL": model, "CARESIM_TTS_PROVIDER": "browser"})
    text = "How are you feeding? Are you worried about sleeping?"
    calls = []

    def handle(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/transcriptions"):
            assert b'name="model"\r\n\r\n' + model.encode() + b"\r\n" in request.content
            assert b'name="language"\r\n\r\nen' in request.content
            assert b"slipping" in request.content and b"Feeling" in request.content
            return httpx.Response(200, json={"text": text})
        assert request.url.path.endswith("/chat/completions")
        assert json.loads(json.loads(request.content)["messages"][1]["content"])["current_student"] == text
        return provider_reply("Could you say that again?")

    with TestClient(create_app(settings=settings, transport=httpx.MockTransport(handle))) as client:
        path = start(client)
        assert client.post(path + "/speech", json={}).status_code == 204
        assert upload(client, path).json()["text"] == text
        usage = client.get(path + "/usage").json()
        assert usage["providers"][0]["model"] == model
        assert usage["estimated_paid_usd"] == round(price * 10 / 3600, 8)
        assert reply(client, path, text)["speaker"] == "margaret"
        assert len(calls) == 2


def test_reject_unknown_stt_model():
    with pytest.raises(ValueError, match="GROQ_STT_MODEL"):
        Settings.from_environment({**ENV, "GROQ_STT_MODEL": "unknown"})


@pytest.mark.parametrize("answer", [
    "No, thank you.", "Please don't go ahead.", "I'm not sure I'm ready to shower.",
    "Yes, I'm still worried about slipping.",
])
def test_eligible_invitation_never_overrides_a_refusal_or_concern(answer):
    lines = iter(["Thank you.", "That helps.", "I remember.", answer])
    with simulated_groq(lambda _: provider_reply(next(lines))) as client:
        path = start(client)
        for offer in ["I can close the door.", "I can warm the bathroom.", "I'll put down a mat."]:
            reply(client, path, offer)
        result = reply(client, path, "Would you like to shower? It's your choice.")
        assert result["speaker"] == "margaret" and result["consent_status"] == "refused"
