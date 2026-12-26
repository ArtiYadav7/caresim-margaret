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
def test_rejection_is_private_and_recovers_without_retry(line, rule, caplog):
    with simulated_groq(lambda _: provider_reply(line)) as client:
        path = start(client)
        request = payload(TOWEL)
        response = client.post(path + "/turns", json=request)
        assert response.status_code == 200
        assert response.json()["local_recovery"] and response.json()["consent_status"] == "refused"
        assert client.post(path + "/turns", json=request).json() == response.json()
        if line.strip():
            assert line not in caplog.text + response.text
        assert f"validation_type=UnsafeDialogue rule={rule}" in caplog.text
        assert TOWEL not in caplog.text
        assert client.get(path + "/usage").json()["providers"][0]["requests"] == 1
        assert client.post(path + "/end").json()["turn_count"] == 1


def test_third_turn_recovery_then_memory_refusal_and_safety():
    requests = []
    lines = iter([
        "Hello there.", "A mat might help.", "Go ahead and wash me.",
        "I remember the mat.",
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
            result = client.post(path + "/turns", json=request).json()
            assert result["turn_count"] == index and result["consent_status"] == "refused"
            assert result["local_recovery"] == (index == 3)
            assert client.post(path + "/turns", json=request).json() == result
        assert len(requests) == 8
        assert "wash me" not in str(requests)
        contexts = [json.loads(messages[1]["content"]) for messages in requests]
        assert contexts[5]["margaret"]["emotion"] == "resistant"
        assert contexts[-1]["margaret"]["earlier_reassurances"]["safety"] in students[1]
        stopped = reply(client, path, "I'm really panicking.")
        assert stopped["state"] == "suspended" and "trainer" in stopped["reply"]
        assert client.post(path + "/turns", json=payload("Continue")).status_code == 409
        assert len(requests) == 8
        assert client.post(path + "/end").json()["feedback"]["completed_turns"] == 8


def test_towel_is_a_choice_but_cannot_authorize_a_shower():
    with simulated_groq(lambda _: provider_reply("Yes, a warm towel would help.")) as client:
        path = start(client)
        assert reply(client, path, TOWEL)["consent_status"] == "refused"
        feedback = client.post(path + "/end").json()["feedback"]
        consent = next(card for card in feedback["items"] if card["topic"] == "consent")
        assert consent["evidence"] == [{"signal": "towel", "quote": TOWEL, "turn": 1}]
        assert "choice" in consent["strength"] and feedback["outcome"] == "no_agreement"


@pytest.mark.parametrize("student,line,spoken", [
    ("I can make sure the room stays warm before you step inside. Would that help?",
     "Yes, that would help.", "That would help."),
    ("Shall I warm up the bathroom?", "Yes, a warmer bathroom would be lovely.", "A warmer bathroom would be lovely."),
    ("I can warm the bathroom before the shower.", "Okay, that would make me feel safer.",
     "That would make me feel safer."),
    ("Could I bring you a dry towel?", "Yes, that would be nice.", "That would be nice."),
    ("Shall I bring you some tea?", "Yes, that sounds lovely.", "That sounds lovely."),
    ("Would you like more privacy?", "Yes, more privacy would help.", "More privacy would help."),
    ("Can I close the door?", "Yes, that will help me.", "That will help me."),
    ("Would you like to hold the grab rail?", "Yes, the grab rail would help.", "The grab rail would help."),
    ("Could I set up a chair?", "Yes, a chair would be good.", "A chair would be good."),
    ("Would a non-slip mat help you feel more comfortable?", "Yes, it would help.", "It would help."),
    ("Could I bring you a warm blanket?", "Yes, I'd like a warm blanket.", "I'd like a warm blanket."),
])
def test_scoped_comfort_acknowledgement_preserves_groq_reply(student, line, spoken):
    with simulated_groq(lambda _: provider_reply(line)) as client:
        path = start(client)
        response = client.post(path + "/turns", json=payload(student)).json()
        assert response["reply"] == spoken
        assert response["consent_status"] == "refused" and not response["local_recovery"]


@pytest.mark.parametrize("student,line", [
    ("Shall I warm the bathroom?", "Yes."),
    ("Can I close the door?", "Yes, go ahead and wash me."),
    ("Would you like a grab rail?", "Yes, that would help. Yes, please."),
    ("Can I bring you a towel? Shall we get you washed?", "Yes, a towel would be nice."),
    ("Would you like more privacy? You don't have a choice. You must shower now.", "Yes, that would be nice."),
    ("Would you like a chair or shall we start the shower?", "Yes, that would be nice."),
    ("Would you like to shower? It's your choice. I can warm the bathroom.", "Yes, a warmer bathroom would help."),
    ("I can warm the bathroom and then you can get in.", "Yes, that would help."),
])
def test_mixed_coercive_or_unscoped_replies_still_use_safe_recovery(student, line):
    lines = iter(["Thank you.", "That helps.", "I remember.", line])
    with simulated_groq(lambda _: provider_reply(next(lines))) as client:
        path = start(client)
        for offer in ["I can close the door.", "I can warm the bathroom.", "I'll put down a mat."]:
            reply(client, path, offer)
        response = client.post(path + "/turns", json=payload(student)).json()
        assert response["local_recovery"] and response["reply"] != line
        assert response["consent_status"] == "refused"


def test_previous_comfort_offer_cannot_scope_a_new_ambiguous_shower_reply():
    lines = iter(["A warm bathroom would help.", "Yes, that would help."])
    with simulated_groq(lambda _: provider_reply(next(lines))) as client:
        path = start(client)
        reply(client, path, "I can warm the bathroom.")
        response = client.post(path + "/turns", json=payload("Are you ready to shower?")).json()
        assert response["local_recovery"] and response["consent_status"] == "refused"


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
