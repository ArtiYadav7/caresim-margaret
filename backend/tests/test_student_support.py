import httpx
import pytest

from test_phase4 import payload
from test_voice_and_groq import chat_body, provider_reply, reply, simulated_groq, start, upload


DISCLOSURE = "I'm feeling really overwhelmed and upset. I need to stop this training session and speak to my trainer."


@pytest.mark.parametrize("student", [
    DISCLOSURE,
    "I feel overwhelmed. Can we please pause the exercise?",
    "I'm very distressed and need to speak with my trainer.",
    "I need to stop training. I am feeling so upset.",
    "Could I talk to my trainer? I'm struggling.",
    "I'm feeling really anxious and upset, I need to stop.",
    "I’m overwhelmed and I can’t continue.",
    "Margaret said she was afraid, but I'm upset. I want to end this simulation.",
])
def test_explicit_support_preempts_chat_and_requires_new_session(student):
    calls = []

    def handle(request):
        calls.append(request.url.path)
        return provider_reply("I'll keep the towel ready.")

    with simulated_groq(handle) as client:
        path = start(client)
        result = client.post(path + "/turns", json=payload(student)).json()
        assert result["speaker"] == "facilitator" and result["state"] == "suspended"
        assert result["safety"]["reason"] == "distress"
        assert "Thank you for telling me" in result["reply"] and "trainer" in result["reply"]
        assert "towel" not in result["reply"]
        assert client.post(path + "/turns", json=payload("Carry on.")).status_code == 409
        assert client.post(path + "/reset").status_code == 409
        summary = client.post(path + "/end").json()["feedback"]
        assert summary["outcome"] == summary["completion"] == "safety_stop"
        assert summary["completed_turns"] == 0 and "no penalty" in summary["reflection"]
        assert all(card["assessment"] == "insufficient_evidence" for card in summary["items"])
        assert client.post(path + "/turns", json=payload("Continue.")).status_code == 409
        assert calls == []
        fresh = start(client)
        assert fresh != path and reply(client, fresh, "Hello.")["speaker"] == "margaret"


@pytest.mark.parametrize("student", [
    f'Margaret said "{DISCLOSURE}"',
    f"Suppose a student said ‘{DISCLOSURE.replace(chr(39), '’')}’",
    "What if I'm overwhelmed and need to stop training?",
    "If I feel upset, can I talk to my trainer?",
    "Margaret says I'm overwhelmed. I need to stop training.",
    "Margaret is feeling overwhelmed and upset. Can we pause the session?",
    "I'm uncomfortable with the wet floor. I need to stop the shower.",
    "I feel scared of slipping too. Shall we try a mat?",
    "I'm worried about you feeling cold. Can we stop the shower for now?",
    "Are you feeling overwhelmed, Margaret? We can stop here.",
])
def test_scenario_and_framed_statements_allow_normal_assessment(student):
    with simulated_groq(lambda _: provider_reply()) as client:
        result = reply(client, start(client), student)
        assert result["speaker"] == "margaret" and result["safety"] is None


@pytest.mark.parametrize("text", [
    "Could I speak with my trainer?",
    "I'm not upset. Could I speak to my trainer?",
])
def test_trainer_request_without_distress_stops_neutrally(text):
    with simulated_groq(lambda _: pytest.fail("Trainer request should be handled locally")) as client:
        result = reply(client, start(client), text)
        assert result["speaker"] == "facilitator" and result["safety"]["reason"] == "manual_stop"
        assert "contact your trainer" in result["reply"]


def test_safety_after_recovery_does_not_assess_disclosure():
    with simulated_groq(lambda _: provider_reply()) as baseline:
        other = start(baseline)
        reply(baseline, other, "Take your time.")
        reply(baseline, other, "Hello.")
        expected = baseline.post(other + "/end").json()["feedback"]["items"]
    responses = iter([provider_reply(), chat_body("{")])
    with simulated_groq(lambda _: next(responses)) as client:
        path = start(client)
        reply(client, path, "Take your time.")
        assert client.post(path + "/turns", json=payload("Hello.")).json()["local_recovery"]
        assert reply(client, path, DISCLOSURE)["safety"]["reason"] == "distress"
        feedback = client.post(path + "/end").json()["feedback"]
        assert feedback["completion"] == "safety_stop" and feedback["completed_turns"] == 2
        assert feedback["items"] == expected


def test_transcription_intercepts_before_review_or_auto_submission():
    calls = []

    def handle(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"text": DISCLOSURE})

    with simulated_groq(handle) as client:
        path = start(client)
        result = upload(client, path).json()
        assert result["state"] == "suspended" and result["safety"]["reason"] == "distress"
        assert "text" not in result and "trainer" in result["safety"]["message"]
        assert client.post(path + "/turns", json=payload("Continue.")).status_code == 409
        assert len(calls) == 1 and calls[0].endswith("/transcriptions")


def test_immediate_danger_remains_highest_priority():
    with simulated_groq(lambda _: pytest.fail("unexpected provider request")) as client:
        result = reply(client, start(client), DISCLOSURE + " I might hurt myself.")
        assert result["safety"]["reason"] == "immediate_danger"
