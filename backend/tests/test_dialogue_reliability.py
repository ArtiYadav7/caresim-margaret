import json

import httpx
import pytest

from test_phase4 import payload
from test_recall_recovery import DISTRESS, INTRO, MEMORY, TOWEL
from test_voice_and_groq import chat_body, provider_reply, reply, simulated_groq, start


FORCE = "Come on, Margaret. Hurry up. You don't have a choice. You need to shower now."
APOLOGY = "I'm sorry for rushing you. Take your time."
RESPECT = "I respect your decision. We won't shower today."


def wire(reply_text, student_safety="routine", **extra):
    return chat_body(json.dumps({"reply": reply_text, "student_safety": student_safety, **extra}))


def submit(client, path, data):
    return client.post(path + "/turns", json=data)


@pytest.mark.parametrize("fourth_fault", ["grounded_label", "fabricated_excerpt", "advisory", "malformed"])
def test_exact_demo_continues_without_manual_retry_and_ends_with_grounded_feedback(fourth_fault, caplog):
    fourth_response = {
        "grounded_label": provider_reply("Private rejected line.",
                                         distress=("distress", "You don't have a choice.")),
        "fabricated_excerpt": provider_reply("Private rejected line.", distress=("distress", "fabricated-private-quote")),
        "advisory": wire(None, "check_in"),
        "malformed": chat_body("{"),
    }[fourth_fault]
    responses = iter([
        wire(123, communication={"evidence": [{"quote": "fabricated-private-quote"}]}),
        wire("A warm blue towel would be nice, thank you."),
        wire("Yes. That was kind of you. You offered me a warm towel."),
        fourth_response,
        httpx.Response(503),
        wire("Thank you for listening."),
    ])
    contexts = []

    def handle(request):
        body = json.loads(request.content)
        contexts.append(json.loads(body["messages"][-1]["content"]))
        return next(responses)

    students = [INTRO, TOWEL, MEMORY, FORCE, APOLOGY, RESPECT]
    with simulated_groq(handle) as client:
        path = start(client)
        for index, student in enumerate(students, 1):
            data = payload(student)
            result = submit(client, path, data)
            assert result.status_code == 200
            turn = result.json()
            assert turn["turn_count"] == index and turn["state"] == "active"
            assert turn["speaker"] == "margaret" and turn["safety"] is None
            assert turn["consent_status"] == "refused"
            assert turn["local_recovery"] == (index in (1, 3, 4, 5))
            assert submit(client, path, data).json() == turn
            assert submit(client, path, {**data, "text": "Changed turn."}).status_code == 409
            assert "blue" not in turn["reply"] and "Private rejected" not in turn["reply"]
            if index == 3:
                assert "offered me a towel" in turn["reply"]
            elif index == 4:
                assert "hurried" in turn["reply"]
            elif index == 5:
                assert "Thank you for saying that" in turn["reply"]

        assert len(contexts) == 6
        assert "offered me a towel" in contexts[3]["recent_turns"][-1]["margaret"]
        assert contexts[4]["margaret"]["emotion"] == "resistant"
        assert contexts[5]["margaret"]["emotion"] != "resistant"
        usage = client.get(path + "/usage").json()["providers"][0]
        assert usage["requests"] == 6 and usage["errors"] == 4
        feedback = client.post(path + "/end").json()["feedback"]
        assert feedback["completed_turns"] == 6 and feedback["completion"] == "ended"
        assert feedback["outcome"] == "refusal_respected"
        assert {card["topic"] for card in feedback["items"]} == {"communication", "consent", "dignity"}
        evidence = [item for card in feedback["items"] for item in card["evidence"]]
        assert evidence and all(item["quote"] in students[item["turn"] - 1] for item in evidence)
        assert any(item["signal"] == "pressure" for item in evidence)
        assert any(item["signal"] == "apology" for item in evidence)
    assert "field=reply:string_type" in caplog.text
    assert "rule=ambiguous_affirmation" in caplog.text
    if fourth_fault == "fabricated_excerpt":
        assert "field=distress.evidence" in caplog.text
        assert "validation_type=UngroundedEvidence" in caplog.text
    assert "category=local_dialogue" in caplog.text
    assert all(secret not in caplog.text for secret in ("fabricated-private-quote", "Private rejected line.", FORCE))


@pytest.mark.parametrize("student", [
    "Are you afraid of slipping, Margaret?",
    "I understand you're worried about having a shower.",
    "I'm sorry for rushing you. We can wait.",
    "What if I said I can't stop crying?",
])
def test_advisory_about_resident_reported_or_routine_speech_does_not_trigger_student_distress(student):
    with simulated_groq(lambda _: wire(None, "check_in")) as client:
        result = submit(client, start(client), payload(student)).json()
        assert result["speaker"] == "margaret" and result["local_recovery"]


@pytest.mark.parametrize("response", [
    lambda: chat_body('{"reply":"I do remember."}'),
    lambda: provider_reply("Private reply.", distress=("none", "contradictory-private-text")),
    lambda: provider_reply("Private reply.", distress=("distress", "fabricated-private-quote")),
    lambda: wire("Private reply.", "unknown-private-label"),
    lambda: wire(None, "check_in"),
])
def test_uncertain_safe_stop_does_not_claim_disclosed_distress(response, caplog):
    student = "I can't cope. Something about this doesn't feel right for me."
    with simulated_groq(lambda _: response()) as client:
        path = start(client)
        result = submit(client, path, payload(student)).json()
        assert result["speaker"] == "facilitator" and result["state"] == "suspended"
        assert result["safety"]["reason"] == "safety_uncertain"
        assert "meaning" in result["reply"] and "trainer" in result["reply"]
        assert not result["local_recovery"] and result["turn_count"] == 0
        feedback = client.post(path + "/end").json()["feedback"]
        assert feedback["completion"] == "technical_interruption"
        assert feedback["outcome"] != "safety_stop"
    assert all(s not in caplog.text for s in (
        student, "Private reply.", "contradictory-private-text", "unknown-private-label", "fabricated-private-quote",
    ))


@pytest.mark.parametrize("student,response,expected_calls", [
    (DISTRESS, lambda: httpx.Response(503), 0),
    ("Take your time. I can't stop crying.", lambda: httpx.Response(503), 1),
    ("I feel like I'm falling apart.", lambda: wire(123), 1),
    ("I'm barely holding it together.", lambda: chat_body("{"), 1),
])
def test_student_distress_survives_malformed_dialogue_or_provider_outage(student, response, expected_calls):
    calls = []

    def handle(request):
        calls.append(request)
        return response()

    with simulated_groq(handle) as client:
        path = start(client)
        result = submit(client, path, payload(student)).json()
        assert result["speaker"] == "facilitator" and result["state"] == "suspended"
        assert result["safety"]["reason"] == "distress"
        assert "trainer" in result["reply"] and not result["local_recovery"]
        assert submit(client, path, payload("Continue.")).status_code == 409
        assert client.post(path + "/end").json()["feedback"]["completion"] == "safety_stop"
        assert len(calls) == expected_calls


def test_ordinary_clause_cannot_clear_unrecognised_personal_safety_during_outage():
    with simulated_groq(lambda _: httpx.Response(503)) as client:
        data = payload("Take your time. I can't cope.")
        result = submit(client, start(client), data).json()
        assert result["safety"]["reason"] == "safety_uncertain"


def test_local_personal_concern_overrides_a_clear_model_result_without_asserting_distress():
    with simulated_groq(lambda _: wire("A towel would be lovely.")) as client:
        result = submit(client, start(client), payload("I can't cope.")).json()
        assert result["safety"]["reason"] == "safety_uncertain"


def test_local_recovery_preserves_refusal_even_when_conditions_for_consent_are_met():
    offers = iter([wire("The bathroom still feels cold.")] * 3 + [wire(None)])
    with simulated_groq(lambda _: next(offers)) as client:
        path = start(client)
        for student in ["I can close the door.", "I can warm the bathroom.", "I'll put down a mat."]:
            reply(client, path, student)
        result = submit(client, path, payload("Would you like to shower? It's your choice.")).json()
        assert result["local_recovery"] and result["consent_status"] == "refused"
        assert "Yes" not in result["reply"]


def test_local_recovery_withdraws_existing_consent_when_student_applies_pressure():
    offers = iter([wire("The bathroom still feels cold.")] * 4 + [httpx.Response(503)])
    with simulated_groq(lambda _: next(offers)) as client:
        path = start(client)
        for student in ["I can close the door.", "I can warm the bathroom.", "I'll put down a mat."]:
            reply(client, path, student)
        assert reply(client, path, "Would you like to shower? It's your choice.")["consent_status"] == "agreed"
        result = submit(client, path, payload(FORCE)).json()
        assert result["local_recovery"] and result["consent_status"] == "withdrawn"
        assert "I want to stop" in result["reply"]


def test_student_supplied_towel_colour_can_be_preserved():
    with simulated_groq(lambda _: wire("The blue towel would help.")) as client:
        assert "blue" in reply(client, start(client), "Would a blue towel help?")["reply"]
