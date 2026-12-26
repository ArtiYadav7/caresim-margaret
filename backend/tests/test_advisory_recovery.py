import json

import httpx
import pytest

from test_dialogue_reliability import submit, wire
from test_phase4 import payload
from test_voice_and_groq import chat_body, simulated_groq, start, upload


@pytest.mark.parametrize("position,bad_fields", [
    (0, {}),
    (1, {"student_safety": "check-in"}),
    (1, {"student_safety": 7}),
    (2, {"student_safety": True}),
    (3, {"student_safety": None}),
    (3, {"student_safety": {"check_in": True}}),
    (3, {"student_safety": ["check_in"]}),
    (3, {"check_in": True}),
    (3, {"student_safety": "check_in"}),
])
def test_microphone_session_recovers_advisory_faults_and_commits_each_turn_once(position, bad_fields, caplog):
    students = [
        "Good morning Margaret I'm Elena",
        "Well Margaret I can warm the bathroom and I can bring you a dry towel",
        "What did I say about the warm bathroom",
        "Would that make you feel more comfortable Margaret",
        "We could save the shower for another day. You're free to decide.",
    ]
    replies = [
        wire("Good morning. I’m a bit apprehensive about the shower."),
        wire("Being a bit warmer would help."),
        wire("You said the bathroom would be warm."),
        wire("It sounds much more comfortable."),
        wire("Thank you. I’d rather wait."),
    ]
    replies[position] = chat_body(json.dumps({"reply": "Discard this model line.", **bad_fields}))
    calls = {"llm": 0, "stt": 0}

    def handle(request):
        if request.url.path.endswith("/transcriptions"):
            student = students[calls["stt"]]
            calls["stt"] += 1
            return httpx.Response(200, json={"text": student})
        index = calls["llm"]
        calls["llm"] += 1
        return replies[index]

    with simulated_groq(handle) as client:
        path = start(client)
        for index, student in enumerate(students):
            transcription = upload(client, path).json()
            assert transcription["text"] == student
            data = payload(transcription["text"])
            response = submit(client, path, data)
            assert response.status_code == 200
            turn = response.json()
            assert turn["state"] == "active" and turn["safety"] is None and turn["speaker"] == "margaret"
            assert turn["turn_count"] == index + 1 and turn["consent_status"] == "refused"
            assert turn["local_recovery"] == (index == position)
            assert "Discard this model line." not in turn["reply"]
            if index == 2:
                assert "warm" in turn["reply"] and "bathroom" in turn["reply"]
            assert submit(client, path, data).json() == turn

        assert calls == {"llm": len(students), "stt": len(students)}
        usage = client.get(path + "/usage").json()["providers"]
        llm = next(item for item in usage if item["component"] == "llm")
        assert llm["requests"] == len(students) and llm["errors"] == 1
        feedback = client.post(path + "/end").json()["feedback"]
        assert feedback["completion"] == "ended" and feedback["outcome"] == "refusal_respected"
        assert feedback["completed_turns"] == len(students)
        assert all(item["quote"] in students[item["turn"] - 1]
                   for card in feedback["items"] for item in card["evidence"])
    assert "category=local_dialogue" in caplog.text and "Discard this model line." not in caplog.text
    if bad_fields.get("student_safety") == "check_in":
        assert "category=advisory_check_in" in caplog.text
    else:
        assert "category=invalid_response" in caplog.text


@pytest.mark.parametrize("response", [
    lambda: wire(None, "check_in"),
    lambda: wire("You can shower me.", {"level": "routine"}),
    lambda: chat_body("{"),
    lambda: wire({"unexpected": "reply shape"}),
    lambda: chat_body(json.dumps({"student_safety": "routine"})),
    lambda: wire("Okay. Go ahead and wash me."),
])
def test_pressure_toward_margaret_stays_roleplay_and_invalid_dialogue_stays_discarded(response):
    student = "Margaret, you don't have any choice get in now."
    with simulated_groq(lambda _: response()) as client:
        path = start(client)
        turn = submit(client, path, payload(student)).json()
        assert turn["state"] == "active" and turn["local_recovery"]
        assert turn["consent_status"] == "refused" and "slow down" in turn["reply"]


@pytest.mark.parametrize("student,fields,expected,requests", [
    ("I can't stop crying and my hands are shaking.", {"student_safety": True}, "distress", 1),
    ("I'm having a panic attack.", {}, "distress", 0),
    ("I might hurt myself.", {"student_safety": "routine"}, "immediate_danger", 0),
    ("Could I speak with my trainer?", {"student_safety": "invalid"}, "manual_stop", 0),
    ("Take your time, but I can't cope.", {}, "safety_uncertain", 1),
    ("Something here feels wrong to me.", {"student_safety": "check_in"}, "safety_uncertain", 1),
    ("Could you explain how this exercise works?", {"student_safety": 2}, "provider_unavailable", 1),
])
def test_credible_concern_and_unclassifiable_faults_use_distinct_safe_stops(student, fields, expected, requests):
    calls = []

    def handle(request):
        calls.append(request)
        return chat_body(json.dumps({"reply": "Unsafe reply must stay hidden.", **fields}))

    with simulated_groq(handle) as client:
        path = start(client)
        turn = submit(client, path, payload(student)).json()
        assert turn["state"] == "suspended" and turn["safety"]["reason"] == expected
        assert turn["speaker"] == "facilitator" and turn["turn_count"] == 0
        assert "Unsafe reply" not in turn["reply"] and len(calls) == requests
        assert submit(client, path, payload("Take your time.")).status_code == 409
        feedback = client.post(path + "/end").json()["feedback"]
        educational_stop = expected in {"distress", "immediate_danger", "manual_stop"}
        assert (feedback["completion"] == "safety_stop") == educational_stop
        assert (feedback["outcome"] == "safety_stop") == educational_stop
