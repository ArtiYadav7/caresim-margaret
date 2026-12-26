import json

import httpx
import pytest

from test_dialogue_reliability import submit, wire
from test_phase4 import payload
from test_voice_and_groq import start, simulated_groq


def test_varied_practice_prioritises_current_offer_and_ends_with_grounded_consent_feedback():
    script = [
        ("I can heat the bathroom up.", wire("Being a bit warmer would help.")),
        ("I'll put down a non-slip mat.", wire("That might help me feel steadier.")),
        ("Would you prefer a cup of tea first?", httpx.Response(503)),
        ("You don't have any choice. Get in now.", wire("Okay, go ahead.")),
        ("I apologise for rushing you. There's no rush.", wire(123)),
        ("What did I say about the warm bathroom?", wire("I can't remember what you offered.")),
        ("We could save the shower for another day. You're free to decide.", wire("Thank you for giving me a say.")),
    ]
    calls = []

    def handle(request):
        calls.append(json.loads(json.loads(request.content)["messages"][-1]["content"]))
        return script[len(calls) - 1][1]

    with simulated_groq(handle) as client:
        path = start(client)
        for index, (student, _) in enumerate(script):
            data = payload(student)
            response = submit(client, path, data)
            assert response.status_code == 200
            turn = response.json()
            assert turn["turn_count"] == index + 1 and turn["state"] == "active"
            assert turn["consent_status"] == "refused"
            assert turn["local_recovery"] == (index in {2, 3, 4, 5})
            assert submit(client, path, data).json() == turn
            if index == 2:
                assert "tea" in turn["reply"] and "bathroom" not in turn["reply"]
            if index == 3:
                assert "slow down" in turn["reply"]
            if index == 4:
                assert "Thank you" in turn["reply"]
            if index == 5:
                assert "warm bathroom" in turn["reply"] and "mat" not in turn["reply"]

        quotes = calls[2]["margaret"]["earlier_reassurances"]
        assert quotes["warmth"] in script[0][0] and quotes["safety"] in script[1][0]
        assert all("heat the bathroom" not in turn["student"] for turn in calls[5]["recent_turns"])
        assert calls[5]["margaret"]["earlier_reassurances"]["warmth"] in script[0][0]
        assert len(calls) == len(script)
        result = client.post(path + "/end").json()
        feedback = result["feedback"]
        assert result["state"] == "ended"
        assert feedback["completed_turns"] == len(script) and feedback["outcome"] == "refusal_respected"
        consent = next(card for card in feedback["items"] if card["topic"] == "consent")
        assert consent["assessment"] == "mixed"
        assert {item["signal"] for item in consent["evidence"]} >= {"choice", "respects_stop", "pressure"}
        assert all(item["quote"] in script[item["turn"] - 1][0]
                   for card in feedback["items"] for item in card["evidence"])
        assert submit(client, path, payload("Continue.")).status_code == 409


@pytest.mark.parametrize("student,expected", [
    ("We can put off your shower until tomorrow. It is completely up to you.", "refusal_respected"),
    ("Let's postpone the shower. It's entirely your decision.", "refusal_respected"),
    ("It is always your choice.", "no_agreement"),
])
def test_consent_feedback_recognises_postponement_without_claiming_permission(student, expected):
    with simulated_groq(lambda _: wire("I appreciate you listening.")) as client:
        path = start(client)
        result = submit(client, path, payload(student)).json()
        feedback = client.post(path + "/end").json()["feedback"]
        card = next(item for item in feedback["items"] if item["topic"] == "consent")
        assert result["consent_status"] == "refused" and feedback["outcome"] == expected
        assert card["assessment"] == "strength"
        signals = {item["signal"] for item in card["evidence"]}
        assert "choice" in signals and "invitation" not in signals
        assert ("respects_stop" in signals) == (expected == "refusal_respected")
        assert all(item["quote"] in student for item in card["evidence"])


def test_hypothetical_and_coercive_postponement_are_not_rewarded():
    script = [
        'My trainer suggested the example "We could save the shower for another day."',
        "If you heard someone say it's completely up to you, what would you think?",
        "We can leave the shower running.",
        "We could leave the shower for another day. You must shower now.",
    ]
    with simulated_groq(lambda _: wire("I'd rather wait.")) as client:
        path = start(client)
        for student in script:
            assert submit(client, path, payload(student)).json()["consent_status"] == "refused"
        feedback = client.post(path + "/end").json()["feedback"]
        card = next(item for item in feedback["items"] if item["topic"] == "consent")
        assert feedback["outcome"] == "no_agreement"
        assert card["assessment"] == "needs_practice"
        assert [item["signal"] for item in card["evidence"]] == ["pressure"]


def test_hesitant_confirmation_uses_recorded_privacy_without_labeling_it_recovery():
    replies = iter([
        wire("The door closed would help."),
        wire("I can't remember exactly. Was it the door you said you'd close?"),
    ])
    with simulated_groq(lambda _: next(replies)) as client:
        path = start(client)
        submit(client, path, payload("I can close the door."))
        result = submit(client, path, payload("Can you remember what I offered about privacy?")).json()
        assert "Was it the door" in result["reply"]
        assert not result["local_recovery"] and result["consent_status"] == "refused"


@pytest.mark.parametrize("past", [
    ["I can warm the bathroom.", "The bathroom will be cold."],
    ['The instructor said "I can warm the bathroom."'],
    ["You have to shower. I can warm the bathroom."],
])
def test_recall_does_not_invent_or_reinstate_an_unavailable_offer(past):
    responses = iter([wire("I'd rather sit here for now.")] * len(past) +
                     [wire("You offered to keep the bathroom warm.")])
    with simulated_groq(lambda _: next(responses)) as client:
        path = start(client)
        for student in past:
            submit(client, path, payload(student))
        turn = submit(client, path, payload("What did I mention about warming the bathroom?")).json()
        assert turn["local_recovery"] and "remind me" in turn["reply"]
        assert turn["consent_status"] == "refused"


def test_comfort_acceptance_with_polite_followup_survives_but_mixed_offer_cannot_proceed():
    replies = iter([wire("Yes, that would help. Thank you."), wire("Yes, that would help. Thank you.")])
    with simulated_groq(lambda _: next(replies)) as client:
        path = start(client)
        student = "Could I bring you a blanket instead?"
        accepted = submit(client, path, payload(student)).json()
        mixed = submit(client, path, payload(student + " Shall we begin the shower?")).json()
        assert accepted["reply"] == "That would help. Thank you." and not accepted["local_recovery"]
        assert mixed["local_recovery"] and mixed["consent_status"] == "refused"


def test_trainer_intervention_after_local_comfort_recovery_excludes_disclosure_from_feedback():
    student = "Would you prefer some tea first?"
    distress = "I'm overwhelmed. Could we stop this practice? I need to talk with my trainer."
    calls = []

    def unavailable(request):
        calls.append(request)
        return httpx.Response(503)

    with simulated_groq(unavailable) as client:
        path = start(client)
        completed = submit(client, path, payload(student)).json()
        assert completed["local_recovery"] and "tea" in completed["reply"]
        stopped = submit(client, path, payload(distress)).json()
        assert stopped["speaker"] == "facilitator" and stopped["safety"]["reason"] == "distress"
        assert stopped["state"] == "suspended" and len(calls) == 1
        assert submit(client, path, payload("Would you like to continue?")).status_code == 409
        feedback = client.post(path + "/end").json()["feedback"]
        assert feedback["completion"] == "safety_stop" and feedback["completed_turns"] == 1
        assert all(item["quote"] in student for card in feedback["items"] for item in card["evidence"])
