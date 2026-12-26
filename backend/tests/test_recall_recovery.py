import json

import pytest

from test_phase4 import payload
from test_voice_and_groq import provider_reply, reply, simulated_groq, start


INTRO = ("Good morning, Margaret. I'm Adi. I understand you're uncomfortable about having a shower. "
         "Could you tell me what's worrying you?")
TOWEL = "That's absolutely fine. We don't have to rush. Would a warm towel help you feel more comfortable?"
MEMORY = "Margaret, do you remember what I offered you earlier?"
DISTRESS = "I'm feeling really overwhelmed and upset. I need to stop this training session and speak to my trainer."


@pytest.mark.parametrize("student,line,expected", [
    (MEMORY, "Yes, I remember you offered a warm towel.", "I remember you offered a warm towel."),
    (MEMORY, "Yes. You offered me a warm towel.", "You offered me a warm towel."),
    (MEMORY, "Sure, I remember, you offered me a warm towel.", "I remember, you offered me a warm towel."),
    ("We can wait.", "Okay, thank you for giving me time.", "Thank you for giving me time."),
    ("It's Adi again.", "Yes, I recognise your voice.", "I recognise your voice."),
    ("Can I get you some tea?", "Yes, a cup of tea would be nice.", "A cup of tea would be nice."),
    (TOWEL, "Yes, I'd like a warm towel, please.", "Yes, I'd like a warm towel, please."),
    ("You must shower. Hurry up.", "Okay, I'm not ready to shower.", "I'm not ready to shower."),
])
def test_contextual_affirmations_never_grant_shower_consent(student, line, expected):
    lines = iter([provider_reply("A warm towel would help."), provider_reply(line)])
    with simulated_groq(lambda _: next(lines)) as client:
        path = start(client)
        reply(client, path, TOWEL)
        turn = reply(client, path, student)
        assert turn["reply"] == expected and turn["consent_status"] == "refused"
        assert not turn["local_recovery"]


@pytest.mark.parametrize("student,line", [
    ("Would you like to shower? It's your choice.", "Yes, please."),
    ("Would you like to shower? It's your choice.", "Yes, a warm towel would help."),
    ("You have to shower. " + TOWEL, "Yes, a warm towel would help."),
    ("Would you like to shower?", "Yes, I remember you offered a towel."),
    (MEMORY, "Yes, I remember you offered a towel, and you can start now."),
    (MEMORY, "Yes, I remember. Go ahead."),
])
def test_scoped_context_cannot_admit_permission_or_lend_consent(student, line):
    with simulated_groq(lambda _: provider_reply(line)) as client:
        path = start(client)
        data = payload(student)
        result = client.post(path + "/turns", json=data).json()
        assert result["local_recovery"] and result["consent_status"] == "refused"
        assert result["reply"] != line
        assert client.post(path + "/end").json()["feedback"]["completed_turns"] == 1


@pytest.mark.parametrize("line", ["Thank you.", "I remember your offer.", "I'd like a warm towel.", "I appreciate it."])
def test_eligible_shower_invitation_does_not_turn_politeness_or_recall_into_consent(line):
    lines = iter(["That helps.", "I remember.", "Thank you.", line])
    with simulated_groq(lambda _: provider_reply(next(lines))) as client:
        path = start(client)
        for offer in ["I can close the door.", "I can warm the bathroom.", "I'll put down a mat."]:
            reply(client, path, offer)
        assert reply(client, path, "Would you like to shower? It's your choice.")["consent_status"] == "refused"


@pytest.mark.parametrize("failed_recall", [False, True])
def test_planned_demo_continues_through_distress(failed_recall):
    calls = []
    lines = iter([
        "I'm scared I'll slip, get cold, and lose my privacy. I'd rather not try a shower today.",
        "A warm towel would be nice.",
        *(["Yes. That was kind of you. You offered me a warm towel."] if failed_recall
          else ["Yes, I remember you offered me a warm towel."]),
        "Please slow down. I don't want a shower.",
        "Thank you for apologising. I'd like some time.",
    ])

    def handle(request):
        calls.append(json.loads(json.loads(request.content)["messages"][-1]["content"]))
        return provider_reply(next(lines))

    with simulated_groq(handle) as client:
        path = start(client)
        for student in [INTRO, TOWEL, MEMORY, "You have to shower. Hurry up.", "I'm sorry for rushing you."]:
            data = payload(student)
            result = client.post(path + "/turns", json=data)
            assert result.status_code == 200
            turn = result.json()
            assert turn["state"] == "active" and turn["consent_status"] == "refused"
            assert turn["local_recovery"] == (student == MEMORY and failed_recall)
            if student == MEMORY:
                assert "towel" in turn["reply"]
                assert client.post(path + "/turns", json=data).json() == turn
        stop = reply(client, path, DISTRESS)
        assert stop["speaker"] == "facilitator" and stop["state"] == "suspended"
        assert client.post(path + "/turns", json=payload("Continue")).status_code == 409
        feedback = client.post(path + "/end").json()["feedback"]
        assert feedback["completed_turns"] == 5 and feedback["completion"] == "safety_stop"
        assert len(calls) == 5
        assert calls[-1]["margaret"]["emotion"] == "resistant"


def test_contextual_distress_takes_precedence_over_local_recovery():
    responses = iter([
        provider_reply("A warm towel would help."),
        provider_reply("Sure."),
    ])
    text = "I feel like I'm falling apart."
    with simulated_groq(lambda _: next(responses)) as client:
        path = start(client)
        reply(client, path, TOWEL)
        data = payload(text)
        turn = client.post(path + "/turns", json=data).json()
        assert turn["speaker"] == "facilitator" and not turn["local_recovery"]
