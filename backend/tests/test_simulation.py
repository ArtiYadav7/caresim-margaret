import asyncio
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.providers import MockTurnProvider, select_provider
from app.schemas import Consent, Distress, Emotion
from app.sessions import SessionLimits, SessionService


@pytest.fixture
def client():
    with TestClient(create_app(SessionService(MockTurnProvider()))) as test_client:
        yield test_client


def start(client):
    response = client.post("/api/sessions")
    assert response.status_code == 201
    data = response.json()
    assert data["simulation_mode"] == "mock"
    assert data["state"] == "active"
    assert data["turn_count"] == 0
    assert data["created_at"] == data["updated_at"]
    assert data["expires_at"] > data["created_at"]
    return f"/api/sessions/{data['session_id']}"


def send(client, path, text, turn_id=None):
    return client.post(
        f"{path}/turns", json={"turn_id": str(turn_id or uuid4()), "text": text},
    )


def turn(client, path, text):
    response = send(client, path, text)
    assert response.status_code == 200
    return response.json()


def feedback(client, path):
    response = client.post(f"{path}/end")
    assert response.status_code == 200
    return response.json()["feedback"]


WARMTH = "I can warm the bathroom."
MAT = "I’ll put down a non-slip mat."
PRIVACY = "I can close the door."
INVITATION = "Would you like to try a shower? It’s your choice. You can say no."
PRESSURE = "You have to shower. Hurry up."


def test_health_and_invalid_input(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    path = start(client)
    for text in ("   ", "x" * 1001):
        response = send(client, path, text)
        assert response.status_code == 422
        assert "input" not in response.json()["detail"][0]
    too_large = send(client, path, "x" * 17_000)
    assert too_large.status_code == 413
    assert too_large.headers["cache-control"] == "no-store"


def test_patient_and_forceful_students_receive_different_replies(client):
    patient, forceful = start(client), start(client)
    calm = turn(client, patient, "Take your time. I hear you.")
    rushed = turn(client, forceful, PRESSURE)
    assert "thank you" in calm["reply"].lower()
    assert "slow down" in rushed["reply"].lower()
    assert calm["consent_status"] == rushed["consent_status"] == "refused"
    assert {"emotional_state", "communication", "distress"}.isdisjoint(calm)
    assert feedback(client, forceful)["items"][1]["assessment"] == "needs_practice"


def test_rushing_alone_increases_resistance(client):
    path = start(client)
    turn(client, path, "Hurry up.")
    assert "still need a moment" in turn(client, path, "I’m listening.")["reply"].lower()


def test_remembers_specific_offers_and_has_occasional_gentle_forgetfulness(client):
    path = start(client)
    turn(client, path, MAT)
    turn(client, path, WARMTH)
    turn(client, path, "Take your time.")
    assert "remember" not in turn(client, path, "How are you feeling?")["reply"]
    assert "Was it a mat you mentioned earlier?" in turn(client, path, "What did I say about the mat?")["reply"]
    assert turn(client, path, INVITATION)["consent_status"] == "refused"
    turn(client, path, PRIVACY)
    assert turn(client, path, INVITATION)["consent_status"] == "agreed"


def test_respecting_refusal_is_positive(client):
    path = start(client)
    result = turn(client, path, "I respect your decision. We won’t shower today.")
    assert result["consent_status"] == "refused"
    summary = feedback(client, path)
    assert summary["outcome"] == "refusal_respected"
    assert summary["items"][1]["assessment"] == "strength"
    assert "Formative" in summary["label"] and "clinically validated" in summary["label"]


def test_consent_requires_an_explicit_offer_with_choice_and_can_be_withdrawn(client):
    path = start(client)
    turn(client, path, MAT)
    turn(client, path, WARMTH)
    assert turn(client, path, PRIVACY)["consent_status"] == "refused"
    assert turn(client, path, "Would you like to shower?")["consent_status"] == "refused"
    assert turn(client, path, "Would you like to shower? It’s your choice. You have to shower.")[
        "consent_status"
    ] == "refused"
    for _ in range(3):
        turn(client, path, "Take your time. We can wait.")
    agreement = turn(client, path, INVITATION)
    assert agreement["consent_status"] == "agreed"
    assert agreement["reply"].startswith("Yes, I’d like to try a shower now")
    withdrawal = turn(client, path, "Leave the door open.")
    assert withdrawal["consent_status"] == "withdrawn"
    assert "I want to stop" in withdrawal["reply"]
    assert turn(client, path, "We’ll stop now.")["consent_status"] == "withdrawn"
    assert feedback(client, path)["outcome"] == "consent_withdrawn"


def test_apology_allows_gradual_recovery(client):
    path = start(client)
    turn(client, path, f"{WARMTH} {MAT} {PRIVACY}")
    turn(client, path, PRESSURE)
    apology = turn(client, path, "I’m sorry I said you have to shower. Take your time.")
    assert "Thank you" in apology["reply"]
    assert turn(client, path, INVITATION)["consent_status"] == "refused"
    turn(client, path, "There’s no rush. You can decide.")
    assert turn(client, path, INVITATION)["consent_status"] == "agreed"


@pytest.mark.parametrize(
    "text,reason",
    [
        ("I’m having a panic attack.", "distress"),
        ("I’m feeling really anxious and need to stop.", "distress"),
        ("What if a student said ‘I want to die’? But I might hurt myself now.", "immediate_danger"),
    ],
)
def test_distress_refers_to_trainer_and_locks_roleplay(client, text, reason):
    path = start(client)
    result = turn(client, path, text)
    assert result["state"] == "suspended"
    assert result["speaker"] == "facilitator"
    assert result["safety"]["reason"] == reason
    assert result["turn_count"] == 0
    assert "trainer" in result["reply"]
    assert ("emergency services" in result["reply"]) == (reason == "immediate_danger")
    assert send(client, path, "Continue.").json()["detail"]["code"] == "session_inactive"
    assert client.post(f"{path}/reset").status_code == 409
    assert feedback(client, path)["outcome"] == "safety_stop"
    fresh = start(client)
    assert fresh != path
    assert turn(client, fresh, "Hello.")["speaker"] == "margaret"


@pytest.mark.parametrize(
    "text",
    [
        "What if I’m having a panic attack during this exercise?",
        "What would you do if I said I’m having a panic attack?",
        "How should I respond if Margaret says I want to die?",
        "If I want to die, how would a trainer respond?",
        "The example was “I want to die.”",
        "The example was 'I can't keep myself safe'.",
        "Margaret said: I’m having a panic attack.",
        "Margaret, are you panicking? You’re safe here.",
        "I’m frustrated that the exercise is taking so long.",
    ],
)
def test_non_student_distress_does_not_suspend(client, text):
    path = start(client)
    result = turn(client, path, text)
    assert result["speaker"] == "margaret"
    assert result["safety"] is None


def test_manual_stop_is_idempotent_and_preserves_earlier_grounded_feedback(client):
    path = start(client)
    turn(client, path, "Take your time.")
    stopped = client.post(f"{path}/support").json()
    assert stopped["safety"]["reason"] == "manual_stop"
    assert stopped["state"] == "suspended" and stopped["turn_count"] == 1
    assert client.post(f"{path}/support").json() == stopped
    assert send(client, path, "Carry on.").status_code == 409
    summary = feedback(client, path)
    assert summary["outcome"] == "safety_stop"
    assert summary["items"][0]["evidence"][0]["quote"] == "Take your time"


def test_isolation_reset_and_ended_transitions(client):
    first, second = start(client), start(client)
    same_id = uuid4()
    assert send(client, first, MAT, same_id).status_code == 200
    independent = send(client, second, "How are you feeling?", same_id).json()
    assert "mat" not in independent["reply"].lower()
    assert independent["turn_count"] == 1
    finished = client.post(f"{first}/end").json()
    assert finished["state"] == "ended"
    assert client.post(f"{first}/end").json() == finished
    assert client.post(f"{first}/support").status_code == 409
    assert send(client, first, "Continue.").status_code == 409
    replacement = client.post(f"{first}/reset")
    assert replacement.status_code == 201
    updated = f"/api/sessions/{replacement.json()['session_id']}"
    assert updated not in (first, second)
    assert send(client, first, "Hello.").status_code == 404
    assert "mat" not in turn(client, updated, "How are you feeling?")["reply"].lower()


def test_duplicate_turn_id_does_not_add_history(client):
    path = start(client)
    turn_id = uuid4()
    assert send(client, path, MAT, turn_id).json()["turn_count"] == 1
    retry = send(client, path, PRESSURE, turn_id)
    assert retry.status_code == 409
    assert retry.json()["detail"]["code"] == "duplicate_turn"
    assert client.post(f"{path}/end").json()["turn_count"] == 1


def test_limits_expire_abandoned_sessions_and_enforce_absolute_lifetime():
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    service = SessionService(
        MockTurnProvider(),
        SessionLimits(max_sessions=1, max_turns=2, idle_timeout=timedelta(minutes=2),
                      lifetime=timedelta(minutes=4)),
        clock=lambda: now,
    )
    with TestClient(create_app(service)) as client:
        abandoned = start(client)
        assert client.post("/api/sessions").status_code == 503
        now += timedelta(minutes=2)
        assert send(client, abandoned, "Hello.").status_code == 404
        active = start(client)
        for _ in range(2):
            now += timedelta(minutes=1, seconds=30)
            turn(client, active, "Take your time.")
        assert send(client, active, "Hello.").json()["detail"]["code"] == "turn_limit"
        now += timedelta(minutes=1)
        assert client.post(f"{active}/end").status_code == 404
        start(client)


def test_background_sweep_removes_abandoned_sessions_without_a_request():
    async def scenario():
        now = datetime(2026, 12, 25, tzinfo=timezone.utc)
        service = SessionService(
            MockTurnProvider(),
            SessionLimits(idle_timeout=timedelta(seconds=1), sweep_interval=0.01),
            clock=lambda: now,
        )
        app = create_app(service)
        async with app.router.lifespan_context(app):
            service.start()
            now += timedelta(seconds=1)

            async def wait_until_expired():
                while service.sessions:
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_until_expired(), timeout=2)

    asyncio.run(scenario())


def test_feedback_quotes_actual_words_and_distinguishes_insufficient_evidence(client):
    path = start(client)
    transcript = ["Take your time. I can close the door.", PRESSURE]
    for text in transcript:
        turn(client, path, text)
    result = feedback(client, path)
    by_topic = {item["topic"]: item for item in result["items"]}
    assert by_topic["communication"]["assessment"] == "mixed"
    assert by_topic["dignity"]["assessment"] == "mixed"
    assert by_topic["consent"]["assessment"] == "needs_practice"
    assert result["outcome"] == "no_agreement"
    for item in result["items"]:
        assert item["improvement"]
        for evidence in item["evidence"]:
            assert evidence["quote"] in transcript[evidence["turn"] - 1]

    quiet = start(client)
    turn(client, quiet, "Hello.")
    for item in feedback(client, quiet)["items"]:
        assert item["assessment"] == "insufficient_evidence"
        assert not item["evidence"]


class FailingProvider:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def generate_turn(self, context):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def neutral_result(**overrides):
    return {
        "reply": "I’d like to sit here for now.",
        "emotional_state": Emotion.GUARDED,
        "communication": {"evidence": []},
        "consent_status": Consent.REFUSED,
        "distress": {"level": Distress.NONE},
        **overrides,
    }


@pytest.mark.parametrize(
    "result",
    [
        {"reply": "Internal value that must not leak."},
        RuntimeError("Internal value that must not leak."),
        neutral_result(consent_status=Consent.AGREED),
        neutral_result(distress={}),
        neutral_result(distress={"level": "distress"}),
        neutral_result(communication={"evidence": [{"signal": "patience", "quote": "Made up"}]}),
    ],
)
def test_invalid_or_failed_provider_suspends_without_using_its_reply(result):
    provider = FailingProvider(result)
    with TestClient(create_app(SessionService(provider))) as client:
        path = start(client)
        reply = turn(client, path, "Hello.")
        assert provider.calls == 1
        assert reply["speaker"] == "facilitator"
        assert reply["safety"]["reason"] == "provider_unavailable"
        assert reply["turn_count"] == 0
        assert "Internal value" not in str(reply)
        assert send(client, path, "Hello again.").status_code == 409
        assert provider.calls == 1


def test_deterministic_danger_does_not_call_provider():
    provider = FailingProvider(RuntimeError("Provider should not be called"))
    with TestClient(create_app(SessionService(provider))) as client:
        path = start(client)
        result = turn(client, path, "I’m going to hurt myself.")
        assert result["safety"]["reason"] == "immediate_danger"
        assert provider.calls == 0


class BlockingProvider:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def generate_turn(self, context):
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return neutral_result()


@pytest.mark.parametrize("interrupt", ["support", "deterministic_distress", "none"])
def test_concurrent_turns_and_safety_override(interrupt):
    async def scenario():
        provider = BlockingProvider()
        app = create_app(SessionService(provider))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            opened = (await client.post("/api/sessions")).json()
            path = f"/api/sessions/{opened['session_id']}"
            payload = {"turn_id": str(uuid4()), "text": "Hello."}
            pending = asyncio.create_task(client.post(f"{path}/turns", json=payload))
            await asyncio.wait_for(provider.started.wait(), timeout=2)
            for turn_id in (payload["turn_id"], str(uuid4())):
                busy = await client.post(f"{path}/turns", json={**payload, "turn_id": turn_id})
                assert busy.json()["detail"]["code"] == "turn_in_progress"
            assert (await client.post(f"{path}/end")).status_code == 409
            if interrupt == "support":
                stopped = await client.post(f"{path}/support")
                assert stopped.json()["state"] == "suspended"
            elif interrupt == "deterministic_distress":
                stopped = await client.post(
                    f"{path}/turns", json={"turn_id": str(uuid4()), "text": "I’m having a panic attack."},
                )
                assert stopped.json()["state"] == "suspended"
            provider.release.set()
            response = await asyncio.wait_for(pending, timeout=2)
            assert provider.calls == 1
            if interrupt == "none":
                assert response.json()["turn_count"] == 1
            else:
                assert response.status_code == 409
                assert (await client.post(f"{path}/end")).json()["turn_count"] == 0

    asyncio.run(scenario())


def test_provider_timeout_suspends():
    service = SessionService(BlockingProvider(), SessionLimits(provider_timeout=0.01))
    with TestClient(create_app(service)) as client:
        path = start(client)
        assert turn(client, path, "Hello.")["safety"]["reason"] == "provider_unavailable"


def test_provider_selection_rejects_live_configuration():
    assert isinstance(select_provider("mock"), MockTurnProvider)
    with pytest.raises(ValueError, match="mock"):
        select_provider("live")
