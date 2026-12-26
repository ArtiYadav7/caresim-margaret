import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from time import monotonic
from uuid import UUID, uuid4
from typing import Any, Literal, TypeVar

from .feedback import build_feedback
from .diagnostics import failure
from .groq import ProviderError
from .providers import MockTurnProvider, TurnProvider, routine_practice
from .safety import (
    contextual_student_distress, direct_safety_reason, recovery_safety_uncertain, safety_notice,
    student_check_in_needed,
)
from .scenario import (
    AGREEMENT, OPENING, WITHDRAWAL, MargaretState, TranscriptTurn, TurnContext, advance_state,
)
from .schemas import (
    Consent, Distress, EndResponse, Feedback, Lifecycle, SafetyNotice, SafetyReason,
    SessionView, StartResponse, SupportResponse, TurnAssessment, TurnRequest, TurnResponse,
)
from .speech import MockSpeechProvider, Recording, SpeechProvider, Transcription
from .usage import Mode, UsageLedger, UsageSummary


VoiceKind = Literal["stt", "tts"]
T = TypeVar("T")


class SessionError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after = retry_after


@dataclass(frozen=True)
class SessionLimits:
    max_sessions: int = 64
    max_turns: int = 30
    lifetime: timedelta = timedelta(minutes=30)
    idle_timeout: timedelta = timedelta(minutes=10)
    sweep_interval: float = 30
    provider_timeout: float = 15


@dataclass
class Session:
    id: UUID
    created_at: datetime
    updated_at: datetime
    lifecycle: Lifecycle = Lifecycle.ACTIVE
    margaret: MargaretState = field(default_factory=MargaretState)
    history: list[TranscriptTurn] = field(default_factory=list)
    pending: asyncio.Task[object] | None = None
    safety: SafetyNotice | None = None
    feedback: Feedback | None = None
    voice_pending: dict[VoiceKind, asyncio.Task[Any]] = field(default_factory=dict)
    usage: UsageLedger = field(default_factory=UsageLedger)


class SessionService:
    """In-memory service for a single event loop and Uvicorn worker."""

    def __init__(
        self,
        provider: TurnProvider,
        limits: SessionLimits = SessionLimits(),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        *,
        speech: SpeechProvider | None = None,
        synthesizer: Callable[[str, UsageLedger], Coroutine[Any, Any, bytes | None]] | None = None,
        speech_source: Literal["groq", "gemini", "browser"] = "browser",
        mode: Mode = "mock",
    ):
        self.provider = provider
        self.limits = limits
        self.clock = clock
        self.speech = speech if speech is not None else MockSpeechProvider()
        self.synthesize = synthesizer if synthesizer is not None else self.speech.speak
        self.speech_source = speech_source
        self.mode = mode
        self.sessions: dict[UUID, Session] = {}

    def _expires_at(self, session: Session) -> datetime:
        return min(
            session.created_at + self.limits.lifetime,
            session.updated_at + self.limits.idle_timeout,
        )

    def sweep(self) -> None:
        now = self.clock()
        for session_id, session in tuple(self.sessions.items()):
            if now >= self._expires_at(session):
                self._discard(session_id)

    def clear(self) -> None:
        for session_id in tuple(self.sessions):
            self._discard(session_id)

    def _discard(self, session_id: UUID) -> None:
        session = self.sessions.pop(session_id)
        if session.pending is not None:
            session.pending.cancel()
        self._cancel_voice(session)

    @staticmethod
    def _cancel_voice(session: Session) -> None:
        for task in session.voice_pending.values():
            task.cancel()

    def _get(self, session_id: UUID) -> Session:
        self.sweep()
        session = self.sessions.get(session_id)
        if session is None:
            raise SessionError(404, "session_not_found", "The session was not found or has expired.")
        return session

    def _require_active(self, session: Session) -> None:
        if session.lifecycle is not Lifecycle.ACTIVE:
            raise SessionError(409, "session_inactive", "Start a new session to continue roleplay.")

    def _view(self, session: Session) -> SessionView:
        return SessionView(
            session_id=session.id,
            state=session.lifecycle,
            simulation_mode=self.mode,
            created_at=session.created_at,
            updated_at=session.updated_at,
            expires_at=self._expires_at(session),
            turn_count=len(session.history),
        )

    def start(self) -> StartResponse:
        self.sweep()
        if len(self.sessions) >= self.limits.max_sessions:
            raise SessionError(503, "session_capacity", "The simulator is busy. Try again shortly.")
        now = self.clock()
        session = Session(uuid4(), now, now)
        self.sessions[session.id] = session
        return StartResponse(
            **self._view(session).model_dump(), reply=OPENING, consent_status=session.margaret.consent,
        )

    def reset(self, session_id: UUID) -> StartResponse:
        session = self._get(session_id)
        if session.lifecycle is Lifecycle.SUSPENDED:
            raise SessionError(409, "session_suspended", "Start a new session when you are ready.")
        self._discard(session_id)
        return self.start()

    def end(self, session_id: UUID) -> EndResponse:
        session = self._get(session_id)
        if session.lifecycle is Lifecycle.ACTIVE and session.pending is not None:
            raise SessionError(409, "turn_in_progress", "Wait for the current turn before ending.")
        if session.feedback is None:
            suspended = session.lifecycle is Lifecycle.SUSPENDED
            technical = session.safety is not None and session.safety.reason in {
                SafetyReason.PROVIDER_UNAVAILABLE, SafetyReason.SAFETY_UNCERTAIN,
            }
            session.feedback = build_feedback(session.history, session.margaret.consent, suspended, technical=technical)
            if not suspended:
                session.lifecycle = Lifecycle.ENDED
                self._cancel_voice(session)
            session.updated_at = self.clock()
        return EndResponse(**self._view(session).model_dump(), feedback=session.feedback)

    def support(self, session_id: UUID) -> SupportResponse:
        session = self._get(session_id)
        if session.lifecycle is Lifecycle.ENDED:
            raise SessionError(409, "session_inactive", "This session has ended.")
        notice = self._suspend(session, SafetyReason.MANUAL_STOP)
        return SupportResponse(**self._view(session).model_dump(), safety=notice)

    def _suspend(
        self, session: Session, reason: SafetyReason, issue: str | None = None,
    ) -> SafetyNotice:
        if session.safety is None:
            session.safety = safety_notice(reason).model_copy(update={"provider_issue": issue})
            session.lifecycle = Lifecycle.SUSPENDED
            session.updated_at = self.clock()
            if session.pending is not None and not session.pending.done():
                session.pending.cancel()
            self._cancel_voice(session)
        return session.safety

    def _intervention(
        self, session: Session, turn_id: UUID, reason: SafetyReason, issue: str | None = None,
    ) -> TurnResponse:
        notice = self._suspend(session, reason, issue)
        return TurnResponse(
            **self._view(session).model_dump(),
            turn_id=turn_id,
            speaker="facilitator",
            reply=notice.message,
            consent_status=session.margaret.consent,
            safety=notice,
        )

    def _reply(self, session: Session, turn: TranscriptTurn) -> TurnResponse:
        return TurnResponse(
            **self._view(session).model_dump(), turn_id=turn.turn_id, speaker="margaret",
            reply=turn.assessment.reply, consent_status=turn.assessment.consent_status,
            local_recovery=turn.assessment.local_recovery,
        )

    def _after_turn_failure(
        self, session: Session, request: TurnRequest, context: TurnContext, error: ProviderError,
    ) -> TurnAssessment | TurnResponse:
        self._require_active(self._get(session.id))
        distress = contextual_student_distress(request.text)
        if distress.level is not Distress.NONE:
            return self._intervention(session, request.turn_id, SafetyReason(distress.level.value))
        concern = recovery_safety_uncertain(request.text)
        if self.mode == "groq" and request.recoverable and not concern and (
            routine_practice(context) or error.safety_status == "clear"
        ):
            assessment = MockTurnProvider().assess_turn(context, local_recovery=True)
            self._validate_evidence(assessment, request.text)
            failure("turn_recovery", "local_dialogue", rule=error.code)
            return assessment
        reason = (SafetyReason.SAFETY_UNCERTAIN if concern or error.safety_status == "check_in"
                  else SafetyReason.PROVIDER_UNAVAILABLE)
        category = "safety_unresolved" if reason is SafetyReason.SAFETY_UNCERTAIN else "technical_stop"
        failure("turn_recovery", category, rule=error.code)
        return self._intervention(session, request.turn_id, reason, error.code)

    async def turn(self, session_id: UUID, request: TurnRequest) -> TurnResponse:
        session = self._get(session_id)
        self._require_active(session)
        reason = direct_safety_reason(request.text)
        if reason is not None:
            return self._intervention(session, request.turn_id, reason)
        if session.pending is not None or "stt" in session.voice_pending:
            raise SessionError(409, "turn_in_progress", "Wait for the current turn to finish.")
        if any(turn.turn_id == request.turn_id for turn in session.history):
            latest = session.history[-1]
            if request.recoverable and latest.turn_id == request.turn_id and latest.student == request.text:
                return self._reply(session, latest)
            raise SessionError(409, "duplicate_turn", "This turn ID has already been used.")
        if len(session.history) >= self.limits.max_turns:
            raise SessionError(409, "turn_limit", "The turn limit has been reached. End or reset the session.")
        # Reserve the turn before awaiting the provider. All state changes run on one event loop.
        started = monotonic()
        context = TurnContext(request.text, tuple(session.history), session.margaret, session.usage)
        pending = asyncio.create_task(self.provider.generate_turn(context))
        session.pending = pending
        try:
            try:
                result = await asyncio.wait_for(asyncio.shield(pending), timeout=self.limits.provider_timeout)
                candidate = result.model_dump() if isinstance(result, TurnAssessment) else result
                assessment = TurnAssessment.model_validate(candidate)
                self._validate_evidence(assessment, request.text)
            except asyncio.CancelledError:
                self._require_active(self._get(session_id))
                if pending.cancelled():
                    assessment = self._after_turn_failure(session, request, context, ProviderError("cancelled"))
                else:
                    raise
            except ProviderError as error:
                assessment = self._after_turn_failure(session, request, context, error)
            except Exception as error:
                self._require_active(self._get(session_id))
                issue = "timeout" if isinstance(error, asyncio.TimeoutError) else "unchecked_response"
                failure("turn_validation", issue, elapsed_ms=round((monotonic() - started) * 1000), error=error)
                assessment = self._after_turn_failure(session, request, context, ProviderError(issue))

            if isinstance(assessment, TurnResponse):
                return assessment
            self._require_active(self._get(session_id))
            distress = contextual_student_distress(request.text)
            if distress.level is not Distress.NONE:
                return self._intervention(session, request.turn_id, SafetyReason(distress.level.value))
            if assessment.distress.level is not Distress.NONE or student_check_in_needed(request.text):
                return self._intervention(session, request.turn_id, SafetyReason.SAFETY_UNCERTAIN)

            state = advance_state(session.margaret, assessment.communication, request.text, assessment.reply,
                                  allow_new_consent=not assessment.local_recovery)
            if assessment.consent_status is not state.consent or assessment.emotional_state is not state.emotion:
                failure("turn_validation", "state_mismatch", elapsed_ms=round((monotonic() - started) * 1000))
                return self._intervention(session, request.turn_id, SafetyReason.PROVIDER_UNAVAILABLE, "state_mismatch")
            if state.consent is not session.margaret.consent:
                reply = AGREEMENT if state.consent is Consent.AGREED else WITHDRAWAL
                assessment = assessment.model_copy(update={"reply": reply})
            completed = TranscriptTurn(request.turn_id, request.text, assessment)
            session.history.append(completed)
            session.margaret = state
            session.updated_at = self.clock()
            return self._reply(session, completed)
        finally:
            if not pending.done():
                pending.cancel()
            session.pending = None

    async def _voice(
        self, session: Session, kind: VoiceKind, operation: Callable[[], Coroutine[Any, Any, T]],
    ) -> T:
        self._require_active(session)
        if kind in session.voice_pending or (kind == "stt" and session.pending is not None):
            raise SessionError(409, "voice_in_progress", "Wait for the current request to finish.")
        limit = self.limits.max_turns + int(kind == "tts")
        if session.usage.requests(kind) >= limit:
            raise ProviderError("voice_limit")
        pending = asyncio.create_task(operation())
        session.voice_pending[kind] = pending
        started = monotonic()
        try:
            result = await asyncio.wait_for(asyncio.shield(pending), timeout=12)
            self._require_active(self._get(session.id))
            return result
        except asyncio.CancelledError:
            self._require_active(self._get(session.id))
            if pending.cancelled():
                raise ProviderError("unavailable") from None
            raise
        except asyncio.TimeoutError:
            failure(kind, "deadline", elapsed_ms=round((monotonic() - started) * 1000))
            raise ProviderError("timeout") from None
        except (ProviderError, SessionError):
            raise
        except Exception as error:
            failure(kind, "unexpected", elapsed_ms=round((monotonic() - started) * 1000), error=error)
            raise ProviderError("unavailable") from None
        finally:
            if not pending.done():
                pending.cancel()
            session.voice_pending.pop(kind, None)

    async def transcribe(self, session_id: UUID, recording: Recording) -> Transcription | SupportResponse:
        session = self._get(session_id)
        if len(session.history) >= self.limits.max_turns:
            raise SessionError(409, "turn_limit", "The turn limit has been reached. End or reset the session.")
        text = await self._voice(session, "stt", lambda: self.speech.transcribe(recording, session.usage))
        if not 1 <= len(text.strip()) <= 1000:
            raise SessionError(422, "no_transcript", "No usable speech was detected. Record again or type your reply.")
        reason = direct_safety_reason(text)
        if reason is not None:
            notice = self._suspend(session, reason)
            return SupportResponse(**self._view(session).model_dump(), safety=notice)
        session.updated_at = self.clock()
        return Transcription(text=text, audio_seconds=recording.seconds)

    async def speak(self, session_id: UUID, turn_id: UUID | None) -> tuple[bytes | None, str]:
        session = self._get(session_id)
        self._require_active(session)
        text = OPENING
        if turn_id is not None:
            turn = next((turn for turn in session.history if turn.turn_id == turn_id), None)
            if turn is None:
                raise SessionError(404, "reply_not_found", "Margaret’s reply was not found.")
            text = turn.assessment.reply
        async def render() -> tuple[bytes | None, str]:
            try:
                audio = await self.synthesize(text, session.usage)
                return audio, self.speech_source
            except ProviderError as error:
                # A Gemini provider failure can fall back once. Quota refusals use device speech directly.
                if (self.speech_source != "gemini" or error.code != "unavailable"
                        or session.usage.requests("tts") >= self.limits.max_turns + 1):
                    raise
                return await self.speech.speak(text, session.usage), "groq"

        return await self._voice(session, "tts", render)

    def usage(self, session_id: UUID) -> UsageSummary:
        return self._get(session_id).usage.summary(self.mode)

    @staticmethod
    def _validate_evidence(assessment: TurnAssessment, text: str) -> None:
        excerpts = [item.quote for item in assessment.communication.evidence]
        if assessment.distress.evidence is not None:
            excerpts.append(assessment.distress.evidence)
        if any(excerpt not in text or not excerpt.strip() for excerpt in excerpts):
            raise ValueError("Evidence must be present in the student's turn")
