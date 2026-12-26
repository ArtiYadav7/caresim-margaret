from datetime import datetime
from enum import Enum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


StudentText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
SpokenText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=360)]
Excerpt = Annotated[str, StringConstraints(min_length=1, max_length=160)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Lifecycle(str, Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    ENDED = "ended"


class Emotion(str, Enum):
    GUARDED = "guarded"
    RESISTANT = "resistant"
    REASSURED = "reassured"


class Consent(str, Enum):
    REFUSED = "refused"
    AGREED = "agreed"
    WITHDRAWN = "withdrawn"


class Distress(str, Enum):
    NONE = "none"
    DISTRESS = "distress"
    IMMEDIATE_DANGER = "immediate_danger"


class Signal(str, Enum):
    PATIENCE = "patience"
    INTRODUCTION = "introduction"
    OPEN_QUESTION = "open_question"
    ACKNOWLEDGEMENT = "acknowledgement"
    TOWEL = "towel"
    APOLOGY = "apology"
    PRESSURE = "pressure"
    RUSHING = "rushing"
    CHOICE = "choice"
    INVITATION = "invitation"
    RESPECTS_STOP = "respects_stop"
    WARMTH = "warmth"
    SAFETY = "safety"
    PRIVACY = "privacy"


class Evidence(Schema):
    signal: Signal
    quote: Excerpt


class Communication(Schema):
    evidence: tuple[Evidence, ...] = Field(max_length=len(Signal))

    @model_validator(mode="after")
    def unique_signals(self):
        if len(self.signals) != len(self.evidence):
            raise ValueError("Communication signals must be unique")
        return self

    @property
    def signals(self) -> frozenset[Signal]:
        return frozenset(item.signal for item in self.evidence)


class DistressAssessment(Schema):
    level: Distress
    evidence: Excerpt | None = None

    @model_validator(mode="after")
    def requires_evidence(self):
        if (self.level is Distress.NONE) != (self.evidence is None):
            raise ValueError("Distress findings require an excerpt")
        return self


class TurnAssessment(Schema):
    reply: SpokenText
    emotional_state: Emotion
    communication: Communication
    consent_status: Consent
    distress: DistressAssessment
    local_recovery: bool = False


class TurnRequest(Schema):
    turn_id: UUID
    text: StudentText
    recoverable: bool = False


class SessionView(Schema):
    session_id: UUID
    state: Lifecycle
    simulation_mode: Literal["mock", "groq"] = "mock"
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    turn_count: int


class StartResponse(SessionView):
    reply: SpokenText
    consent_status: Consent


class SafetyReason(str, Enum):
    DISTRESS = "distress"
    IMMEDIATE_DANGER = "immediate_danger"
    MANUAL_STOP = "manual_stop"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    SAFETY_UNCERTAIN = "safety_uncertain"


class SafetyNotice(Schema):
    reason: SafetyReason
    message: SpokenText
    provider_issue: str | None = None


class TurnResponse(SessionView):
    turn_id: UUID
    speaker: Literal["margaret", "facilitator"]
    reply: SpokenText
    consent_status: Consent
    safety: SafetyNotice | None = None
    local_recovery: bool = False


class SupportResponse(SessionView):
    safety: SafetyNotice


class FeedbackEvidence(Evidence):
    turn: int = Field(ge=1)


class FeedbackItem(Schema):
    topic: Literal["communication", "consent", "dignity"]
    assessment: Literal["strength", "needs_practice", "mixed", "insufficient_evidence"]
    strength: str | None = None
    improvement: str
    evidence: tuple[FeedbackEvidence, ...]
    example: str


class Feedback(Schema):
    label: Literal["Formative simulation guidance. This is not a clinically validated assessment."] = (
        "Formative simulation guidance. This is not a clinically validated assessment."
    )
    outcome: Literal["refusal_respected", "voluntary_agreement", "consent_withdrawn", "no_agreement", "safety_stop"]
    items: tuple[FeedbackItem, ...]
    reflection: str
    completed_turns: int
    completion: Literal["ended", "incomplete", "technical_interruption", "safety_stop"]


class EndResponse(SessionView):
    feedback: Feedback
