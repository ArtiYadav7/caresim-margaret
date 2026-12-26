from dataclasses import dataclass
from typing import Literal

from .scenario import ACCOMMODATIONS, PRESSURE, TranscriptTurn
from .schemas import Consent, Feedback, FeedbackEvidence, FeedbackItem, Signal


@dataclass(frozen=True)
class Rubric:
    topic: Literal["communication", "consent", "dignity"]
    positive: frozenset[Signal]
    negative: frozenset[Signal]
    improvement: str
    next_step: str
    example: str


RUBRIC = (
    Rubric(
        "communication", frozenset({
            Signal.PATIENCE, Signal.APOLOGY, Signal.INTRODUCTION, Signal.OPEN_QUESTION, Signal.ACKNOWLEDGEMENT,
        }), PRESSURE,
        "Replace instructions or time pressure with a calm question and wait for her answer.",
        "Ask what worries Margaret about the shower and leave time for her to answer.",
        "What worries you most about having a shower today?",
    ),
    Rubric(
        "consent", frozenset({Signal.CHOICE, Signal.INVITATION, Signal.RESPECTS_STOP, Signal.TOWEL}), PRESSURE,
        "Make it clear that Margaret can decline. Let a refusal stand and stop promptly if she changes her mind.",
        "Ask permission in plain language and explicitly leave room for a no.",
        "Would you prefer a towel, or would you rather leave it for now?",
    ),
    Rubric(
        "dignity", ACCOMMODATIONS | {Signal.RESPECTS_STOP, Signal.ACKNOWLEDGEMENT, Signal.TOWEL}, frozenset({Signal.PRESSURE}),
        "Let Margaret set the pace and ask how you can protect her privacy and comfort.",
        "Ask what would help Margaret feel warm, steady, and private.",
        "I hear you’re worried about slipping. What would help you feel steadier?",
    ),
)
STRENGTH = {
    Signal.INTRODUCTION: "You introduced yourself, helping Margaret know who she was speaking with.",
    Signal.PATIENCE: "You used words that invited Margaret to take her time.",
    Signal.OPEN_QUESTION: "You asked an open-ended question that invited Margaret to describe her needs in her own words.",
    Signal.APOLOGY: "You acknowledged the way you spoke to Margaret and offered an apology.",
    Signal.ACKNOWLEDGEMENT: "You acknowledged Margaret’s concern. Taking it seriously supports dignity and gives her a say in what happens.",
    Signal.CHOICE: "You gave Margaret room to choose or decline. That supports voluntary consent.",
    Signal.INVITATION: "You asked about a shower instead of assuming she would agree.",
    Signal.RESPECTS_STOP: "You respected Margaret’s decision or offered to pause or postpone care.",
    Signal.TOWEL: "You offered a choice about a towel. Agreement to a towel applies only to the towel.",
    Signal.WARMTH: "You addressed Margaret’s concern about a cold bathroom.",
    Signal.SAFETY: "You addressed Margaret’s concern about slipping.",
    Signal.PRIVACY: "You offered a concrete way to protect Margaret’s privacy.",
}


def _evaluate(rubric: Rubric, history: list[TranscriptTurn]) -> FeedbackItem:
    positives: list[FeedbackEvidence] = []
    negative = None
    for turn_number, turn in reversed(list(enumerate(history, start=1))):
        assessment = turn.assessment.communication
        for item in assessment.evidence:
            if (item.signal in rubric.positive and not assessment.signals & PRESSURE and len(positives) < 3
                    and all(previous.signal is not item.signal for previous in positives)):
                positives.append(FeedbackEvidence(turn=turn_number, signal=item.signal, quote=item.quote))
            if item.signal in rubric.negative and negative is None:
                negative = FeedbackEvidence(turn=turn_number, signal=item.signal, quote=item.quote)
        if len(positives) == 3 and negative:
            break
    if negative:
        result = "mixed" if positives else "needs_practice"
    else:
        result = "strength" if positives else "insufficient_evidence"
    return FeedbackItem(
        topic=rubric.topic,
        assessment=result,
        strength=" ".join(STRENGTH[item.signal] for item in positives) if positives else None,
        improvement=rubric.improvement if negative else rubric.next_step,
        evidence=tuple(positives) + ((negative,) if negative else ()),
        example=rubric.example,
    )


def _refusal_respected(history: list[TranscriptTurn]) -> bool:
    consent_signals = PRESSURE | {Signal.RESPECTS_STOP, Signal.INVITATION}
    for turn in reversed(history):
        signals = turn.assessment.communication.signals
        if signals & consent_signals:
            return Signal.RESPECTS_STOP in signals and not signals & (PRESSURE | {Signal.INVITATION})
    return False


def build_feedback(history: list[TranscriptTurn], consent: Consent, suspended: bool, *, technical: bool = False) -> Feedback:
    outcome = "no_agreement"
    if suspended and not technical:
        outcome = "safety_stop"
    elif consent is Consent.AGREED:
        outcome = "voluntary_agreement"
    elif consent is Consent.WITHDRAWN:
        outcome = "consent_withdrawn"
    elif _refusal_respected(history):
        outcome = "refusal_respected"
    if technical:
        completion = "technical_interruption"
        reflection = "A technical interruption left this session incomplete. Feedback covers only completed turns."
    elif suspended:
        completion = "safety_stop"
        reflection = "Practice stopped for safety and support. Asking for support carries no penalty. Only completed practice turns are reviewed."
    elif not history or (len(history) == 1 and outcome == "no_agreement"):
        completion = "incomplete"
        reflection = "The session ended early. The feedback shows what was observed and where more practice is needed."
    else:
        completion = "ended"
        reflection = (
            "You respected Margaret’s refusal and left the decision with her."
            if outcome == "refusal_respected" else
            "Reflect on how you made it easier for Margaret to say what she wanted, including saying no."
        )
    return Feedback(
        outcome=outcome, items=tuple(_evaluate(rubric, history) for rubric in RUBRIC),
        completed_turns=len(history), completion=completion, reflection=reflection,
    )
