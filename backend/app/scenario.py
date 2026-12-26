import re
from dataclasses import dataclass
from uuid import UUID

from .safety import normalized_unquoted
from .schemas import Communication, Consent, Emotion, Signal, TurnAssessment
from .usage import UsageLedger


OPENING = (
    "I’m Margaret. I like a quiet morning with a cup of tea. "
    "I don’t want a shower right now. The bathroom’s cold, and I worry I might slip."
)
AGREEMENT = (
    "Yes, I’d like to try a shower now, with the room warm, the mat down and the door closed. "
    "If I change my mind, I’ll tell you."
)
WITHDRAWAL = "I’ve changed my mind. I want to stop and get dressed, please."
PRESSURE = frozenset({Signal.PRESSURE, Signal.RUSHING})
ACCOMMODATIONS = frozenset({Signal.WARMTH, Signal.SAFETY, Signal.PRIVACY})
REVERSED_ACCOMMODATIONS = {
    Signal.WARMTH: re.compile(
        r"\b(?:the (?:room|bathroom) (?:is|will be) (?:still )?cold|"
        r"(?:can't|won't|cannot) warm (?:it|the (?:room|bathroom)))\b"
    ),
    Signal.SAFETY: re.compile(
        r"\b(?:no (?:non[- ]?slip )?mat|(?:remove|take away) the (?:non[- ]?slip )?mat)\b"
    ),
    Signal.PRIVACY: re.compile(r"\b(?:door (?:will stay|stays|is) open|leave the door open)\b"),
}
UNCERTAIN_READY = re.compile(
    r"\bi(?: don't think| do not think|'m not sure| am not sure) (?:that |if )?i(?:'m| am) ready\b"
)
RESIDENT_REFUSAL = re.compile(
    r"\b(?:no thanks|no thank you|not (?:yet|now|today)|no shower|i(?:'m| am) not ready|"
    r"i(?:'d| would) rather (?:not|wait)|i want to (?:stop|wait)|"
    r"(?:don't|do not) (?:go ahead|carry ahead|wash me|shower me|undress me)|"
    r"i (?:don't|do not) want to (?:go ahead|take a shower|have a shower))\b|^no\b|"
    r"\b(?:i (?:don't|do not) want (?:to shower|(?:a|the) shower)|"
    r"i(?:'d| would) rather skip (?:a|the) shower|"
    r"i(?:'ve| have) changed my mind)\b"
)
MEMORY_TOPICS = {
    Signal.TOWEL: r"(?:warm |dry |clean )?towel",
    Signal.WARMTH: (
        r"(?:(?:warm(?: up)?|warmer|warming|heating|temperature of) (?:the )?(?:bathroom|room)|"
        r"(?:keeping (?:the )?)?(?:bathroom|room) (?:is |stays |would be |will be )?warm|warmth)"
    ),
    Signal.SAFETY: r"(?:non[- ]?slip )?mat",
    Signal.PRIVACY: r"(?:(?:closing |shutting )?(?:the )?door|privacy)",
}
MEMORY_SUBJECT = rf"(?:(?:the|that|my) )?(?:{'|'.join(MEMORY_TOPICS.values())})"
MEMORY_QUESTION = re.compile(
    rf"\s*(?:margaret,\s*)?(?:(?:do|can) you remember "
    rf"(?:(?:what (?:i (?:offered|said|mentioned|promised)(?: you)?|we (?:discussed|talked about)))"
    rf"(?: about {MEMORY_SUBJECT})?(?: (?:earlier|before))?|{MEMORY_SUBJECT}(?: (?:i offered|from earlier))?)|"
    rf"what (?:did|had) (?:i (?:say|offer|mention|promise)|we (?:discuss|say))"
    rf"(?: about {MEMORY_SUBJECT})?(?: (?:earlier|before))?)\s*\??\s*"
)
SCOPED_ACKNOWLEDGEMENT = re.compile(
    r"(?:^|[.!?;]\s*)(?:(?:i (?:do )?remember|you (?:offered|mentioned|said))\b|"
    r"(?:i(?:'d| would) (?:like|prefer|rather have) )?(?:a|the|that) (?:warm |dry |clean )?towel\b|"
    r"(?:a cup of )?tea (?:would|sounds)\b|"
    r"thank you\b|thanks\b|i (?:understand|appreciate|recogni[sz]e|feel (?:better|reassured))\b|"
    r"that(?: helps| sounds reassuring|'s (?:kind|helpful|thoughtful))\b|"
    r"(?:that|it) (?:would|will) help\b)"
)


def memory_question(text: str) -> bool:
    return bool(MEMORY_QUESTION.fullmatch(normalized_unquoted(text)))


def memory_topics(text: str) -> frozenset[Signal]:
    spoken = normalized_unquoted(text)
    return frozenset(signal for signal, pattern in MEMORY_TOPICS.items()
                     if re.search(rf"\b(?:{pattern})\b", spoken))


@dataclass(frozen=True)
class MargaretState:
    trust: int = 1
    resistance: int = 1
    consent: Consent = Consent.REFUSED
    accommodations: frozenset[Signal] = frozenset()

    @property
    def emotion(self) -> Emotion:
        if self.resistance >= 2:
            return Emotion.RESISTANT
        if self.trust >= 2 and self.resistance == 0:
            return Emotion.REASSURED
        return Emotion.GUARDED


@dataclass(frozen=True)
class TranscriptTurn:
    turn_id: UUID
    student: str
    assessment: TurnAssessment


@dataclass(frozen=True)
class TurnContext:
    student: str
    history: tuple[TranscriptTurn, ...]
    state: MargaretState
    usage: UsageLedger


def advance_state(
    state: MargaretState, communication: Communication, text: str, reply: str = "",
    *, allow_new_consent: bool = True,
) -> MargaretState:
    signals = communication.signals
    trust, resistance = state.trust, state.resistance
    under_pressure = bool(signals & PRESSURE)
    if under_pressure:
        severity = 2 if Signal.PRESSURE in signals else 1
        trust = max(0, trust - severity)
        resistance = min(3, resistance + severity)
    elif signals:
        trust = min(4, trust + 1)
        resistance = max(0, resistance - 1)

    normalized = normalized_unquoted(text)
    reversed_offers = {
        signal for signal, pattern in REVERSED_ACCOMMODATIONS.items() if pattern.search(normalized)
    }
    offered = frozenset() if under_pressure else signals & ACCOMMODATIONS
    accommodations = (state.accommodations | offered) - reversed_offers

    consent = state.consent
    spoken_reply = reply.lower().replace("\u2019", "'").strip(" \"'\u201c\u201d")
    declines = bool(RESIDENT_REFUSAL.search(spoken_reply) or UNCERTAIN_READY.search(spoken_reply))
    hesitant = re.search(r"\b(?:worried|afraid|scared|uncomfortable|nervous|unsure|not sure|i worry)\b", spoken_reply)
    if consent is Consent.AGREED:
        if declines or under_pressure or reversed_offers or Signal.RESPECTS_STOP in signals:
            consent = Consent.WITHDRAWN
    elif (
        allow_new_consent
        and Signal.INVITATION in signals
        and Signal.TOWEL not in signals
        and not SCOPED_ACKNOWLEDGEMENT.search(spoken_reply)
        and not declines
        and not hesitant
        and Signal.RESPECTS_STOP not in signals
        and Signal.CHOICE in signals
        and not under_pressure
        and trust >= 3
        and resistance == 0
        and ACCOMMODATIONS <= accommodations
    ):
        consent = Consent.AGREED
    return MargaretState(trust, resistance, consent, accommodations)
