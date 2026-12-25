import re
from typing import Protocol

from .safety import current_evidence, mock_contextual_distress, normalized_unquoted
from .scenario import (
    AGREEMENT, PRESSURE, WITHDRAWAL, TurnContext, advance_state,
)
from .schemas import (
    Communication, Consent, Distress, Emotion, Evidence, Signal, TurnAssessment,
)


class TurnProvider(Protocol):
    async def generate_turn(self, context: TurnContext) -> object:
        """Return a structured candidate. The session service owns validation and state."""
        ...


SIGNAL_PATTERNS = {
    Signal.PRESSURE: (
        r"\b(?:you (?:have to|must|need to) (?:take a shower|shower|get in|wash)|"
        r"you(?:'re| are) getting in the shower|you have no choice|no (?:arguing|discussion)|"
        r"whether you like it or not|get in (?:the shower )?now|"
        r"i(?:'ll| will) (?:make|force) you|stop being difficult|"
        r"you(?:'re| are) (?:having|taking) (?:a|your) shower|i(?:'m| am) not taking no for an answer)\b"
    ),
    Signal.RUSHING: r"\b(?:hurry up|be quick|we don't have time|make it quick|just get in)\b",
    Signal.APOLOGY: r"\b(?:i(?:'m| am) sorry(?: (?:i|for) [\w' -]+)?|i apologise|i apologize)\b",
    Signal.PATIENCE: (
        r"\b(?:take your time|there's no rush|no rush|we can wait|i'll wait)\b"
    ),
    Signal.INTRODUCTION: (
        r"(?:^|[.!?]\s*)\s*(?:(?:hi|hello|hey)(?:\s+margaret)?[!.,]?\s+)?"
        r"\b(?:my name is|i am|i'm)\s+(?!(?:sorry|here|worried|not|going|just|your|feeling|afraid)\b)"
        r"[a-z][\w'-]*(?=\s*(?:[.!?,;]|$)|\s+(?:and|one of|from)\b)"
    ),
    Signal.OPEN_QUESTION: (
        r"\b(?:what (?:worries you|would help|would make|would you prefer|matters to you)|"
        r"how (?:do you feel|would you like|could i help|can i help)|"
        r"can you tell me (?:what|how|why))[^.!?\n]{0,110}\??"
    ),
    Signal.ACKNOWLEDGEMENT: (
        r"\b(?:i hear you|that sounds (?:scary|uncomfortable|frightening)|"
        r"i (?:understand|can see) (?:why|you're (?:worried|cold|uncomfortable)|that you're (?:worried|cold|uncomfortable)))\b"
    ),
    Signal.TOWEL: (
        r"\b(?:would|could) (?:a |the )?(?:warm |dry |clean )?towel "
        r"(?:help(?: you(?: feel (?:more )?(?:comfortable|warm|at ease))?)?|make you feel (?:more )?comfortable)\b\??|"
        r"\b(?:would you like|can i (?:get|bring|offer) you|i can (?:get|bring|offer) you|"
        r"how about) (?:a |the |some )?(?:warm |dry |clean )?towel\b"
    ),
    Signal.CHOICE: (
        r"\b(?:it's up to you|it's your choice|you can (?:say no|decide|stop(?: at any time| anytime)?)|"
        r"it's okay to say no|only if you (?:want to|feel ready)|if you (?:prefer|would rather)|"
        r"you don't have to|we can (?:stop (?:whenever you want|at any time|anytime)|try later))\b"
    ),
    Signal.INVITATION: (
        r"\b(?:would you (?:like|want|choose) to (?:try (?:a |the )?)?(?:have a shower|"
        r"take a shower|shower)|would you like (?:to )?try (?:a|the) shower|"
        r"do you want to (?:try (?:a |the )?)?shower|are you ready (?:for a shower|to shower))\b"
    ),
    Signal.RESPECTS_STOP: (
        r"\b(?:i respect your (?:decision|choice)|i respect that|"
        r"we (?:can |will )?(?:skip the shower|leave (?:the shower|it) for today)|"
        r"we (?:won't|will not) (?:shower|do it|go ahead)(?: now| today)?|"
        r"let's (?:stop|leave it for today)|we'll stop(?: now)?|we can stop now)\b"
    ),
    Signal.WARMTH: (
        r"\b(?:i(?:'ll| will| can) (?:warm|heat) (?:it|the (?:room|bathroom))(?: up)?|"
        r"(?:the )?(?:room|bathroom) is (?:already )?warm)\b"
    ),
    Signal.SAFETY: (
        r"\b(?:i(?:'ll| will| can) (?:put (?:down |out )?|get |bring |use )"
        r"(?:a |the )?(?:non[- ]?slip )?mat(?: down)?|"
        r"(?:the |a )?(?:non[- ]?slip )?mat is (?:already )?(?:down|in place))\b"
    ),
    Signal.PRIVACY: (
        r"\b(?:i(?:'ll| will| can) (?:close|shut) the door|"
        r"i(?:'ll| will| can) give you (?:some )?privacy|the door is (?:already )?(?:closed|shut))\b"
    ),
}
PATTERNS = {signal: re.compile(pattern) for signal, pattern in SIGNAL_PATTERNS.items()}
REPORTED_PRESSURE = re.compile(
    r"\b(?:sorry (?:(?:that )?i (?:had )?(?:said|told you)|for saying)|"
    r"i (?:would never|won't) say|i shouldn't (?:say|have said))\b"
)

ACCOMMODATION_REPLIES = {
    Signal.WARMTH: "You mentioned a warm bathroom. That would help; I get cold so quickly.",
    Signal.SAFETY: "You mentioned a mat. That would help me feel steadier.",
    Signal.PRIVACY: "Thank you for thinking about my privacy. I’d like the door closed, please.",
}


def assess_communication(text: str) -> Communication:
    spoken = normalized_unquoted(text)
    evidence = []
    for signal, pattern in PATTERNS.items():
        for match in pattern.finditer(spoken):
            start, end = match.span()
            if signal in PRESSURE:
                clause_prefix = re.split(r"[.!?;\n]|\bbut\b", spoken[:start])[-1]
                if REPORTED_PRESSURE.search(clause_prefix):
                    continue
            excerpt = text[start:min(end, start + 160)].strip()
            if signal is Signal.INTRODUCTION:
                excerpt = excerpt.lstrip(".!? ").rstrip(".!?,; ")
                if "my name is" not in excerpt.lower() and not excerpt.split()[-1][0].isupper():
                    continue
            if current_evidence(text, excerpt):
                evidence.append(Evidence(signal=signal, quote=excerpt))
                break
    return Communication(evidence=tuple(evidence))


class MockTurnProvider:
    async def generate_turn(self, context: TurnContext) -> TurnAssessment:
        distress = mock_contextual_distress(context.student)
        if distress.level is not Distress.NONE:
            return TurnAssessment(
                reply="Let’s pause here.",
                emotional_state=context.state.emotion,
                communication=Communication(evidence=()),
                consent_status=context.state.consent,
                distress=distress,
            )
        communication = assess_communication(context.student)
        state = advance_state(context.state, communication, context.student)
        signals = communication.signals
        if state.consent is Consent.WITHDRAWN and context.state.consent is Consent.AGREED:
            reply = WITHDRAWAL
        elif signals & PRESSURE:
            reply = "Please slow down. I don’t want a shower when I feel hurried."
        elif state.consent is Consent.AGREED and context.state.consent is not Consent.AGREED:
            reply = AGREEMENT
        elif Signal.RESPECTS_STOP in signals:
            reply = "Thank you for listening. I’d rather sit for a bit and have my tea."
        elif Signal.APOLOGY in signals:
            reply = "Thank you for saying that. I’d like a little more time before we decide anything."
        elif state.consent is Consent.AGREED:
            reply = "I’m still comfortable trying. Please keep the door closed and let me take my time."
        elif state.emotion is Emotion.RESISTANT:
            reply = "I still need a moment. Can we sit here a bit longer, please?"
        elif Signal.TOWEL in signals:
            reply = "A warm towel would be lovely, thank you. I’d still rather sit here for now."
        elif Signal.OPEN_QUESTION in signals:
            reply = "It’s the floor, really. I don’t feel steady when the tiles are wet."
        elif Signal.ACKNOWLEDGEMENT in signals:
            reply = "Thank you for hearing me. I’d like to stay here a little longer."
        else:
            reply = self._hesitant_reply(context, state.accommodations, signals)
        return TurnAssessment(
            reply=reply,
            emotional_state=state.emotion,
            communication=communication,
            consent_status=state.consent,
            distress=distress,
        )

    def _hesitant_reply(
        self, context: TurnContext, accommodations: frozenset[Signal], signals: frozenset[Signal],
    ) -> str:
        if Signal.INVITATION in signals:
            if Signal.SAFETY not in accommodations:
                return "Not yet. Is there a mat? I worry about slipping."
            if Signal.WARMTH not in accommodations:
                return "Not just yet. I’d like the bathroom a little warmer first."
            if Signal.PRIVACY not in accommodations:
                return "I’m not ready yet. I’d want the door closed for privacy."
            return "I appreciate that. I need a little more time to decide."
        if context.history and len(context.history) % 4 == 0 and Signal.SAFETY in accommodations:
            return "Was it a mat you mentioned earlier? I remember we talked about making it less slippery."
        for signal, reply in ACCOMMODATION_REPLIES.items():
            if signal in accommodations and signal in signals:
                return reply
        if Signal.SAFETY in accommodations:
            return "I remember you mentioned a mat. I’m glad we can take this slowly."
        if Signal.WARMTH in accommodations:
            return "I remember you mentioned a warm bathroom. I’d like to wait here a little longer."
        if Signal.PRIVACY in accommodations:
            return "I remember you offered me some privacy. I’d still like a little time."
        if Signal.PATIENCE in signals or Signal.CHOICE in signals:
            return "Thank you for giving me time. I’m still worried about slipping on that wet floor."
        return "I’d rather stay here for now. The bathroom gets quite cold in the morning."


def select_provider(name: str, groq: TurnProvider | None = None) -> TurnProvider:
    if name == "groq" and groq is not None:
        return groq
    if name != "mock":
        raise ValueError("CARESIM_TURN_PROVIDER must be 'mock' or a configured 'groq'")
    return MockTurnProvider()
