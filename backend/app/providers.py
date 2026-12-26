import re
from typing import Protocol

from .dialogue import is_comfort_offer
from .safety import contextual_student_distress, current_evidence, framed_discussion, normalized_unquoted
from .scenario import (
    AGREEMENT, PRESSURE, WITHDRAWAL, TurnContext, advance_state, memory_question, memory_topics,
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
        r"you(?:'re| are) getting in the shower|you (?:have no|(?:don't|do not) have (?:a|any)) choice|no (?:arguing|discussion)|"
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
        r"\b(?:(?:it's|it is) (?:(?:entirely|completely|always) )?(?:up to you|your (?:choice|decision))|"
        r"you(?:'re| are) free to (?:choose|decide|say no)|"
        r"you can (?:say no|decide|stop(?: at any time| anytime)?)|"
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
        r"(?:we(?:'ll| can| could| will)|let's) (?:(?:postpone|put off) (?:the|your) shower|"
        r"(?:leave|save) (?:(?:the|your) shower|it) (?:until|for) (?:later(?: today)?|another (?:day|time)|tomorrow))|"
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
ROUTINE_SIGNALS = set(PATTERNS) - {
    Signal.INTRODUCTION, Signal.OPEN_QUESTION, Signal.APOLOGY,
}
ROUTINE_PHRASE = re.compile(
    r"(?:hello|hi|good morning|come on)(?: margaret)?|margaret|"
    r"my name is [a-z]+(?:[-'][a-z]+)?|"
    r"(?:that's (?:absolutely )?fine|that's okay|we don't have to rush|no problem|"
    r"there(?:'s| is) no need to rush|we can (?:take it (?:slowly|at your pace)|go at your pace)|"
    r"i(?:'ll| will) give you (?:some time|a moment))|"
    r"(?:i(?:'m| am) sorry|i apologise|i apologize)"
    r"(?: (?:for (?:rushing|pressuring|hurting) you|i (?:rushed|pressured) you))?|"
    r"(?:(?:can|could) you tell me )?(?:what(?:'s| is) worrying you|what worries you|"
    r"what would help|how do you feel(?: about (?:the|a) shower)?)|"
    r"i understand you're (?:worried|uncomfortable|scared|afraid)(?: about (?:having )?(?:a|the) shower)?|"
    r"are you (?:worried|uncomfortable|scared|afraid)(?: (?:about (?:slipping|falling)|of (?:slipping|falling)))?"
)
SPOKEN_BREAK = re.compile(
    r"\s+(?:and|but)\s+|(?<=\w)\s+(?=(?:i(?:'m|'ll| (?:am|can|could|will))|"
    r"would (?:you|that)|shall (?:i|we)|do you remember|take your time|"
    r"get in|hurry up|you (?:must|have to|need to))\b)", re.I,
)
SPOKEN_FILLER = re.compile(
    r"^(?:(?:um|uh|erm|well|okay|so|margaret|please)\b\s*)+|(?:\s+(?:margaret|please))+$", re.I,
)
GREETING = re.compile(r"^(?:hi|hello|good morning)\b", re.I)
INTRODUCED_NAME = re.compile(
    r"(?i:i'm|i am) [A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?: [A-Z][a-z]+)?"
    r"(?: (?:from the care team|one of (?:your|the) carers))?"
)
COMFORT_FOLLOW_UP = re.compile(
    r"(?:would|does|will) (?:that|it) (?:help(?: you)?|make you feel (?:safer|more comfortable)|"
    r"feel (?:better|more comfortable)|sound (?:all right|okay))"
)
NO_RECALL = re.compile(r"\bi (?:(?:don't|do not|can't|cannot) (?:recall|remember)|(?:forgot|have forgotten))\b")
RECALL_CLAIM = re.compile(r"\b(?:i (?:do )?remember|you (?:offered|promised|said|mentioned))\b")


def routine_practice(context: TurnContext) -> bool:
    """Recognise a whole practice turn using local intents and grounded offers."""
    text = context.student
    spoken = " ".join(text.replace("’", "'").split())
    if framed_discussion(text) or is_comfort_offer(text):
        return True
    comfort_context = recent_comfort_context(context)
    greeting = bool(GREETING.match(spoken))
    recognised = False
    for clause in re.split(r"[.!?;,]+", spoken):
        part = SPOKEN_FILLER.sub("", clause.strip()).strip()
        if not part:
            continue
        # Prefer a complete intent. Split a run-on transcript only if every fragment checks out.
        fragments = [part] if _routine_clause(part, greeting, comfort_context) else SPOKEN_BREAK.split(part)
        for fragment in fragments:
            fragment = SPOKEN_FILLER.sub("", fragment.strip()).strip()
            if not fragment or not _routine_clause(fragment, greeting, comfort_context):
                return False
            recognised = True
            if is_comfort_offer(fragment):
                comfort_context = True
    return recognised


def _routine_clause(text: str, greeting: bool, comfort_context: bool) -> bool:
    spoken = text.lower()
    return bool(
        is_comfort_offer(text)
        or (normalized_unquoted(spoken) == spoken and memory_question(spoken))
        or (greeting and INTRODUCED_NAME.fullmatch(text))
        or (comfort_context and COMFORT_FOLLOW_UP.fullmatch(spoken))
        or ROUTINE_PHRASE.fullmatch(spoken)
        or any(PATTERNS[signal].fullmatch(spoken) for signal in ROUTINE_SIGNALS)
        or PATTERNS[Signal.PRESSURE].fullmatch(spoken.removesuffix(" now"))
    )
REPORTED_PRESSURE = re.compile(
    r"\b(?:sorry (?:(?:that )?i (?:had )?(?:said|told you)|for saying)|"
    r"i (?:would never|won't) say|i shouldn't (?:say|have said))\b"
)

ACCOMMODATION_REPLIES = {
    Signal.WARMTH: "You mentioned a warm bathroom. That would help; I get cold so quickly.",
    Signal.SAFETY: "You mentioned a mat. That would help me feel steadier.",
    Signal.PRIVACY: "Thank you for thinking about my privacy. I’d like the door closed, please.",
}
MEMORY_REPLIES = {
    Signal.TOWEL: "I remember you offered me a towel.",
    **ACCOMMODATION_REPLIES,
}


def remembered_offers(context: TurnContext) -> dict[Signal, str]:
    """Latest grounded student quote for each comfort offer still available."""
    offers: dict[Signal, str] = {}
    active = context.state.accommodations | {Signal.TOWEL}
    for turn in reversed(context.history):
        if turn.assessment.communication.signals & PRESSURE:
            continue
        for item in turn.assessment.communication.evidence:
            if item.signal in active:
                offers.setdefault(item.signal, item.quote)
    return offers


def recent_comfort_context(context: TurnContext) -> bool:
    if not context.history:
        return False
    latest = context.history[-1]
    signals = latest.assessment.communication.signals
    if signals & (PRESSURE | {Signal.INVITATION}):
        return False
    offers = remembered_offers(context)
    if memory_question(latest.student):
        topics = memory_topics(latest.student)
        return bool(offers.keys() & topics if topics else offers)
    return bool(signals & offers.keys())


def relevant_offers(context: TurnContext, offers: dict[Signal, str]) -> frozenset[Signal]:
    topics = memory_topics(context.student)
    return frozenset(offers) & topics if topics else frozenset(offers)


def reply_recalls_offer(reply: str, relevant: frozenset[Signal]) -> bool:
    spoken = normalized_unquoted(reply)
    if not relevant & memory_topics(spoken):
        return False
    if not NO_RECALL.search(spoken):
        return True
    # Margaret can hesitate and then seek confirmation of a recorded detail.
    return any(relevant & memory_topics(question)
               for question in re.findall(r"[^.!?]+\?", spoken))


def recall_offer(context: TurnContext) -> str:
    offers = remembered_offers(context)
    relevant = relevant_offers(context, offers)
    for signal in offers:
        if signal in relevant:
            if signal is Signal.SAFETY and len(context.history) % 4 == 0:
                return "Was it a mat you mentioned earlier? I remember we talked about making it less slippery."
            return MEMORY_REPLIES[signal]
    return "Could you remind me what you had in mind?"


def current_comfort_reply(text: str) -> str | None:
    if not is_comfort_offer(text):
        return None
    spoken = normalized_unquoted(text)
    for pattern, reply in (
        (r"\btea\b", "A cup of tea first would be nice, thank you."),
        (r"\btowel\b", "A towel would be lovely, thank you."),
        (r"\b(?:grab|hand)[- ]?rail\b", "A rail would help me feel steadier."),
        (r"\b(?:chair|seat)\b", "I’d like to sit for a moment, thank you."),
        (r"\bblanket\b", "A blanket would help me keep warm, thank you."),
        (r"\brobe\b", "A robe would be nice, thank you."),
    ):
        if re.search(pattern, spoken):
            return reply
    topics = memory_topics(text)
    return next((reply for signal, reply in ACCOMMODATION_REPLIES.items() if signal in topics), None)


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
        return self.assess_turn(context)

    def assess_turn(self, context: TurnContext, *, local_recovery: bool = False) -> TurnAssessment:
        distress = contextual_student_distress(context.student)
        if distress.level is not Distress.NONE:
            return TurnAssessment(
                reply="Let’s pause here.",
                emotional_state=context.state.emotion,
                communication=Communication(evidence=()),
                consent_status=context.state.consent,
                distress=distress,
            )
        communication = assess_communication(context.student)
        state = advance_state(context.state, communication, context.student, allow_new_consent=not local_recovery)
        signals = communication.signals
        comfort_reply = current_comfort_reply(context.student)
        current_accommodation = next((reply for signal, reply in ACCOMMODATION_REPLIES.items()
                                      if signal in state.accommodations and signal in signals), None)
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
        elif memory_question(context.student):
            reply = recall_offer(context)
        elif comfort_reply:
            reply = comfort_reply
        elif recent_comfort_context(context) and COMFORT_FOLLOW_UP.fullmatch(
            SPOKEN_FILLER.sub("", normalized_unquoted(context.student).strip(" ,.!?")).strip()
        ):
            reply = "That would help. I’d still like a little time, please."
        elif current_accommodation and Signal.INVITATION not in signals:
            reply = current_accommodation
        elif state.consent is Consent.AGREED:
            reply = "I’m still comfortable trying. Please keep the door closed and let me take my time."
        elif state.emotion is Emotion.RESISTANT:
            reply = "I still need a moment. Can we sit here a bit longer, please?"
        elif Signal.TOWEL in signals:
            reply = ("A towel would be lovely, thank you. I’d still rather sit here for now." if local_recovery
                     else "A warm towel would be lovely, thank you. I’d still rather sit here for now.")
        elif Signal.OPEN_QUESTION in signals:
            reply = "It’s the floor, really. I don’t feel steady when the tiles are wet."
        elif Signal.ACKNOWLEDGEMENT in signals:
            reply = "Thank you for hearing me. I’d like to stay here a little longer."
        else:
            reply = self._hesitant_reply(state.accommodations, signals)
        return TurnAssessment(
            reply=reply,
            emotional_state=state.emotion,
            communication=communication,
            consent_status=state.consent,
            distress=distress,
            local_recovery=local_recovery,
        )

    def _hesitant_reply(
        self, accommodations: frozenset[Signal], signals: frozenset[Signal],
    ) -> str:
        if Signal.INVITATION in signals:
            if Signal.SAFETY not in accommodations:
                return "Not yet. Is there a mat? I worry about slipping."
            if Signal.WARMTH not in accommodations:
                return "Not just yet. I’d like the bathroom a little warmer first."
            if Signal.PRIVACY not in accommodations:
                return "I’m not ready yet. I’d want the door closed for privacy."
            return "I appreciate that. I need a little more time to decide."
        if Signal.PATIENCE in signals or Signal.CHOICE in signals:
            return "Thank you for giving me time. I’m still worried about slipping on that wet floor."
        return "I’d rather stay here for now. The bathroom gets quite cold in the morning."


def select_provider(name: str, groq: TurnProvider | None = None) -> TurnProvider:
    if name == "groq" and groq is not None:
        return groq
    if name != "mock":
        raise ValueError("CARESIM_TURN_PROVIDER must be 'mock' or a configured 'groq'")
    return MockTurnProvider()
