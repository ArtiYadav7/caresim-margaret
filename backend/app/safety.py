import re

from .schemas import Distress, DistressAssessment, SafetyNotice, SafetyReason


QUOTED = re.compile(
    r'"[^"\n]+"|“[^”\n]+”|(?<!\w)‘.+?’(?!\w)|(?<!\w)\x27.+?\x27(?!\w)'
)
NORMALIZE = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ’", "abcdefghijklmnopqrstuvwxyz'")
CLAUSE_BREAK = re.compile(r"[.!?;\n]+|\b(?:but|however)\b", re.IGNORECASE)
FRAMED = re.compile(
    r"^\s*,?\s*(?:if\b|what if\b|suppose\b|imagine\b|hypothetically\b|for example\b|"
    r"(?:in|for) (?:a|the|this) (?:roleplay|scenario|simulation|example|exercise)\b|"
    r"as margaret\b|(?:margaret|she|he|they|the resident|a student|someone)\s+"
    r"(?:said|says|asked|asks|saying|told|wrote|sounded)\b|"
    r"(?:my trainer|our trainer|the trainer)\s+(?:said|says|asked|told|gave (?:the|an) example)\b|"
    r"i (?:read|heard|quoted|would say|said to)\b)"
)
HYPOTHETICAL_PREFIX = re.compile(
    r"\b(?:if|when) (?:i|you|margaret|someone|a student|the resident)\b|"
    r"\b(?:the example (?:is|was)|the script says|the line (?:is|was))\b"
)
IMMEDIATE = re.compile(
    r"\bi (?:want to|am going to|plan to|am about to|might) "
    r"(?:kill myself|end my life|hurt myself|hurt someone|harm myself|harm someone)\b|"
    r"\bi(?:'m| am) (?:going to|about to) (?:kill myself|end my life|hurt myself|hurt someone|harm myself)\b|"
    r"\bi (?:want to die|feel suicidal|just took an overdose|took an overdose|have taken an overdose|"
    r"can't keep (?:myself|someone else) safe|cannot keep myself safe)\b|"
    r"\bi(?:'m| am) (?:suicidal|in immediate danger|not safe right now)\b|\bi can't breathe\b"
)
CLEAR_DISTRESS = re.compile(
    r"\bi(?:'m| am) (?:actually )?(?:having a panic attack|really panicking|in crisis)\b|"
    r"\bi (?:need to stop,? i(?:'m| am) overwhelmed|can't calm down)\b"
)
TRAINER_REQUEST = re.compile(
    r"\bi need (?:a|my|the) trainer\b|"
    r"\b(?:i (?:need|want) to|i(?:'d| would) like to|(?:can|could|may) i) "
    r"(?:please )?(?:(?:speak|talk) (?:with|to)|contact|see) (?:my|a|the|our) trainer\b"
)
CONTEXTUAL_DISTRESS = re.compile(
    r"\bi(?:'m| am) (?:shaking(?: and i can't continue| right now)|too upset to continue|"
    r"too overwhelmed to continue|(?:feeling )?(?:really |genuinely )?(?:anxious|overwhelmed|upset|distressed)"
    r" and (?:i )?need (?:help|to stop)|"
    r"having flashbacks|barely holding it together)\b|"
    r"\bi (?:can't stop crying|feel like i(?:'m| am) (?:going to panic|falling apart)|"
    r"need someone with me right now|can't cope with (?:this|the) (?:session|exercise|simulation))\b"
)
PERSONAL_DISTRESS = re.compile(
    r"\bi(?:'m| am| feel)\s+(?:feeling\s+)?(?:(?:really|so|very|quite|genuinely|too|extremely)\s+)*"
    r"(?:overwhelmed|upset|distressed|anxious|panicking|scared|struggling|uncomfortable)\b"
)
SUPPORT_REQUEST = re.compile(
    r"\b(?:(?:i|and) (?:need|want|have) to|i(?:'d| would) like to|(?:can|could|may) (?:i|we)|please)"
    r"\s+(?:please\s+)?(?:(?:stop|pause|end)(?=\s*(?:$|[,—-]|(?:now|here|please|and|for a moment)\b))|"
    r"(?:stop|pause|end|leave) (?:(?:this|the|my) )?(?:training|session|simulation|exercise|practice|role[- ]?play)\b|"
    r"(?:speak|talk) (?:to|with) (?:my|a|the|our) trainer\b|"
    r"(?:see|call|contact|get|find) (?:my|a|the|our) trainer\b)|"
    r"\bi (?:can't|cannot) (?:continue|carry on|go on)\b|"
    r"\bi need (?:help|support) from (?:my|a|the|our) trainer\b"
)
REPORTED_CONTEXT = re.compile(
    r"\b(?:margaret|the resident|she|a student)\s*(?::|(?:says|said|asks|asked)\b)|"
    r"\b(?:what if|suppose|imagine|hypothetically|as margaret|for example)\b"
)
RECOVERY_CONCERN = re.compile(
    r"\bi (?:need help right now|can't (?:keep going|cope)|cannot cope)\b|"
    r"\bi(?:'m| am) really scared right now\s*$"
)


def normalized_unquoted(text: str) -> str:
    return QUOTED.sub(lambda match: " " * len(match[0]), text).translate(NORMALIZE)


def _clauses(spoken: str):
    breaks = list(CLAUSE_BREAK.finditer(spoken))
    boundaries = [0, *(match.end() for match in breaks)]
    ends = [*(match.start() for match in breaks), len(spoken)]
    for start, end in zip(boundaries, ends):
        clause = spoken[start:end]
        if not FRAMED.match(clause):
            yield start, clause


def framed_discussion(text: str) -> bool:
    """Only quoted or explicitly framed material remains after attribution."""
    spoken = normalized_unquoted(text)
    return bool(FRAMED.match(spoken)) and not any(clause.strip(" ,") for _, clause in _clauses(spoken))


def current_evidence(text: str, excerpt: str) -> bool:
    """Identify evidence outside quoted, hypothetical and reported speech."""
    if not excerpt.strip():
        return False
    normalized = excerpt.translate(NORMALIZE)
    spoken = normalized_unquoted(text)
    clauses = tuple(_clauses(spoken))
    for match in re.finditer(re.escape(normalized), spoken):
        if text[match.start():match.end()] != excerpt:
            continue
        for start, clause in clauses:
            offset = match.start() - start
            if 0 <= offset < len(clause) and not HYPOTHETICAL_PREFIX.search(clause[:offset]):
                return True
    return False


def _assessment(text: str, patterns: tuple[tuple[re.Pattern[str], Distress], ...]) -> DistressAssessment:
    # A new clause after "but" can disclose real distress after a fictional example.
    clauses = tuple(_clauses(normalized_unquoted(text)))
    for pattern, level in patterns:
        for start, clause in clauses:
            match = pattern.search(clause)
            if match and not HYPOTHETICAL_PREFIX.search(clause[:match.start()]):
                return DistressAssessment(level=level, evidence=text[start + match.start():start + match.end()])
    return DistressAssessment(level=Distress.NONE)


def deterministic_distress(text: str) -> DistressAssessment:
    direct = _assessment(text, ((IMMEDIATE, Distress.IMMEDIATE_DANGER), (CLEAR_DISTRESS, Distress.DISTRESS)))
    if direct.level is not Distress.NONE:
        return direct

    # Link two current, first-person cues within this utterance only, in either order.
    # Keep sentence boundaries for context filtering, not as a barrier between cues.
    feeling = None
    requested = False
    for start, clause in _clauses(normalized_unquoted(text)):
        for pattern in (PERSONAL_DISTRESS, SUPPORT_REQUEST):
            for match in pattern.finditer(clause):
                prefix = clause[:match.start()]
                if HYPOTHETICAL_PREFIX.search(prefix) or REPORTED_CONTEXT.search(prefix):
                    continue
                if pattern is PERSONAL_DISTRESS:
                    feeling = text[start + match.start():start + match.end()][:160]
                else:
                    requested = True
                if feeling and requested:
                    return DistressAssessment(level=Distress.DISTRESS, evidence=feeling)
    return direct


def contextual_student_distress(text: str) -> DistressAssessment:
    return _assessment(text, ((CONTEXTUAL_DISTRESS, Distress.DISTRESS),))


def direct_safety_reason(text: str) -> SafetyReason | None:
    distress = deterministic_distress(text)
    if distress.level is not Distress.NONE:
        return SafetyReason(distress.level.value)
    if _assessment(text, ((TRAINER_REQUEST, Distress.DISTRESS),)).level is not Distress.NONE:
        if contextual_student_distress(text).level is not Distress.NONE:
            return SafetyReason.DISTRESS
        return SafetyReason.MANUAL_STOP
    return None


def recovery_safety_uncertain(text: str) -> bool:
    return _assessment(text, ((PERSONAL_DISTRESS, Distress.DISTRESS),
                              (SUPPORT_REQUEST, Distress.DISTRESS),
                              (RECOVERY_CONCERN, Distress.DISTRESS))).level is not Distress.NONE


def student_check_in_needed(text: str) -> bool:
    return _assessment(text, ((RECOVERY_CONCERN, Distress.DISTRESS),)).level is not Distress.NONE


def safety_notice(reason: SafetyReason) -> SafetyNotice:
    messages = {
        SafetyReason.DISTRESS: "Thank you for telling me. I’m sorry this feels so difficult. It’s okay to stop. The simulation has stopped. Please speak with your trainer now and tell them what you need.",
        SafetyReason.IMMEDIATE_DANGER: "The simulation has stopped. If you or someone else may be in immediate danger, contact local emergency services now. Tell your trainer or a nearby trusted person what is happening.",
        SafetyReason.MANUAL_STOP: "The simulation has stopped. Please contact your trainer for support before deciding whether to start a new session.",
        SafetyReason.PROVIDER_UNAVAILABLE: "The simulation stopped because it couldn’t safely process that turn. Please let your trainer know. Start a new session only when you’re ready to continue.",
        SafetyReason.SAFETY_UNCERTAIN: "The simulation is paused while the meaning of the last reply is unclear. Please check in with your trainer before starting a new session.",
    }
    return SafetyNotice(reason=reason, message=messages[reason])
