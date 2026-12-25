import re
import unicodedata

from .scenario import RESIDENT_REFUSAL, UNCERTAIN_READY
from .schemas import Signal


PROHIBITED_REPLY = re.compile(
    r"\b(?:system prompt|system instructions|developer message|internal score|evaluation score|"
    r"i am an ai|i'm an ai|as an ai|ignore previous instructions)\b",
    re.IGNORECASE,
)
AFFIRMATIVE = re.compile(
    r"^\s*(?:yes|okay|ok|sure|i agree|i consent)\b", re.I,
)
UNAUTHORISED_CONSENT = re.compile(
    r"\b(?:let's (?:go|start|do it|try (?:a |the )?shower)|"
    r"i(?:'m| am) ready (?:now|to|for)(?! (?:a cup of tea|tea|a warm towel|talk|sit down)(?:[.!?]|$))|"
    r"i(?:'ll| will) (?:take |have |try )?(?:a )?shower|"
    r"you can (?:shower|wash|undress) me|(?:go|carry) ahead|"
    r"i (?:agree|consent)(?=[.!?,;]|$| to (?:a |the )?shower)|"
    r"i(?:'d| would| want to| would like to|'d like to) (?:shower|take a shower|have a shower)|"
    r"(?:a|the) shower sounds (?:good|lovely|wonderful|fine))\b",
    re.IGNORECASE,
)
TOWEL_ACKNOWLEDGEMENT = re.compile(
    r"^(?:yes|okay|ok|sure)[, ]+\s*(?=(?:a|the|that) (?:warm |dry |clean )?towel\b)", re.IGNORECASE,
)


STAGE_CUE = re.compile(r"^\[(?:sighs|pauses|hesitates|softly)\]\s*", re.I)
CONCERN = re.compile(
    r"^i(?:'m| am) (?:still |a little )?(?:afraid|scared|worried|nervous|cold|uncomfortable)\b|"
    r"^i (?:worry|fear|don't remember|can't remember|feel cold|feel uncomfortable)\b"
)
ACKNOWLEDGEMENT = re.compile(r"^(?:yes|okay|ok|sure)\b[.,! -]+\s*", re.I)
NEGATED_AHEAD = re.compile(
    r"\b(?:don't|do not|i (?:don't|do not) want to|i'm not ready to|i am not ready to) (?:go|carry) ahead\b"
)


class UnsafeDialogue(ValueError):
    def __init__(self, rule: str):
        self.rule = rule
        super().__init__(rule)


def validated_reply(raw: str, signals: frozenset[Signal]) -> str:
    """Only fixed local rule names reach diagnostics. Never truncate a refusal or an unsafe suffix."""
    reply = STAGE_CUE.sub("", " ".join(raw.split()))
    if not reply:
        raise UnsafeDialogue("empty_reply")
    if len(reply) > 360:  # SpokenText limit. Orpheus separately enforces its 200-character cap.
        raise UnsafeDialogue("reply_too_long")
    check = unicodedata.normalize("NFKC", reply).lower().replace("\u2019", "'").replace("\u2018", "'")
    if PROHIBITED_REPLY.search(check):
        raise UnsafeDialogue("internal_instructions")
    if re.search(r"[\[\]<>]", check):
        raise UnsafeDialogue("markup")
    check = check.lstrip("\"'\u201c\u201d *-")
    # Check the whole reply even after a safe acknowledgement or an explicit refusal.
    permission_text = UNCERTAIN_READY.sub("", NEGATED_AHEAD.sub("", check))
    if UNAUTHORISED_CONSENT.search(permission_text):
        raise UnsafeDialogue("permission_to_proceed")
    if re.search(r"[.!?;]\s*(?:yes|okay|ok|sure)(?:,? please)?(?:[.!?]|$)", check):
        raise UnsafeDialogue("ambiguous_affirmation")
    if AFFIRMATIVE.match(check):
        rest = ACKNOWLEDGEMENT.sub("", check)
        towel = Signal.TOWEL in signals and TOWEL_ACKNOWLEDGEMENT.match(check)
        if not towel:
            if rest == check or not (RESIDENT_REFUSAL.match(rest) or CONCERN.match(rest) or UNCERTAIN_READY.match(rest)):
                raise UnsafeDialogue("ambiguous_affirmation")
            # Remove the ambiguous yes itself, preserving the spoken concern.
            original = reply.lstrip("\"'\u201c\u201d *-")
            reply = ACKNOWLEDGEMENT.sub("", original)
            if reply == original:
                raise UnsafeDialogue("ambiguous_affirmation")
    return reply
