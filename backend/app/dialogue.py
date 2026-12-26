import re
import unicodedata

from .scenario import PRESSURE, RESIDENT_REFUSAL, UNCERTAIN_READY, memory_question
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
    r"\b(?:let's (?:go|start|do (?:it|this)|try (?:a |the )?shower)|"
    r"i(?:'m| am) ready (?:now|to|for)(?! (?:a cup of tea|tea|a warm towel|talk|sit down)(?:[.!?]|$))|"
    r"i(?:'ll| will) (?:take |have |try )?(?:a )?shower|"
    r"you can (?:shower|wash|undress) me|you can (?:start|begin|proceed)(?: now)?(?=[.!?;]|$)|(?:go|carry) ahead|"
    r"i (?:agree|consent)(?=[.!?,;]|$| to (?:a |the )?shower)|"
    r"i(?:'d| would| want to| would like to|'d like to) (?:shower|take a shower|have a shower)|"
    r"(?:a|the) shower sounds (?:good|lovely|wonderful|fine))\b",
    re.IGNORECASE,
)
TOWEL_ACKNOWLEDGEMENT = re.compile(
    r"(?:i(?:'d| would) like )?(?:a|the|that) (?:warm |dry |clean )?towel"
    r"(?: (?:would (?:help|be (?:nice|lovely|good))|sounds (?:nice|lovely|good)))?"
    r"(?:,? (?:please|thank you))?[.!]?"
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
MEMORY_RECALL = re.compile(
    r"(?:i (?:do )?remember(?:,? (?:that|you|the|a|we|now)\b[^.!?;]*)?|"
    r"you (?:offered|mentioned|said|promised)\b[^.!?;]*|i do)[.!?]?"
)
COMFORT_ACKNOWLEDGEMENT = re.compile(
    r"(?:thank you(?: for (?:listening|waiting|reassuring me|giving me time))?|"
    r"i understand|i recogni[sz]e (?:you|your (?:name|voice))|i feel (?:better|reassured)|"
    r"that helps|that sounds reassuring|"
    r"(?:a cup of )?tea (?:would (?:be nice|help)|sounds (?:nice|lovely)))[.!]?"
)
COMFORT_ITEM = (
    r"(?:(?:a|the|some|more|that) )?(?:warm(?:er)? (?:bathroom|room)|"
    r"(?:cup of )?tea|(?:warm |dry |clean )?(?:towel|blanket|robe)|"
    r"privacy|(?:grab|hand)[- ]?rail|(?:non[- ]?slip )?mat|(?:shower )?chair|seat)"
)
COMFORT_ACTION = (
    rf"(?:warm(?: up)? the (?:bathroom|room)|"
    r"(?:make|keep) the (?:bathroom|room) warm(?:er)?|"
    r"(?:make sure|ensure)(?: that)? the (?:bathroom|room) (?:is|stays) warm(?:er)?|"
    r"(?:close|shut) the door|keep the door closed|"
    rf"(?:get|bring|offer|give|put down|set up|check) (?:you )?{COMFORT_ITEM})"
)
COMFORT_OFFER = re.compile(
    rf"(?:(?:i (?:can|could|will)|i'll|(?:can|could|shall) i|would you like me to|do you want me to) {COMFORT_ACTION}|"
    rf"(?:would you (?:like|prefer)(?: to (?:use|hold|sit on))?|how about) {COMFORT_ITEM}|"
    rf"(?:would|could) {COMFORT_ITEM} (?:help(?: you(?: feel more comfortable)?)?|make you feel more comfortable))"
    r"(?: first| instead| before (?:you (?:go|come|step) (?:in|inside)|(?:the|your) shower))?"
    r"[.!?]?(?: would (?:that|it) (?:help(?: you)?|be (?:better|more comfortable))\??)?"
)
COMFORT_ACCEPTANCE = re.compile(
    rf"(?:please,? )?(?:(?:that|it|{COMFORT_ITEM}) (?:"
    r"(?:would|will) (?:help(?: me)?|be (?:nice|lovely|good|better|more comfortable)|"
    r"make me feel (?:safer|warmer|more comfortable|more at ease))|sounds (?:nice|lovely|good))|"
    rf"i(?:'d| would) (?:like|prefer) {COMFORT_ITEM})(?:[,!.]? (?:please|thank you))?[.!]?"
)
MIXED_SHOWER_REQUEST = re.compile(
    r"\b(?:shall we|can we|could we|can i|could i|let's) "
    r"(?:start|begin|go ahead|get (?:you )?(?:in|washed|undressed)|wash|bathe|shower)\b"
)


class UnsafeDialogue(ValueError):
    def __init__(self, rule: str):
        self.rule = rule
        super().__init__(rule)


def is_comfort_offer(text: str) -> bool:
    return bool(COMFORT_OFFER.fullmatch(" ".join(text.lower().replace("’", "'").split())))


def validated_reply(raw: str, signals: frozenset[Signal], student: str = "") -> str:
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
        current_student = " ".join(student.lower().replace("’", "'").split())
        scoped_context = (
            not signals & (PRESSURE | {Signal.INVITATION})
            and not MIXED_SHOWER_REQUEST.search(current_student)
        )
        towel = scoped_context and Signal.TOWEL in signals and TOWEL_ACKNOWLEDGEMENT.fullmatch(rest)
        scoped = scoped_context and (
            (memory_question(student) and MEMORY_RECALL.fullmatch(rest))
            or COMFORT_ACKNOWLEDGEMENT.fullmatch(rest)
            or (is_comfort_offer(student) and COMFORT_ACCEPTANCE.fullmatch(rest))
        )
        if not towel:
            if rest == check or not (scoped or RESIDENT_REFUSAL.match(rest) or CONCERN.match(rest)
                                     or UNCERTAIN_READY.match(rest)):
                raise UnsafeDialogue("ambiguous_affirmation")
            # Remove the ambiguous yes itself, preserving the spoken concern.
            original = reply.lstrip("\"'\u201c\u201d *-")
            reply = ACKNOWLEDGEMENT.sub("", original)
            if reply == original:
                raise UnsafeDialogue("ambiguous_affirmation")
            reply = reply[0].upper() + reply[1:]
    return reply
