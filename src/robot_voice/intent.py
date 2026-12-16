"""Text to intent: a deterministic keyword grammar, robot-agnostic.

Rules are checked in a fixed priority so the outcome never depends on word
order or on a model: **stop** first (always, at any confidence, whoever is
addressed), then status, come, sit, stand, turn, walk.  A command below the
confidence threshold becomes :attr:`Action.REPEAT` ("say again?"), never a
guess.  Speech recognisers mishear short words; the few mishearings seen in
testing ("set" for "sit") are listed explicitly rather than fuzzy-matched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import StrEnum


class Action(StrEnum):
    """What a command asks for (or why nothing will happen)."""

    STOP = "stop"
    SIT = "sit"
    STAND = "stand"
    WALK = "walk"
    TURN = "turn"
    COME = "come"
    STATUS = "status"
    #: Heard and addressed to us, but not a command we know.
    UNKNOWN = "unknown"
    #: Heard something command-like, below the confidence threshold.
    REPEAT = "repeat"
    #: Addressed to another robot (or not addressed when a name is required).
    IGNORED = "ignored"
    #: Nothing intelligible was said.
    NONE = "none"


#: Actions that move the robot (as opposed to talking or posture changes).
MOTIONS = frozenset({Action.WALK, Action.TURN, Action.COME})


@dataclass(frozen=True)
class Intent:
    """A parsed command: action, distance or angle, addressee, confidence."""

    action: Action
    text: str
    confidence: float = 1.0
    #: Signed metres for WALK: negative walks backwards.
    distance_m: float | None = None
    #: Signed degrees for TURN: positive turns left (counter-clockwise).
    angle_deg: float | None = None
    #: The robot name the operator used, if any.
    addressee: str | None = None
    #: What the low-confidence REPEAT would have been.
    guess: Action | None = None
    #: For SIT: "sit" (a real sit, where the robot has one) or "lie" (lie down).
    variant: str | None = None

    def to_dict(self) -> dict[str, object]:
        """JSON-ready form of the intent."""
        return {
            "action": self.action.value,
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "distance_m": self.distance_m,
            "angle_deg": self.angle_deg,
            "addressee": self.addressee,
            "guess": self.guess.value if self.guess else None,
            "variant": self.variant,
        }


_NUMBER_WORDS = {
    "zero": 0,
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "to": 2,  # "walk forward to meters": speech recognizer's homophone
    "too": 2,
    "three": 3,
    "four": 4,
    "for": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
    "half": 0.5,
    "quarter": 0.25,
}
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + ")"
_HALF = r"(?:\s+and\s+a\s+half)?"
_UNITS = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "centimetres": 0.01,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "step": 0.3,
    "steps": 0.3,
    "pace": 0.6,
    "paces": 0.6,
}
_UNIT = r"(" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")\b"
_DISTANCE = re.compile(rf"\b{_NUM}{_HALF}\s*(?:of\s+a\s+)?{_UNIT}")
_HALF_UNIT = re.compile(rf"\bhalf\s+a\s+{_UNIT}")
_DEGREES = re.compile(rf"\b{_NUM}\s*(?:degrees?|deg|°)")

_STOP = re.compile(
    r"\b(stop\w*|halt|freeze|abort|emergency|whoa|hold on|hold it|wait|stay"
    r"|stand still|don'?t move|do not move|cancel)\b"
)
_STATUS = re.compile(
    r"\b(status|report|how are you|what are you doing|what'?s up|battery"
    r"|where are you|are you ok(ay)?)\b"
)
_COME = re.compile(
    r"\b(come( here| to me| over( here)?| back)?|follow me|over here|to me)\b"
)
_SIT = re.compile(
    r"\b(sit( down)?|sat|set down|sits|sid|lie down|lay down|lie|get down"
    r"|go to sleep|rest|crouch)\b|^(down|set)$"
)
_STAND = re.compile(r"\b(stand( up)?|get up|rise|up)\b")
_TURN = re.compile(r"\b(turn|rotate|spin|face|pivot|left|right|around)\b")
_WALK = re.compile(
    r"\b(walk|go|move|step|forward|ahead|straight|backwards?|backward|back up"
    r"|reverse|advance|march)\b"
)
_BACKWARD = re.compile(r"\b(back(ward)?s?|reverse|back up)\b")
#: Tricks and gestures a Go2 profile does not do: never read "do a back flip"
#: as "walk back".
_TRICK = re.compile(
    r"\b(flip|jump|dance|wave|roll|shake|beg|fetch|bark|sing|play|hello|paw)\b"
)
#: Whole-utterance mishearings seen from speech recognizer on one-word commands.  Short
#: noises that sound like "stop" are read as stop: a stop that wasn't meant is
#: always safe, a missed one is not.
MISHEARD: dict[str, str] = {
    "top": "stop",
    "sop": "stop",
    "stob": "stop",
    "stuff": "stop",
    "stoff": "stop",
    "stopp": "stop",
    "soft": "stop",
    "no": "stop",  # what people shout at a dog to stop it
    "nope": "stop",
    "hold": "stop",
    "holt": "stop",
    # "Stop" from across a reverberant room: the "t" and "p" smear away
    # (the hearing matrix, docs/iterations/2026-12-08-10-ears-room-hearing.md).
    "so": "stop",
    "saw": "stop",
    "son": "stop",
    "song": "stop",
    "soap": "stop",
    "soak": "stop",
    "sup": "stop",
    "set": "sit",
    "sir": "sit",
    "s e": "sit",
    "seat": "sit",
    "sand up": "stand up",
    "stan up": "stand up",
}
_LITTLE = re.compile(r"\b(a (little|bit)|slightly|a touch)\b")


def _number(word: str) -> float:
    return float(word) if word[0].isdigit() else float(_NUMBER_WORDS[word])


def normalise(text: str) -> str:
    """Lower case, punctuation to spaces, single-spaced."""

    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9.'°\- ]+", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)  # keep decimal points
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class RobotNames:
    """What a robot answers to, and the names of the others it shares a room with.

    Names are matched as whole words at the start of an utterance, after an
    optional "hey"/"ok".  Speech recognisers write "Go2" several ways.
    """

    own: tuple[str, ...] = (
        "go2",
        "go 2",
        "go two",
        "go too",
        "go to",  # how speech recognizer usually writes "Go2,"
        "dog",
        "doggy",
        "doggo",
        "robot",
        "puppy",
    )
    others: tuple[str, ...] = (
        "h1",
        "h 1",
        "h one",
        "g1",
        "g 1",
        "g one",
        "dexi",
        "dexy",
        "drone",
    )


@dataclass
class IntentParser:
    """``parse(text, stt_confidence) -> Intent``; stateless and deterministic."""

    names: RobotNames = field(default_factory=RobotNames)
    #: Below this recogniser confidence, a non-stop command is not acted on.
    min_confidence: float = 0.3
    #: Only act when addressed by name ("Go2, sit"); stop is always obeyed.
    require_name: bool = False
    default_walk_m: float = 1.0
    default_turn_deg: float = 90.0
    _prefix: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        names = sorted(self.names.own + self.names.others, key=len, reverse=True)
        alternatives = "|".join(re.escape(n) for n in names)
        self._prefix = re.compile(rf"^(?:(?:hey|hi|ok|okay|yo)\s+)?({alternatives})\b")

    def _addressee(self, text: str) -> tuple[str | None, str]:
        match = self._prefix.match(text)
        if not match:
            return None, text
        return match.group(1), text[match.end() :].strip(" ,")

    def parse(self, text: str, confidence: float = 1.0) -> Intent:
        """Text and recogniser confidence to an Intent (stop first, then the rest)."""
        heard = normalise(text)
        addressee, rest = self._addressee(heard)
        rest = MISHEARD.get(rest, rest)
        # "Soap now" is a misheard "stop now".
        if rest.endswith(" now") and MISHEARD.get(rest[:-4]) == "stop":
            rest = "stop now"
        if not rest and addressee is None:
            return Intent(Action.NONE, heard, confidence)
        # Stop wins: any robot that hears "stop" stops, whoever was named, at
        # any confidence.  Stopping a robot that wasn't meant is always safe.
        if _STOP.search(rest):
            return Intent(Action.STOP, heard, 1.0, addressee=addressee)
        if addressee in self.names.others or (self.require_name and addressee is None):
            return Intent(Action.IGNORED, heard, confidence, addressee=addressee)
        intent = self._command(rest, heard, confidence, addressee)
        if intent.action in (Action.UNKNOWN, Action.NONE):
            return intent
        if confidence < self.min_confidence:
            return replace(intent, action=Action.REPEAT, guess=intent.action)
        return intent

    def _command(
        self, rest: str, heard: str, confidence: float, addressee: str | None
    ) -> Intent:
        def make(
            action: Action,
            distance_m: float | None = None,
            angle_deg: float | None = None,
        ) -> Intent:
            """An Intent for this utterance with the given action and amounts."""
            return Intent(
                action, heard, confidence, distance_m, angle_deg, addressee=addressee
            )

        if not rest or _TRICK.search(rest):
            return make(Action.UNKNOWN)  # just a name ("Go2?"), or a trick
        if _STATUS.search(rest):
            return make(Action.STATUS)
        if _COME.search(rest):
            return make(Action.COME)
        if _SIT.search(rest):
            lie = re.search(r"\b(lie|lay|get down|sleep|rest|crouch)\b|^down$", rest)
            return replace(make(Action.SIT), variant="lie" if lie else "sit")
        if re.search(r"\b(stand|get up|rise)\b", rest):
            return make(Action.STAND)
        if _TURN.search(rest) and re.search(r"\b(left|right|around)\b", rest):
            return make(Action.TURN, angle_deg=self._angle(rest))
        if _WALK.search(rest):
            return make(Action.WALK, distance_m=self._distance(rest))
        if _STAND.search(rest):
            return make(Action.STAND)  # a bare "up"
        return make(Action.UNKNOWN)

    def _angle(self, rest: str) -> float:
        if re.search(r"\baround\b", rest):
            degrees = 180.0
        elif match := _DEGREES.search(rest):
            degrees = _number(match.group(1))
        elif _LITTLE.search(rest):
            degrees = 30.0
        else:
            degrees = self.default_turn_deg
        return -degrees if re.search(r"\bright\b", rest) else degrees

    def _distance(self, rest: str) -> float:
        if match := _HALF_UNIT.search(rest):
            metres = 0.5 * _UNITS[match.group(1)]
        elif match := _DISTANCE.search(rest):
            value = _number(match.group(1))
            if "and a half" in match.group(0):
                value += 0.5
            metres = value * _UNITS[match.group(2)]
        elif _LITTLE.search(rest):
            metres = 0.3
        else:
            metres = self.default_walk_m
        return -metres if _BACKWARD.search(rest) else metres
