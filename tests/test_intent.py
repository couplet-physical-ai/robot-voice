import pytest

from robot_voice.intent import Action, IntentParser, RobotNames, normalise


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("Sit.", Action.SIT),
        ("sit down", Action.SIT),
        ("Lie down!", Action.SIT),
        ("down", Action.SIT),
        ("Stand up.", Action.STAND),
        ("get up", Action.STAND),
        ("up", Action.STAND),
        ("Come here.", Action.COME),
        ("come to me", Action.COME),
        ("What's your status?", Action.STATUS),
        ("how are you", Action.STATUS),
        ("Do a back flip.", Action.UNKNOWN),
        ("wave", Action.UNKNOWN),
        ("The weather is nice today.", Action.UNKNOWN),
        ("", Action.NONE),
        ("   ", Action.NONE),
    ],
)
def test_commands(parser, text, action):
    assert parser.parse(text, 0.9).action is action


@pytest.mark.parametrize(
    ("text", "metres"),
    [
        ("walk forward", 1.0),
        ("Walk forward 2 meters.", 2.0),
        ("walk forward two meters", 2.0),
        ("Walk forward to meters.", 2.0),  # speech recognizer's homophone
        ("walk forward one and a half meters", 1.5),
        ("Walk back half a meter", -0.5),
        ("back up", -1.0),
        ("go back two steps", -0.6),
        ("move forward 50 centimeters", 0.5),
        ("walk 3 feet", 0.9144),
        ("step forward a little", 0.3),
    ],
)
def test_walk_distances(parser, text, metres):
    intent = parser.parse(text, 0.9)
    assert intent.action is Action.WALK
    assert intent.distance_m == pytest.approx(metres)


@pytest.mark.parametrize(
    ("text", "degrees"),
    [
        ("Turn left.", 90.0),
        ("turn right", -90.0),
        ("Turn right 45 degrees.", -45.0),
        ("turn around", 180.0),
        ("turn a little left", 30.0),
        ("go left", 90.0),
    ],
)
def test_turn_angles(parser, text, degrees):
    intent = parser.parse(text, 0.9)
    assert intent.action is Action.TURN
    assert intent.angle_deg == pytest.approx(degrees)


@pytest.mark.parametrize(
    "text",
    [
        "stop",
        "Stop!",
        "STOP NOW",
        "halt",
        "freeze",
        "wait",
        "stand still",
        "don't move",
        "walk forward and then stop",  # stop anywhere wins
        "H1, stop",  # stop is obeyed whoever was named
        "Top.",  # misheard
        "Hold.",
        "No!",
        "So.",  # "stop" from across an echoing room
        "Song",
        "Soap",
        "So now...",
        "Soap now.",
        "Go2, so",
    ],
)
def test_stop_always_wins(parser, text):
    intent = parser.parse(text, 0.05)  # at any confidence
    assert intent.action is Action.STOP
    assert intent.confidence == 1.0


def test_low_confidence_asks_again(parser):
    intent = parser.parse("sit", 0.1)
    assert intent.action is Action.REPEAT
    assert intent.guess is Action.SIT


def test_addressing(parser):
    assert parser.parse("Go2, sit down.", 0.9).action is Action.SIT
    assert parser.parse("Go to sit down.", 0.9).action is Action.SIT
    named = parser.parse("Hey dog, turn left", 0.9)
    assert named.action is Action.TURN and named.addressee == "dog"
    other = parser.parse("H1, wave.", 0.9)
    assert other.action is Action.IGNORED and other.addressee == "h1"
    assert parser.parse("Dexi, come here", 0.9).action is Action.IGNORED
    # The name alone is not a command.
    assert parser.parse("Go2?", 0.9).action is Action.UNKNOWN


def test_require_name():
    strict = IntentParser(require_name=True)
    assert strict.parse("sit", 0.9).action is Action.IGNORED
    assert strict.parse("dog, sit", 0.9).action is Action.SIT
    assert strict.parse("stop", 0.9).action is Action.STOP


def test_custom_names_for_another_robot():
    h1 = IntentParser(names=RobotNames(own=("h1", "h one"), others=("go2", "dog")))
    assert h1.parse("H1, stand up", 0.9).action is Action.STAND
    assert h1.parse("dog, stand up", 0.9).action is Action.IGNORED


def test_normalise():
    assert normalise("Walk  forward, 2.5 meters!") == "walk forward 2.5 meters"
    assert normalise("Don’t move.") == "don't move"


def test_to_dict(parser):
    data = parser.parse("walk back half a meter", 0.9).to_dict()
    assert data["action"] == "walk" and data["distance_m"] == -0.5


@pytest.mark.parametrize(
    "text", ["so what now", "soap opera", "so sit down", "sing a song", "son of a gun"]
)
def test_stop_mishearings_are_whole_utterances_only(parser, text):
    assert parser.parse(text, 0.9).action is not Action.STOP
