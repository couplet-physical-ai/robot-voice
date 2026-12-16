import pytest

from robot_voice.intent import IntentParser


@pytest.fixture
def parser() -> IntentParser:
    return IntentParser()
