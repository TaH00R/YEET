from unittest.mock import Mock

import pytest

from yeet.control.attempts import (
    AttemptDecision,
    decide_attempt,
    first_shot_parameters,
)
from yeet.control.navigation import LevelNavigator
from yeet.vision.outcome import OutcomeAction
from yeet.vision.state import GameState


def terminal_report(stars, score=30000):
    mastered = stars == 3

    return {
        "executed": True,
        "settled": True,
        "outcome_state": "victory",
        "level_result": {
            "state": "victory",
            "complete": True,
            "terminal": True,
            "stars": stars,
            "score": score,
            "mastered": mastered,
            "action": "advance" if mastered else "retry",
        },
    }


@pytest.mark.parametrize(
    ("stars", "expected"),
    [
        (1, AttemptDecision.RETRY),
        (2, AttemptDecision.RETRY),
        (3, AttemptDecision.MASTERED),
    ],
)
def test_victory(stars, expected):
    assert decide_attempt(terminal_report(stars)) is expected


def test_mastery_without_score():
    report = terminal_report(3, score=None)

    assert decide_attempt(report) is AttemptDecision.MASTERED


def test_defeat():
    report = terminal_report(None)

    report["level_result"]["state"] = "defeat"
    report["level_result"]["action"] = "retry"

    assert decide_attempt(report) is AttemptDecision.RETRY


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("complete", False),
        ("terminal", False),
        ("mastered", False),
        ("stars", None),
        ("stars", 4),
        ("stars", True),
        ("action", "wait"),
        ("action", "reobserve"),
        ("action", "retry"),
    ],
)
def test_invalid_mastery(field, value):
    report = terminal_report(3)

    report["level_result"][field] = value

    assert decide_attempt(report) is AttemptDecision.STOP


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("executed", False),
        ("settled", False),
        ("recovery_error", "Camera lost"),
    ],
)
def test_failed_shot(field, value):
    report = terminal_report(3)

    report[field] = value

    assert decide_attempt(report) is AttemptDecision.STOP


def playing_report():
    return {
        "executed": True,
        "settled": True,
        "outcome_state": "playing",
        "level_result": None,
        "post_shot": {
            "birds": 2,
            "pigs": 1,
            "ready_to_plan": True,
        },
    }


def test_continue_gameplay():
    assert decide_attempt(playing_report()) is AttemptDecision.SHOOT


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("birds", 0),
        ("pigs", 0),
        ("ready_to_plan", False),
    ],
)
def test_unready_world(field, value):
    report = playing_report()

    report["post_shot"][field] = value

    assert decide_attempt(report) is AttemptDecision.STOP


@pytest.mark.parametrize(
    "state",
    [
        "unknown",
        "paused",
        "transition",
        "victory",
        "defeat",
    ],
)
def test_unresolved_state(state):
    report = playing_report()

    report["outcome_state"] = state

    assert decide_attempt(report) is AttemptDecision.STOP


def test_missing_observation():
    report = playing_report()

    del report["post_shot"]

    assert decide_attempt(report) is AttemptDecision.STOP


def test_empty_report():
    assert decide_attempt({}) is AttemptDecision.STOP


def test_opening_shot_history():
    attempts = [
        {
            "shots": [
                {
                    "executed": True,
                    "shot": {
                        "distance": 63.6,
                        "angle": 15.2,
                    },
                },
                {
                    "executed": True,
                    "shot": {
                        "distance": 40.0,
                        "angle": 30.0,
                    },
                },
            ],
        },
        {
            "shots": [
                {
                    "executed": True,
                    "shot": {
                        "distance": 65.0,
                        "angle": 20.0,
                    },
                },
            ],
        },
        {"shots": []},
        {
            "shots": [
                {
                    "executed": False,
                    "shot": {
                        "distance": 55.0,
                        "angle": 40.0,
                    },
                },
            ],
        },
    ]

    assert first_shot_parameters(attempts) == (
        (63.6, 15.2),
        (65.0, 20.0),
    )


def make_navigator():
    navigator = object.__new__(LevelNavigator)
    navigator.game = Mock()

    return navigator


def test_cannot_advance_unmastered():
    navigator = make_navigator()

    with pytest.raises(RuntimeError):
        navigator.navigate(
            OutcomeAction.ADVANCE,
            expected_state=GameState.VICTORY,
            mastered=False,
        )

    navigator.game.mouse.click.assert_not_called()


def test_cannot_advance_defeat():
    navigator = make_navigator()

    with pytest.raises(RuntimeError):
        navigator.navigate(
            OutcomeAction.ADVANCE,
            expected_state=GameState.DEFEAT,
            mastered=True,
        )

    navigator.game.mouse.click.assert_not_called()


def test_cannot_navigate_playing_state():
    navigator = make_navigator()

    with pytest.raises(ValueError):
        navigator.navigate(
            OutcomeAction.RETRY,
            expected_state=GameState.PLAYING,
        )

    navigator.game.mouse.click.assert_not_called()


def test_state_changed_before_navigation():
    navigator = make_navigator()

    navigator.game.detector.detect.return_value.state = GameState.PLAYING

    with pytest.raises(RuntimeError):
        navigator.navigate(
            OutcomeAction.RETRY,
            expected_state=GameState.VICTORY,
        )

    navigator.game.mouse.click.assert_not_called()
