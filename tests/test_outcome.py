import json
from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.outcome import (
    LevelResult,
    OutcomeAction,
    OutcomeEvaluator,
)
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.score import ScoreRecognition, ScoreRecognizer
from yeet.vision.stars import (
    StarRecognition,
    StarRecognizer,
    StarState,
)
from yeet.vision.state import GameState, GameStateDetector


@pytest.fixture
def frame():
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


@pytest.fixture
def evaluator():
    detector = Mock(spec=GameStateDetector)
    completion = Mock(spec=ResultCompletionDetector)
    stars = Mock(spec=StarRecognizer)
    score = Mock(spec=ScoreRecognizer)

    detector.detect.return_value.state = GameState.VICTORY

    completion.threshold = 0.85
    completion.confidence.return_value = 0.99

    stars.recognize.return_value = StarRecognition(
        count=3,
        states=(StarState.FILLED,) * 3,
        coverages=(0.30, 0.35, 0.32),
        reason="recognized",
    )

    score.recognize.return_value = ScoreRecognition(
        score=34250,
        text="34250",
        digits=(),
        confidence=0.96,
        foreground_coverage=1.0,
        reason="recognized",
    )

    return OutcomeEvaluator(
        detector,
        completion,
        stars,
        score,
    )


@pytest.mark.parametrize(
    ("state", "action", "complete"),
    [
        (
            GameState.PLAYING,
            OutcomeAction.CONTINUE,
            False,
        ),
        (
            GameState.PAUSED,
            OutcomeAction.RESUME,
            False,
        ),
        (
            GameState.TRANSITION,
            OutcomeAction.WAIT,
            False,
        ),
        (
            GameState.UNKNOWN,
            OutcomeAction.REOBSERVE,
            False,
        ),
        (
            GameState.DEFEAT,
            OutcomeAction.RETRY,
            True,
        ),
    ],
)
def test_non_victory(
    evaluator,
    frame,
    state,
    action,
    complete,
):
    evaluator.detector.detect.return_value.state = state

    result = evaluator.evaluate(frame)

    assert result.state is state
    assert result.action is action
    assert result.complete is complete
    assert result.stars is None
    assert result.score is None
    assert not result.mastered

    evaluator.completion.confidence.assert_not_called()
    evaluator.stars.recognize.assert_not_called()
    evaluator.score.recognize.assert_not_called()


def test_unstabilized_victory(evaluator, frame):
    result = evaluator.evaluate(frame)

    assert result.terminal
    assert not result.complete
    assert not result.mastered
    assert result.action is OutcomeAction.WAIT
    assert result.reason == "not_stabilized"

    evaluator.stars.recognize.assert_not_called()
    evaluator.score.recognize.assert_not_called()


@pytest.mark.parametrize(
    "confidence",
    [0.0, 0.30, 0.50, 0.849],
)
def test_missing_completion_marker(
    evaluator,
    frame,
    confidence,
):
    evaluator.completion.confidence.return_value = confidence

    result = evaluator.evaluate(
        frame,
        stabilized=True,
    )

    assert not result.complete
    assert not result.mastered
    assert result.action is OutcomeAction.WAIT
    assert result.reason == "completion_marker_missing"

    evaluator.stars.recognize.assert_not_called()
    evaluator.score.recognize.assert_not_called()


@pytest.mark.parametrize(
    ("count", "action"),
    [
        (1, OutcomeAction.RETRY),
        (2, OutcomeAction.RETRY),
        (3, OutcomeAction.ADVANCE),
    ],
)
def test_completed_victory(
    evaluator,
    frame,
    count,
    action,
):
    evaluator.stars.recognize.return_value = StarRecognition(
        count=count,
        states=((StarState.FILLED,) * count + (StarState.EMPTY,) * (3 - count)),
        coverages=((0.30,) * count + (0.0,) * (3 - count)),
        reason="recognized",
    )

    result = evaluator.evaluate(
        frame,
        stabilized=True,
    )

    assert result.terminal
    assert result.complete
    assert result.action is action
    assert result.stars == count
    assert result.score == 34250
    assert result.mastered == (count == 3)
    assert result.retry_required == (count < 3)


@pytest.mark.parametrize(
    "reason",
    [
        "uncertain_coverage",
        "invalid_star_order",
        "no_filled_stars",
    ],
)
def test_uncertain_stars(
    evaluator,
    frame,
    reason,
):
    evaluator.stars.recognize.return_value = StarRecognition(
        count=None,
        states=(
            StarState.FILLED,
            StarState.UNCERTAIN,
            StarState.EMPTY,
        ),
        coverages=(0.30, 0.10, 0.0),
        reason=reason,
    )

    result = evaluator.evaluate(
        frame,
        stabilized=True,
    )

    assert result.complete
    assert result.stars is None
    assert result.score == 34250
    assert not result.mastered
    assert not result.retry_required
    assert result.action is OutcomeAction.REOBSERVE


@pytest.mark.parametrize("count", [1, 2, 3])
def test_score_failure_does_not_block_decision(
    evaluator,
    frame,
    count,
):
    evaluator.stars.recognize.return_value = StarRecognition(
        count=count,
        states=((StarState.FILLED,) * count + (StarState.EMPTY,) * (3 - count)),
        coverages=((0.30,) * count + (0.0,) * (3 - count)),
        reason="recognized",
    )

    evaluator.score.recognize.return_value = ScoreRecognizer.rejected(
        "unrecognized_digit"
    )

    result = evaluator.evaluate(
        frame,
        stabilized=True,
    )

    assert result.complete
    assert result.stars == count
    assert result.score is None
    assert result.mastered == (count == 3)

    expected = OutcomeAction.ADVANCE if count == 3 else OutcomeAction.RETRY

    assert result.action is expected


def test_completion_threshold_boundary(
    evaluator,
    frame,
):
    evaluator.completion.confidence.return_value = 0.85

    result = evaluator.evaluate(
        frame,
        stabilized=True,
    )

    assert result.complete
    assert result.mastered


def test_serialization(evaluator, frame):
    result = evaluator.evaluate(
        frame,
        stabilized=True,
    )

    data = json.loads(json.dumps(result.to_dict()))

    assert data["state"] == "victory"
    assert data["action"] == "advance"
    assert data["stars"] == 3
    assert data["score"] == 34250
    assert data["mastered"] is True
    assert data["complete"] is True
    assert data["star_reason"] == "recognized"
    assert data["score_reason"] == "recognized"


def test_incomplete_result_not_mastered():
    result = LevelResult(
        state=GameState.VICTORY,
        action=OutcomeAction.WAIT,
        complete=False,
        stars=3,
    )

    assert not result.mastered


def test_defeat_retry(evaluator, frame):
    evaluator.detector.detect.return_value.state = GameState.DEFEAT

    result = evaluator.evaluate(frame)

    assert result.terminal
    assert result.complete
    assert result.retry_required
    assert not result.mastered
