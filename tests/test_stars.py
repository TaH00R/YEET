import pytest

from yeet.vision.stars import (
    StarConfig,
    StarRecognizer,
    StarState,
)
from yeet.vision.state import GameState


@pytest.fixture
def recognizer():
    return StarRecognizer()


@pytest.mark.parametrize(
    ("coverage", "expected"),
    [
        (0.0, StarState.EMPTY),
        (0.001, StarState.EMPTY),
        (0.049, StarState.EMPTY),
        (0.05, StarState.EMPTY),
        (0.051, StarState.UNCERTAIN),
        (0.10, StarState.UNCERTAIN),
        (0.149, StarState.UNCERTAIN),
        (0.15, StarState.FILLED),
        (0.33, StarState.FILLED),
        (0.37, StarState.FILLED),
        (1.0, StarState.FILLED),
    ],
)
def test_classification(
    recognizer,
    coverage,
    expected,
):
    assert recognizer.classify(coverage) is expected


@pytest.mark.parametrize(
    ("coverages", "expected"),
    [
        ((0.34, 0, 0), 1),
        ((0.34, 0.37, 0), 2),
        ((0.34, 0.37, 0.32), 3),
        ((0.338863, 0.370117, 0.000239), 2),
    ],
)
def test_valid_star_counts(
    recognizer,
    coverages,
    expected,
):
    result = recognizer.recognize_coverages(
        coverages,
        state=GameState.VICTORY,
        stabilized=True,
    )

    assert result.count == expected
    assert result.valid
    assert result.mastered is (expected == 3)


@pytest.mark.parametrize(
    "coverages",
    [
        (0, 0.35, 0),
        (0, 0, 0.35),
        (0.35, 0, 0.35),
        (0, 0.35, 0.35),
    ],
)
def test_invalid_order(recognizer, coverages):
    result = recognizer.recognize_coverages(
        coverages,
        state=GameState.VICTORY,
        stabilized=True,
    )

    assert result.count is None
    assert not result.valid
    assert not result.mastered
    assert result.reason == "invalid_star_order"


@pytest.mark.parametrize(
    "coverages",
    [
        (0.10, 0, 0),
        (0.35, 0.10, 0),
        (0.35, 0.35, 0.10),
    ],
)
def test_uncertain_stars(recognizer, coverages):
    result = recognizer.recognize_coverages(
        coverages,
        state=GameState.VICTORY,
        stabilized=True,
    )

    assert result.count is None
    assert result.reason == "uncertain_coverage"


def test_zero_stars(recognizer):
    result = recognizer.recognize_coverages(
        (0, 0, 0),
        state=GameState.VICTORY,
        stabilized=True,
    )

    assert result.count is None
    assert result.reason == "no_filled_stars"


@pytest.mark.parametrize(
    "state",
    [
        GameState.UNKNOWN,
        GameState.PLAYING,
        GameState.PAUSED,
        GameState.TRANSITION,
        GameState.DEFEAT,
    ],
)
def test_non_victory(recognizer, state):
    result = recognizer.recognize_coverages(
        (0.35, 0.35, 0.35),
        state=state,
        stabilized=True,
    )

    assert result.count is None
    assert not result.mastered
    assert result.reason == "not_victory"


def test_unstabilized_victory(recognizer):
    result = recognizer.recognize_coverages(
        (0.35, 0.35, 0.35),
        state=GameState.VICTORY,
        stabilized=False,
    )

    assert result.count is None
    assert not result.mastered
    assert result.reason == "not_stabilized"


@pytest.mark.parametrize(
    "coverage",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_coverage(recognizer, coverage):
    with pytest.raises(ValueError):
        recognizer.classify(coverage)


@pytest.mark.parametrize(
    "coverages",
    [
        (),
        (0.35,),
        (0.35, 0.35),
        (0.35, 0.35, 0.35, 0.35),
    ],
)
def test_invalid_length(recognizer, coverages):
    with pytest.raises(ValueError):
        recognizer.recognize_coverages(
            coverages,
            state=GameState.VICTORY,
            stabilized=True,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"empty_threshold": -0.1},
        {"empty_threshold": 0.20},
        {"filled_threshold": 0.01},
        {"filled_threshold": 1.1},
        {"filled_threshold": float("nan")},
        {"empty_threshold": float("inf")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        StarConfig(**kwargs)


def test_custom_thresholds():
    recognizer = StarRecognizer(
        StarConfig(
            empty_threshold=0.02,
            filled_threshold=0.20,
        )
    )

    assert recognizer.classify(0.01) is StarState.EMPTY
    assert recognizer.classify(0.10) is StarState.UNCERTAIN
    assert recognizer.classify(0.25) is StarState.FILLED
