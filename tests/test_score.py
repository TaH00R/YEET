import cv2
import numpy as np
import pytest

from yeet.vision.digits import DigitRecognizer
from yeet.vision.score import (
    ScoreConfig,
    ScoreRecognizer,
)
from yeet.vision.score_segmentation import segment_digits
from yeet.vision.state import GameState


def make_mask(text):
    image = np.zeros(
        (80, 400),
        dtype=np.uint8,
    )

    cv2.putText(
        image,
        text,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        255,
        3,
        cv2.LINE_8,
    )

    return image


@pytest.fixture
def digit_recognizer():
    templates = {
        digit: (segment_digits(make_mask(str(digit)))[0].image,) for digit in range(10)
    }

    return DigitRecognizer(templates)


@pytest.fixture
def recognizer(digit_recognizer):
    return ScoreRecognizer(digit_recognizer)


@pytest.mark.parametrize(
    "score",
    [
        0,
        1,
        10,
        100,
        12345,
        31870,
        34250,
        88888,
        99999,
        123456,
        987654321,
    ],
)
def test_score_recognition(recognizer, score):
    result = recognizer.recognize_mask(make_mask(str(score)))

    assert result.valid
    assert result.score == score
    assert result.text == str(score)
    assert result.confidence >= recognizer.digits.config.min_similarity


def test_empty_mask(recognizer):
    result = recognizer.recognize_mask(make_mask(""))

    assert not result.valid
    assert result.reason == "no_digits"


def test_leading_zero(recognizer):
    result = recognizer.recognize_mask(make_mask("0123"))

    assert not result.valid
    assert result.reason == "leading_zero"


def test_unrecognized_digit(recognizer):
    mask = np.zeros(
        (80, 400),
        dtype=np.uint8,
    )

    mask[10:50, 10:40] = 255

    result = recognizer.recognize_mask(mask)

    assert not result.valid
    assert result.reason == "unrecognized_digit"


def test_unaccounted_foreground(recognizer):
    mask = make_mask("123")

    mask[10:50, 200:350] = 255

    result = recognizer.recognize_mask(mask)

    assert not result.valid
    assert result.reason == "unaccounted_foreground"


def test_small_noise(recognizer):
    mask = make_mask("123")

    mask[0, 0] = 255

    result = recognizer.recognize_mask(mask)

    assert result.score == 123


def test_digit_limit(digit_recognizer):
    recognizer = ScoreRecognizer(
        digit_recognizer,
        ScoreConfig(max_digits=3),
    )

    result = recognizer.recognize_mask(make_mask("1234"))

    assert not result.valid
    assert result.reason == "invalid_digit_count"


def test_minimum_digit_limit(digit_recognizer):
    recognizer = ScoreRecognizer(
        digit_recognizer,
        ScoreConfig(min_digits=3),
    )

    result = recognizer.recognize_mask(make_mask("12"))

    assert not result.valid
    assert result.reason == "invalid_digit_count"


def test_incomplete_bank(digit_recognizer):
    templates = dict(digit_recognizer.templates)

    del templates[8]

    with pytest.raises(ValueError):
        ScoreRecognizer(DigitRecognizer(templates))


@pytest.mark.parametrize(
    "state",
    [
        GameState.PLAYING,
        GameState.PAUSED,
        GameState.TRANSITION,
        GameState.DEFEAT,
        GameState.UNKNOWN,
    ],
)
def test_non_victory(recognizer, state):
    frame = np.zeros(
        (1053, 1840, 3),
        dtype=np.uint8,
    )

    result = recognizer.recognize(
        frame,
        state=state,
        stabilized=True,
    )

    assert not result.valid
    assert result.reason == "not_victory"


def test_unstabilized(recognizer):
    frame = np.zeros(
        (1053, 1840, 3),
        dtype=np.uint8,
    )

    result = recognizer.recognize(
        frame,
        state=GameState.VICTORY,
        stabilized=False,
    )

    assert not result.valid
    assert result.reason == "not_stabilized"


def test_full_frame(recognizer):
    frame = np.zeros(
        (1053, 1840, 3),
        dtype=np.uint8,
    )

    mask = make_mask("31870")

    mask = mask[:70]

    region = frame[580:650, 700:1100]

    region[mask > 0] = (
        40,
        210,
        255,
    )

    result = recognizer.recognize(
        frame,
        state=GameState.VICTORY,
        stabilized=True,
    )

    assert result.score == 31870


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_digits": 0},
        {"min_digits": 1.5},
        {"max_digits": 0},
        {"max_digits": True},
        {"min_digits": 5, "max_digits": 3},
        {"min_foreground_coverage": 0},
        {"min_foreground_coverage": 1.1},
        {"min_foreground_coverage": float("nan")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ScoreConfig(**kwargs)
