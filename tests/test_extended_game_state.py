import cv2
import numpy as np
import pytest

from yeet.control.coordinates import Point
from yeet.vision.state import (
    GameState,
    GameStateDetector,
    StateDetection,
    TemplateMatch,
)


@pytest.fixture
def templates(tmp_path):
    rng = np.random.default_rng(42)

    names = (
        "resume",
        "pause",
        "victory",
        "defeat",
        "transition",
    )

    images = {}

    for name in names:
        image = rng.integers(
            0,
            256,
            size=(24, 24),
            dtype=np.uint8,
        )

        cv2.imwrite(
            str(tmp_path / f"{name}.png"),
            image,
        )

        images[name] = image

    return tmp_path, images


@pytest.fixture
def detector(templates):
    directory, _ = templates

    return GameStateDetector(directory)


def make_frame(images, *names):
    frame = np.zeros(
        (600, 1000),
        dtype=np.uint8,
    )

    positions = {
        "resume": (20, 20),
        "pause": (20, 20),
        "victory": (450, 90),
        "defeat": (450, 150),
        "transition": (930, 540),
    }

    for name in names:
        x, y = positions[name]

        image = images[name]

        height, width = image.shape

        frame[
            y : y + height,
            x : x + width,
        ] = image

    return cv2.cvtColor(
        frame,
        cv2.COLOR_GRAY2BGR,
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pause", GameState.PLAYING),
        ("resume", GameState.PAUSED),
        ("victory", GameState.VICTORY),
        ("defeat", GameState.DEFEAT),
        ("transition", GameState.TRANSITION),
    ],
)
def test_individual_states(
    templates,
    detector,
    name,
    expected,
):
    _, images = templates

    frame = make_frame(images, name)

    result = detector.detect(frame)

    assert result.state is expected


def test_unknown(templates, detector):
    _, images = templates

    frame = make_frame(images)

    assert detector.detect(frame).state is GameState.UNKNOWN


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("victory", GameState.VICTORY),
        ("defeat", GameState.DEFEAT),
        ("transition", GameState.TRANSITION),
    ],
)
def test_special_states_override_playing(
    templates,
    detector,
    name,
    expected,
):
    _, images = templates

    frame = make_frame(
        images,
        "pause",
        name,
    )

    assert detector.detect(frame).state is expected


def test_victory_overrides_transition(
    templates,
    detector,
):
    _, images = templates

    frame = make_frame(
        images,
        "victory",
        "transition",
    )

    assert detector.detect(frame).state is GameState.VICTORY


def test_paused_overrides_transition(
    templates,
    detector,
):
    _, images = templates

    frame = make_frame(
        images,
        "resume",
        "transition",
    )

    assert detector.detect(frame).state is GameState.PAUSED


def test_ambiguous_terminal_state(
    templates,
    detector,
):
    _, images = templates

    frame = make_frame(
        images,
        "pause",
        "victory",
        "defeat",
    )

    assert detector.detect(frame).state is GameState.UNKNOWN


def test_transition_center(templates, detector):
    _, images = templates

    result = detector.detect(make_frame(images, "transition"))

    assert result.transition is not None

    assert result.transition.center == Point(
        942,
        552,
    )


@pytest.mark.parametrize("state", list(GameState))
def test_shot_permission(state):
    assert state.allows_shot is (state is GameState.PLAYING)


@pytest.mark.parametrize("state", list(GameState))
def test_terminal_property(state):
    assert state.terminal is (
        state
        in (
            GameState.VICTORY,
            GameState.DEFEAT,
        )
    )


def test_legacy_detection_constructor():
    match = TemplateMatch(
        confidence=0.95,
        center=Point(10, 10),
    )

    detection = StateDetection(
        GameState.PLAYING,
        match,
        match,
    )

    assert detection.victory is None
    assert detection.defeat is None
    assert detection.transition is None


def test_missing_optional_templates(templates):
    directory, images = templates

    for name in (
        "victory",
        "defeat",
        "transition",
    ):
        (directory / f"{name}.png").unlink()

    detector = GameStateDetector(directory)

    frame = make_frame(images, "pause")

    assert detector.detect(frame).state is GameState.PLAYING


@pytest.mark.parametrize(
    "kwargs",
    [
        {"terminal_threshold": 0},
        {"terminal_threshold": 1.1},
        {"transition_threshold": 0},
        {"transition_threshold": 1.1},
    ],
)
def test_invalid_thresholds(templates, kwargs):
    directory, _ = templates

    with pytest.raises(ValueError):
        GameStateDetector(directory, **kwargs)
