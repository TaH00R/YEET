from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from yeet.control.session import GameSession
from yeet.vision.state import GameState


def detection(state):
    return SimpleNamespace(state=state)


@pytest.fixture
def controllers():
    game = Mock()
    camera = Mock()
    stabilizer = Mock()

    frame = np.zeros(
        (100, 160, 3),
        dtype=np.uint8,
    )

    stabilizer.wait.return_value = SimpleNamespace(
        frame=frame,
    )

    game.detector.detect.return_value = detection(GameState.PLAYING)

    session = GameSession(
        game,
        camera,
        stabilizer,
    )

    return session, game, camera, stabilizer


@pytest.mark.parametrize(
    "state",
    [
        GameState.PLAYING,
        GameState.PAUSED,
        GameState.VICTORY,
        GameState.DEFEAT,
    ],
)
def test_immediate_outcome(controllers, state):
    session, game, _, _ = controllers

    game.detect_state.return_value = detection(state)

    result = session.wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
    )

    assert result.state is state


def test_transition_to_victory(controllers):
    session, game, _, _ = controllers

    game.detect_state.side_effect = [
        detection(GameState.TRANSITION),
        detection(GameState.TRANSITION),
        detection(GameState.UNKNOWN),
        detection(GameState.VICTORY),
    ]

    result = session.wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
    )

    assert result.state is GameState.VICTORY


def test_transition_latch(controllers):
    session, game, _, _ = controllers

    game.detect_state.side_effect = [
        detection(GameState.TRANSITION),
        detection(GameState.PLAYING),
        detection(GameState.UNKNOWN),
        detection(GameState.VICTORY),
    ]

    result = session.wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
    )

    assert result.state is GameState.VICTORY


def test_previously_observed_transition(controllers):
    session, game, _, _ = controllers

    game.detect_state.side_effect = [
        detection(GameState.PLAYING),
        detection(GameState.VICTORY),
    ]

    result = session.wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
        transition_seen=True,
    )

    assert result.state is GameState.VICTORY


@pytest.mark.parametrize(
    "state",
    [
        GameState.TRANSITION,
        GameState.UNKNOWN,
    ],
)
def test_outcome_timeout(controllers, state):
    session, game, _, _ = controllers

    game.detect_state.return_value = detection(state)

    with pytest.raises(TimeoutError):
        session.wait_for_outcome(
            timeout=0.02,
            poll_interval=0.001,
        )


def test_prepare_playing_scene(controllers):
    session, game, camera, stabilizer = controllers

    game.detect_state.return_value = detection(GameState.PLAYING)

    result = session.prepare_scene()

    game.ensure_playing.assert_called_once()
    camera.zoom_out.assert_called_once_with(settle=0)
    stabilizer.wait.assert_called_once()

    assert result is stabilizer.wait.return_value


@pytest.mark.parametrize(
    "state",
    [
        GameState.VICTORY,
        GameState.DEFEAT,
    ],
)
def test_terminal_screen_not_modified(
    controllers,
    state,
):
    session, game, camera, stabilizer = controllers

    game.detect_state.return_value = detection(state)

    with pytest.raises(RuntimeError):
        session.prepare_scene()

    game.ensure_playing.assert_not_called()
    camera.zoom_out.assert_not_called()
    stabilizer.wait.assert_not_called()


def test_transition_not_modified(controllers):
    session, game, camera, stabilizer = controllers

    game.detect_state.side_effect = [
        detection(GameState.TRANSITION),
        detection(GameState.VICTORY),
    ]

    with pytest.raises(RuntimeError):
        session.prepare_scene()

    game.ensure_playing.assert_not_called()
    camera.zoom_out.assert_not_called()
    stabilizer.wait.assert_not_called()


def test_state_changes_during_preparation(controllers):
    session, game, _, _ = controllers

    game.detect_state.return_value = detection(GameState.PLAYING)

    game.detector.detect.return_value = detection(GameState.TRANSITION)

    with pytest.raises(RuntimeError):
        session.prepare_scene()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"poll_interval": 0},
        {"poll_interval": float("inf")},
    ],
)
def test_invalid_wait_configuration(
    controllers,
    kwargs,
):
    session, _, _, _ = controllers

    with pytest.raises(ValueError):
        session.wait_for_outcome(**kwargs)


def test_prepare_scene_preserves_camera(controllers):
    session, game, camera, stabilizer = controllers

    game.detect_state.return_value = detection(
        GameState.PLAYING,
    )

    result = session.prepare_scene(
        zoom_out=False,
    )

    game.ensure_playing.assert_called_once()
    camera.zoom_out.assert_not_called()
    stabilizer.wait.assert_called_once()

    assert result is stabilizer.wait.return_value
