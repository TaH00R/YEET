from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from yeet.control.session import GameSession
from yeet.vision.state import GameState


@pytest.mark.parametrize(
    "terminal",
    [GameState.VICTORY, GameState.DEFEAT],
)
def test_final_bird_waits_for_result(terminal):
    game = Mock()
    camera = Mock()
    stabilizer = Mock()

    game.detect_state.side_effect = [
        SimpleNamespace(state=GameState.PLAYING),
        SimpleNamespace(state=GameState.PLAYING),
        SimpleNamespace(state=GameState.UNKNOWN),
        SimpleNamespace(state=GameState.TRANSITION),
        SimpleNamespace(state=terminal),
    ]

    session = GameSession(game, camera, stabilizer)

    result = session.wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
        require_terminal=True,
    )

    assert result.state is terminal
    assert game.detect_state.call_count == 5

    camera.zoom_out.assert_not_called()
    game.ensure_playing.assert_not_called()


def test_nonfinal_bird_preserves_behavior():
    game = Mock()

    game.detect_state.return_value = SimpleNamespace(
        state=GameState.PLAYING,
    )

    session = GameSession(game, Mock(), Mock())

    result = session.wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
    )

    assert result.state is GameState.PLAYING
    assert game.detect_state.call_count == 1


def test_missing_terminal_result_times_out():
    game = Mock()
    camera = Mock()

    game.detect_state.return_value = SimpleNamespace(
        state=GameState.PLAYING,
    )

    session = GameSession(game, camera, Mock())

    with pytest.raises(TimeoutError):
        session.wait_for_outcome(
            timeout=0.02,
            poll_interval=0.001,
            require_terminal=True,
        )

    camera.zoom_out.assert_not_called()
    game.ensure_playing.assert_not_called()


def test_final_bird_resumes_paused_game():
    game = Mock()

    game.detect_state.side_effect = [
        SimpleNamespace(state=GameState.PAUSED),
        SimpleNamespace(state=GameState.PLAYING),
        SimpleNamespace(state=GameState.DEFEAT),
    ]

    result = GameSession(game, Mock(), Mock()).wait_for_outcome(
        timeout=1,
        poll_interval=0.001,
        require_terminal=True,
    )

    assert result.state is GameState.DEFEAT
    game.ensure_playing.assert_called_once()
