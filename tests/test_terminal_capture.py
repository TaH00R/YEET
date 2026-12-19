from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from yeet.control.terminal_capture import TerminalCapture


@pytest.fixture
def game():
    controller = Mock()

    controller.mouse.mapper.window = SimpleNamespace(
        address="0x123",
        geometry="0,0 1440x810",
        monitor=0,
    )

    controller.capture.return_value = np.zeros(
        (1080, 1920, 3),
        dtype=np.uint8,
    )

    return controller


def test_normal_capture(game):
    capture = TerminalCapture(game)

    with patch(
        "yeet.control.terminal_capture.focus_game_window",
    ) as focus:
        assert capture.capture() is game.capture.return_value

    focus.assert_not_called()
    assert not capture.refocused


@patch("yeet.control.terminal_capture.focus_game_window")
@patch("yeet.control.terminal_capture.find_game_window")
def test_focus_recovery(find, focus, game):
    frame = game.capture.return_value

    find.return_value = game.mouse.mapper.window
    focus.return_value = game.mouse.mapper.window

    game.capture.side_effect = [
        RuntimeError("Angry Birds window is not focused"),
        frame,
    ]

    capture = TerminalCapture(game)

    assert capture.capture() is frame
    assert capture.refocused

    focus.assert_called_once()


@patch("yeet.control.terminal_capture.focus_game_window")
@patch("yeet.control.terminal_capture.find_game_window")
def test_repeated_focus_failure(find, focus, game):
    find.return_value = game.mouse.mapper.window
    focus.return_value = game.mouse.mapper.window

    game.capture.side_effect = RuntimeError(
        "Angry Birds window is not focused",
    )

    capture = TerminalCapture(game)

    with pytest.raises(RuntimeError, match="not focused"):
        capture.capture()

    with pytest.raises(RuntimeError, match="not focused"):
        capture.capture()

    focus.assert_called_once()


@patch("yeet.control.terminal_capture.focus_game_window")
@patch("yeet.control.terminal_capture.find_game_window")
def test_changed_geometry(find, focus, game):
    find.return_value = SimpleNamespace(
        address="0x123",
        geometry="0,0 1000x600",
        monitor=0,
    )

    game.capture.side_effect = RuntimeError(
        "Angry Birds window is not focused",
    )

    capture = TerminalCapture(game)

    with pytest.raises(RuntimeError, match="geometry changed"):
        capture.capture()

    focus.assert_not_called()


@patch("yeet.control.terminal_capture.focus_game_window")
@patch("yeet.control.terminal_capture.find_game_window")
def test_changed_window_after_focus(find, focus, game):
    find.return_value = game.mouse.mapper.window

    focus.return_value = SimpleNamespace(
        address="0x456",
        geometry="0,0 1440x810",
        monitor=0,
    )

    game.capture.side_effect = RuntimeError(
        "Angry Birds window is not focused",
    )

    capture = TerminalCapture(game)

    with pytest.raises(RuntimeError, match="geometry changed"):
        capture.capture()

    assert game.capture.call_count == 1


def test_unrelated_capture_error(game):
    game.capture.side_effect = RuntimeError(
        "Frame dimensions have changed",
    )

    capture = TerminalCapture(game)

    with (
        patch(
            "yeet.control.terminal_capture.focus_game_window",
        ) as focus,
        pytest.raises(RuntimeError, match="dimensions"),
    ):
        capture.capture()

    focus.assert_not_called()


def test_state_detection(game):
    capture = TerminalCapture(game)

    result = capture.detect_state()

    game.detector.detect.assert_called_once_with(
        game.capture.return_value,
    )

    assert result is game.detector.detect.return_value
