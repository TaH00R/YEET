import json
import subprocess
from unittest.mock import patch

import pytest

from yeet.capture.window import (
    GameWindow,
    focus_game_window,
    is_game_focused,
)


@pytest.fixture
def game_window():
    return GameWindow(
        address="0x123456",
        title="Angry Birds",
        x=50,
        y=10,
        width=1380,
        height=790,
        monitor=0,
        xwayland=True,
    )


def test_game_is_focused(game_window):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps({"address": game_window.address}),
    )

    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=response,
    ):
        assert is_game_focused(game_window)


def test_game_is_not_focused(game_window):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps({"address": "0x999999"}),
    )

    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=response,
    ):
        assert not is_game_focused(game_window)


def test_no_active_window(game_window):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="{}",
    )

    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=response,
    ):
        assert not is_game_focused(game_window)


def test_already_focused(game_window):
    with (
        patch(
            "yeet.capture.window.find_game_window",
            return_value=game_window,
        ),
        patch(
            "yeet.capture.window.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.window.subprocess.run",
        ) as command,
    ):
        assert focus_game_window() == game_window
        command.assert_not_called()


def test_focus_success(game_window):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="ok\n",
    )

    with (
        patch(
            "yeet.capture.window.find_game_window",
            return_value=game_window,
        ),
        patch(
            "yeet.capture.window.is_game_focused",
            side_effect=[False, True],
        ),
        patch(
            "yeet.capture.window.subprocess.run",
            return_value=response,
        ) as command,
    ):
        assert focus_game_window() == game_window
        command.assert_called_once()


def test_focus_dispatch_failure(game_window):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="error",
    )

    with (
        patch(
            "yeet.capture.window.find_game_window",
            return_value=game_window,
        ),
        patch(
            "yeet.capture.window.is_game_focused",
            return_value=False,
        ),
        patch(
            "yeet.capture.window.subprocess.run",
            return_value=response,
        ),
        pytest.raises(RuntimeError, match="Window focus failed"),
    ):
        focus_game_window()


def test_focus_timeout(game_window):
    response = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="ok",
    )

    with (
        patch(
            "yeet.capture.window.find_game_window",
            return_value=game_window,
        ),
        patch(
            "yeet.capture.window.is_game_focused",
            return_value=False,
        ),
        patch(
            "yeet.capture.window.subprocess.run",
            return_value=response,
        ),
        patch(
            "yeet.capture.window.time.monotonic",
            side_effect=[0.0, 0.1, 3.0],
        ),
        patch("yeet.capture.window.time.sleep"),
        pytest.raises(TimeoutError),
    ):
        focus_game_window()


@pytest.mark.parametrize(
    ("timeout", "poll_interval"),
    [
        (0, 0.05),
        (-1, 0.05),
        (2, 0),
        (2, -1),
    ],
)
def test_invalid_parameters(timeout, poll_interval):
    with pytest.raises(ValueError):
        focus_game_window(timeout, poll_interval)
