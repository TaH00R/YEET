import json
import subprocess
from unittest.mock import patch

import pytest

from yeet.capture.window import GameWindow, find_game_window


@pytest.fixture
def game_client():
    return {
        "address": "0x123456",
        "class": "angrybirds.exe",
        "title": "Angry Birds (1840x1053)",
        "at": [50, 10],
        "size": [1380, 790],
        "monitor": 0,
        "xwayland": True,
    }


def mock_response(clients):
    return subprocess.CompletedProcess(
        args=["hyprctl", "clients", "-j"],
        returncode=0,
        stdout=json.dumps(clients),
        stderr="",
    )


def test_find_game_window(game_client):
    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=mock_response([game_client]),
    ):
        window = find_game_window()

    assert isinstance(window, GameWindow)
    assert window.address == "0x123456"
    assert window.x == 50
    assert window.y == 10
    assert window.width == 1380
    assert window.height == 790
    assert window.monitor == 0
    assert window.xwayland is True


def test_geometry(game_client):
    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=mock_response([game_client]),
    ):
        window = find_game_window()

    assert window.geometry == "50,10 1380x790"


def test_game_not_running():
    with (
        patch(
            "yeet.capture.window.subprocess.run",
            return_value=mock_response([]),
        ),
        pytest.raises(
            RuntimeError,
            match="Angry Birds window not found",
        ),
    ):
        find_game_window()


def test_ignore_unrelated_windows(game_client):
    clients = [
        {
            "class": "kitty",
            "title": "Angry Birds",
        },
        {
            "class": "pycharm",
            "title": "yeet",
        },
        game_client,
    ]

    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=mock_response(clients),
    ):
        window = find_game_window()

    assert window.address == game_client["address"]


def test_case_insensitive_class(game_client):
    game_client["class"] = "AngryBirds.exe"

    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=mock_response([game_client]),
    ):
        window = find_game_window()

    assert window.address == game_client["address"]


def test_changed_geometry(game_client):
    game_client["at"] = [100, 200]
    game_client["size"] = [800, 600]

    with patch(
        "yeet.capture.window.subprocess.run",
        return_value=mock_response([game_client]),
    ):
        window = find_game_window()

    assert window.geometry == "100,200 800x600"


def test_command_failure():
    with (
        patch(
            "yeet.capture.window.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "hyprctl"),
        ),
        pytest.raises(subprocess.CalledProcessError),
    ):
        find_game_window()


def test_command_timeout():
    with (
        patch(
            "yeet.capture.window.subprocess.run",
            side_effect=subprocess.TimeoutExpired("hyprctl", 5),
        ),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        find_game_window()
