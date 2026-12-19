import subprocess
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from yeet.capture.screen import capture_frame
from yeet.capture.window import GameWindow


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


@pytest.fixture
def sample_image():
    rng = np.random.default_rng(42)
    return rng.integers(
        0,
        256,
        size=(100, 200, 3),
        dtype=np.uint8,
    )


def mock_response(data):
    return subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=data,
        stderr=b"",
    )


def test_capture_frame(game_window, sample_image):
    success, encoded = cv2.imencode(".ppm", sample_image)

    assert success

    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
            return_value=mock_response(encoded.tobytes()),
        ),
    ):
        frame = capture_frame(game_window)

    assert isinstance(frame, np.ndarray)
    assert frame.shape == sample_image.shape
    assert frame.dtype == np.uint8

    np.testing.assert_array_equal(frame, sample_image)


def test_window_not_focused(game_window):
    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=False,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
        ) as command,
        pytest.raises(RuntimeError, match="not focused"),
    ):
        capture_frame(game_window)

    command.assert_not_called()


def test_empty_capture(game_window):
    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
            return_value=mock_response(b""),
        ),
        pytest.raises(RuntimeError, match="no data"),
    ):
        capture_frame(game_window)


def test_invalid_image(game_window):
    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
            return_value=mock_response(b"invalid image"),
        ),
        pytest.raises(RuntimeError, match="Failed to decode"),
    ):
        capture_frame(game_window)


def test_capture_command_failure(game_window):
    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "grim"),
        ),
        pytest.raises(subprocess.CalledProcessError),
    ):
        capture_frame(game_window)


def test_capture_timeout(game_window):
    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
            side_effect=subprocess.TimeoutExpired("grim", 5),
        ),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        capture_frame(game_window)


def test_capture_geometry(game_window, sample_image):
    success, encoded = cv2.imencode(".ppm", sample_image)

    assert success

    with (
        patch(
            "yeet.capture.screen.is_game_focused",
            return_value=True,
        ),
        patch(
            "yeet.capture.screen.subprocess.run",
            return_value=mock_response(encoded.tobytes()),
        ) as command,
    ):
        capture_frame(game_window)

    command.assert_called_once_with(
        ["grim", "-t", "ppm", "-g", game_window.geometry, "-"],
        capture_output=True,
        check=True,
        timeout=5,
    )


def test_ppm_pixel_accuracy(sample_image):
    png_success, png = cv2.imencode(".png", sample_image)
    ppm_success, ppm = cv2.imencode(".ppm", sample_image)

    assert png_success
    assert ppm_success

    png_frame = cv2.imdecode(png, cv2.IMREAD_COLOR)
    ppm_frame = cv2.imdecode(ppm, cv2.IMREAD_COLOR)

    np.testing.assert_array_equal(png_frame, ppm_frame)
    np.testing.assert_array_equal(ppm_frame, sample_image)


@pytest.fixture(autouse=True)
def mock_capture_window_lookup(game_window):
    with patch(
        "yeet.capture.screen.find_game_window",
        return_value=game_window,
    ):
        yield
