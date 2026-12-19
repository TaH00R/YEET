from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from yeet.control.camera import CameraController
from yeet.control.coordinates import Point


@pytest.fixture
def mouse():
    controller = Mock()

    controller.mapper = SimpleNamespace(
        frame_width=1920,
        frame_height=1080,
    )

    return controller


@pytest.fixture
def camera(mouse):
    return CameraController(mouse)


@patch("yeet.control.camera.time.sleep")
def test_zoom_in(sleep, camera, mouse):
    camera.zoom_in(steps=3)

    assert mouse.scroll.call_count == 3

    for call in mouse.scroll.call_args_list:
        assert call.kwargs == {"vertical": 1}


@patch("yeet.control.camera.time.sleep")
def test_zoom_out(sleep, camera, mouse):
    camera.zoom_out(steps=4)

    assert mouse.scroll.call_count == 4

    for call in mouse.scroll.call_args_list:
        assert call.kwargs == {"vertical": -1}


@patch("yeet.control.camera.time.sleep")
def test_default_focus(sleep, camera, mouse):
    camera.zoom_in(steps=1)

    mouse.move.assert_called_once_with(
        Point(960, 540),
    )


@patch("yeet.control.camera.time.sleep")
def test_custom_focus(sleep, camera, mouse):
    focus = Point(1400, 800)

    camera.zoom_in(
        steps=1,
        focus=focus,
    )

    mouse.move.assert_called_once_with(focus)


@pytest.mark.parametrize(
    "steps",
    [0, -1, 1.5, True],
)
def test_invalid_steps(camera, steps):
    with pytest.raises(ValueError):
        camera.zoom_in(steps=steps)


@pytest.mark.parametrize(
    "focus",
    [
        Point(-1, 100),
        Point(100, -1),
        Point(1920, 100),
        Point(100, 1080),
        Point(float("nan"), 100),
        Point(100, float("inf")),
    ],
)
def test_invalid_focus(camera, focus):
    with pytest.raises(ValueError):
        camera.zoom_in(focus=focus)


@pytest.mark.parametrize(
    "interval",
    [-1, float("nan"), float("inf")],
)
def test_invalid_interval(camera, interval):
    with pytest.raises(ValueError):
        camera.zoom_in(interval=interval)


@pytest.mark.parametrize(
    "settle",
    [-1, float("nan"), float("inf")],
)
def test_invalid_settle(camera, settle):
    with pytest.raises(ValueError):
        camera.zoom_in(settle=settle)


@patch("yeet.control.camera.time.sleep")
def test_reversible_scroll(sleep, camera, mouse):
    camera.zoom_in(steps=3)
    camera.zoom_out(steps=3)

    directions = [call.kwargs["vertical"] for call in mouse.scroll.call_args_list]

    assert directions == [1, 1, 1, -1, -1, -1]


def test_invalid_focus_does_not_move_mouse(camera, mouse):
    with pytest.raises(ValueError):
        camera.zoom_in(focus=Point(-1, -1))

    mouse.move.assert_not_called()
    mouse.scroll.assert_not_called()
