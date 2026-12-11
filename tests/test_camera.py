from unittest.mock import Mock, call, patch

import pytest

from yeet.control.camera import CameraController
from yeet.control.coordinates import Point
from yeet.control.mouse import MouseController


@pytest.fixture
def mouse():
    controller = Mock(spec=MouseController)
    controller.mapper = Mock()
    controller.mapper.frame_width = 1840
    controller.mapper.frame_height = 1053
    return controller


@pytest.fixture
def camera(mouse):
    return CameraController(mouse)


def test_zoom_out(camera, mouse):
    with patch("yeet.control.camera.time.sleep") as sleep:
        camera.zoom_out()

    assert mouse.mock_calls == [
        call.move(Point(920, 526.5)),
        *[call.scroll(vertical=-1) for _ in range(5)],
    ]

    assert sleep.call_args_list == [
        call(0.3),
        *[call(0.2) for _ in range(4)],
        call(0.5),
    ]


def test_zoom_out_custom_parameters(camera, mouse):
    with patch("yeet.control.camera.time.sleep") as sleep:
        camera.zoom_out(
            steps=3,
            interval=0.1,
            settle=0.8,
        )

    assert mouse.scroll.call_count == 3

    assert sleep.call_args_list == [
        call(0.3),
        call(0.1),
        call(0.1),
        call(0.8),
    ]


def test_zoom_out_single_step(camera, mouse):
    with patch("yeet.control.camera.time.sleep") as sleep:
        camera.zoom_out(steps=1)

    mouse.scroll.assert_called_once_with(vertical=-1)

    assert sleep.call_args_list == [
        call(0.3),
        call(0.5),
    ]


@pytest.mark.parametrize(
    "steps",
    [0, -1, 1.5, True, None],
)
def test_invalid_steps(camera, mouse, steps):
    with pytest.raises(ValueError):
        camera.zoom_out(steps=steps)

    mouse.move.assert_not_called()
    mouse.scroll.assert_not_called()


@pytest.mark.parametrize(
    "interval",
    [-1, float("inf"), float("nan")],
)
def test_invalid_interval(camera, mouse, interval):
    with pytest.raises(ValueError):
        camera.zoom_out(interval=interval)

    mouse.move.assert_not_called()


@pytest.mark.parametrize(
    "settle",
    [-1, float("inf"), float("nan")],
)
def test_invalid_settle(camera, mouse, settle):
    with pytest.raises(ValueError):
        camera.zoom_out(settle=settle)

    mouse.move.assert_not_called()


def test_zoom_out_interrupted(camera, mouse):
    mouse.scroll.side_effect = [
        None,
        RuntimeError("Focus lost"),
    ]

    with (
        patch("yeet.control.camera.time.sleep"),
        pytest.raises(RuntimeError, match="Focus lost"),
    ):
        camera.zoom_out()

    assert mouse.scroll.call_count == 2
