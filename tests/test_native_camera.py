from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from yeet.control.camera import CameraController
from yeet.control.camera_inspection import CameraInspector
from yeet.control.coordinates import Point
from yeet.vision.camera_registration import CameraTransform


@pytest.fixture
def mouse():
    controller = Mock()

    controller.mapper = SimpleNamespace(
        frame_width=1840,
        frame_height=1053,
    )

    return controller


def transform(scale=1.0, x=0.0, y=0.0):
    return CameraTransform(
        scale=scale,
        translation_x=x,
        translation_y=y,
        inliers=100,
        inlier_ratio=0.95,
        median_error=0.5,
    )


@patch("yeet.control.camera.time.sleep")
def test_native_zoom_click(sleep, mouse):
    camera = CameraController(mouse)
    button = Point(50, 1000)

    camera.toggle_native_zoom(button)

    mouse.click.assert_called_once_with(
        button,
        hold=0.1,
    )

    mouse.scroll.assert_not_called()


@patch("yeet.control.camera.time.sleep")
def test_native_pan(sleep, mouse):
    camera = CameraController(mouse)

    first = Point(1400, 400)
    second = Point(600, 400)

    camera.pan(first, second)

    mouse.drag.assert_called_once_with(
        first,
        second,
        duration=0.5,
        steps=10,
        hold=0.1,
    )


def test_invalid_button(mouse):
    camera = CameraController(mouse)

    with pytest.raises(ValueError):
        camera.toggle_native_zoom(
            Point(-1, 100),
        )

    mouse.click.assert_not_called()


def test_zero_pan(mouse):
    camera = CameraController(mouse)

    with pytest.raises(ValueError):
        camera.pan(
            Point(100, 100),
            Point(100, 100),
        )

    mouse.drag.assert_not_called()


def make_inspector(transforms):
    camera = Mock()
    registrar = Mock()

    registrar.register.side_effect = transforms

    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    capture = Mock(return_value=frame)

    inspector = CameraInspector(
        camera,
        capture,
        registrar,
    )

    return inspector, camera, capture


def test_successful_inspection():
    inspector, camera, _ = make_inspector(
        [
            transform(1.5),
            transform(1.5),
            transform(),
        ]
    )

    result = inspector.inspect(
        Point(10, 90),
    )

    assert result.successful
    assert result.restored
    assert result.zoom_confirmed
    assert len(result.observations) == 1
    camera.toggle_native_zoom.assert_called_once()
    camera.zoom_out.assert_called()


def test_failed_zoom_does_not_toggle_again():
    inspector, camera, _ = make_inspector(
        [
            transform(),
            transform(),
        ]
    )

    result = inspector.inspect(
        Point(10, 90),
    )

    assert not result.successful
    assert result.restored
    assert not result.zoom_confirmed
    assert camera.toggle_native_zoom.call_count == 1


def test_failed_restoration():
    inspector, _, _ = make_inspector(
        [
            transform(1.5),
            transform(1.5),
            transform(1.5),
        ]
    )

    result = inspector.inspect(
        Point(10, 90),
    )

    assert result.zoom_confirmed
    assert not result.restored
    assert not result.successful


def test_registration_failure():
    inspector, _, _ = make_inspector(
        [
            None,
            None,
            transform(),
        ]
    )

    result = inspector.inspect(
        Point(10, 90),
    )

    assert result.restored
    assert not result.successful


def test_multiple_views():
    inspector, camera, _ = make_inspector(
        [
            transform(1.5),
            transform(1.5, -100, 0),
            transform(1.5, -100, 0),
            transform(),
        ]
    )

    result = inspector.inspect(
        Point(10, 90),
        pans=(
            (
                Point(80, 40),
                Point(20, 40),
            ),
        ),
    )

    assert result.successful
    assert len(result.observations) == 2
    assert camera.pan.call_args_list == [
        call(Point(80, 40), Point(20, 40), settle=0.8),
        call(Point(20, 40), Point(80, 40), settle=0.8),
    ]


def test_pan_continues_when_initial_registration_fails():
    inspector, camera, _ = make_inspector(
        [
            transform(),
            transform(),
            transform(),
        ]
    )

    result = inspector.inspect(
        Point(10, 90),
        pans=(
            (
                Point(80, 40),
                Point(20, 40),
            ),
        ),
    )

    assert camera.pan.call_args_list == [
        call(Point(80, 40), Point(20, 40), settle=0.8),
        call(Point(20, 40), Point(80, 40), settle=0.8),
    ]
    assert result.restored
    assert not result.zoom_confirmed


def test_restoration_attempted_after_capture_error():
    inspector, camera, capture = make_inspector(
        [
            transform(1.5),
            transform(),
        ]
    )

    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    capture.side_effect = [
        frame,
        RuntimeError("Capture failed"),
        frame,
        frame,
    ]

    with pytest.raises(
        RuntimeError,
        match="Capture failed",
    ):
        inspector.inspect(
            Point(10, 90),
        )

    camera.toggle_native_zoom.assert_called_once()
    camera.zoom_out.assert_called()
