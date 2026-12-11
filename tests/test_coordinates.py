from dataclasses import replace

import pytest

from yeet.capture.window import GameWindow
from yeet.control.coordinates import (
    CoordinateMapper,
    InputCalibration,
    Point,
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


@pytest.fixture
def calibration():
    return InputCalibration(2.0, 2.0)


@pytest.fixture
def mapper(game_window, calibration):
    return CoordinateMapper(
        window=game_window,
        frame_width=1840,
        frame_height=1053,
        calibration=calibration,
    )


def assert_point(actual, expected):
    assert actual.x == pytest.approx(expected.x)
    assert actual.y == pytest.approx(expected.y)


def test_image_scale(mapper):
    assert mapper.scale_x == pytest.approx(1840 / 1380)
    assert mapper.scale_y == pytest.approx(1053 / 790)


def test_image_to_desktop(mapper):
    result = mapper.image_to_desktop(Point(84, 76))

    assert_point(
        result,
        Point(113.0, 67.01804368471035),
    )


def test_desktop_to_image(mapper):
    result = mapper.desktop_to_image(Point(113.0, 67.01804368471035))

    assert_point(result, Point(84, 76))


def test_desktop_to_device(calibration):
    result = calibration.desktop_to_device(Point(200, 300))

    assert_point(result, Point(100, 150))


def test_device_to_desktop(calibration):
    result = calibration.device_to_desktop(Point(100, 150))

    assert_point(result, Point(200, 300))


def test_image_to_device(mapper):
    result = mapper.image_to_device(Point(84, 76))

    assert_point(
        result,
        Point(56.5, 33.509021842355175),
    )


def test_device_to_image(mapper):
    result = mapper.device_to_image(Point(56.5, 33.509021842355175))

    assert_point(result, Point(84, 76))


def test_device_position(mapper):
    assert mapper.device_position(Point(84, 76)) == (56, 34)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (0, 0),
        (100, 100),
        (84, 76),
        (920, 526),
        (1839, 1052),
        (320.5, 640.75),
    ],
)
def test_round_trip(mapper, x, y):
    original = Point(x, y)

    device = mapper.image_to_device(original)
    restored = mapper.device_to_image(device)

    assert_point(restored, original)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (0, 0),
        (1839, 1052),
        (920, 526),
    ],
)
def test_valid_image_points(mapper, x, y):
    assert mapper.contains_image_point(Point(x, y))


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (-1, 0),
        (0, -1),
        (1840, 0),
        (0, 1053),
        (2000, 2000),
        (float("nan"), 0),
        (0, float("inf")),
    ],
)
def test_invalid_image_points(mapper, x, y):
    point = Point(x, y)

    assert not mapper.contains_image_point(point)

    with pytest.raises(ValueError, match="outside"):
        mapper.device_position(point)


def test_calibration_offsets():
    calibration = InputCalibration(
        scale_x=2.0,
        scale_y=3.0,
        offset_x=10.0,
        offset_y=20.0,
    )

    desktop = calibration.device_to_desktop(Point(100, 100))

    assert_point(desktop, Point(210, 320))

    device = calibration.desktop_to_device(desktop)

    assert_point(device, Point(100, 100))


@pytest.mark.parametrize(
    ("scale_x", "scale_y"),
    [
        (0, 2),
        (2, 0),
        (-1, 2),
        (2, -1),
        (float("inf"), 2),
        (2, float("nan")),
    ],
)
def test_invalid_calibration(scale_x, scale_y):
    with pytest.raises(ValueError):
        InputCalibration(scale_x, scale_y)


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (0, 1053),
        (1840, 0),
        (-1, 1053),
        (1840, -1),
    ],
)
def test_invalid_frame_dimensions(
    game_window,
    calibration,
    width,
    height,
):
    with pytest.raises(ValueError, match="Frame dimensions"):
        CoordinateMapper(
            game_window,
            width,
            height,
            calibration,
        )


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (0, 790),
        (1380, 0),
        (-1, 790),
        (1380, -1),
    ],
)
def test_invalid_window_dimensions(
    game_window,
    calibration,
    width,
    height,
):
    invalid_window = replace(
        game_window,
        width=width,
        height=height,
    )

    with pytest.raises(ValueError, match="Window dimensions"):
        CoordinateMapper(
            invalid_window,
            1840,
            1053,
            calibration,
        )


def test_different_resolution(game_window):
    window = replace(
        game_window,
        x=100,
        y=200,
        width=800,
        height=600,
    )

    mapper = CoordinateMapper(
        window=window,
        frame_width=1600,
        frame_height=1200,
        calibration=InputCalibration(1.0, 1.0),
    )

    assert_point(
        mapper.image_to_device(Point(800, 600)),
        Point(500, 500),
    )


def test_quantization_error(mapper):
    original = Point(84, 76)

    x, y = mapper.device_position(original)

    actual = mapper.calibration.device_to_desktop(Point(x, y))

    expected = mapper.image_to_desktop(original)

    assert abs(actual.x - expected.x) <= 1.0
    assert abs(actual.y - expected.y) <= 1.0
