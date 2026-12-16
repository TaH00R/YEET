import pytest

from yeet.control.view_calibration import ViewCalibration


def test_default_resolution():
    calibration = ViewCalibration()

    assert calibration.width == 1840
    assert calibration.height == 1053


def test_default_anchor_correction():
    calibration = ViewCalibration()

    assert calibration.corrected_anchor(
        511,
        738.5,
    ) == (511, 746)


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1840, 1053, True),
        (1920, 1080, False),
        (1840, 1080, False),
        (1920, 1053, False),
        (0, 0, False),
    ],
)
def test_resolution(width, height, expected):
    assert (
        ViewCalibration().matches_resolution(
            width,
            height,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        (1.0, True),
        (0.9, True),
        (1.1, True),
        (0.89, False),
        (1.11, False),
        (1.3, False),
        (0.0, False),
        (-1.0, False),
        (float("nan"), False),
        (float("inf"), False),
    ],
)
def test_scale(scale, expected):
    assert ViewCalibration().matches_scale(scale) is expected


def test_custom_anchor_offset():
    calibration = ViewCalibration(
        anchor_offset_x=3,
        anchor_offset_y=-4,
    )

    assert calibration.corrected_anchor(
        100,
        100,
    ) == (103, 96)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (-1, 100),
        (1840, 100),
        (100, 1050),
        (100, -10),
        (float("nan"), 100),
        (100, float("inf")),
    ],
)
def test_invalid_anchor(x, y):
    with pytest.raises(ValueError):
        ViewCalibration().corrected_anchor(x, y)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"height": -1},
        {"width": 1.5},
        {"scale": 0},
        {"scale": float("inf")},
        {"scale_tolerance": -0.1},
        {"scale_tolerance": 1},
        {"scale_tolerance": float("nan")},
        {"anchor_offset_x": float("nan")},
        {"anchor_offset_y": float("inf")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ViewCalibration(**kwargs)


def test_zero_tolerance():
    calibration = ViewCalibration(
        scale_tolerance=0,
    )

    assert calibration.matches_scale(1.0)
    assert not calibration.matches_scale(1.001)
