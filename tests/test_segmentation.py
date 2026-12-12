import numpy as np
import pytest

from yeet.vision.segmentation import (
    HSVRange,
    apply_mask,
    foreground_ratio,
    mask_and,
    mask_not,
    mask_or,
    mask_xor,
    segment_color,
    threshold_hsv,
    threshold_hsv_numpy,
    validate_mask,
)


@pytest.fixture
def hsv_image():
    return np.array(
        [
            [
                [0, 255, 255],
                [50, 200, 200],
                [100, 200, 200],
            ],
            [
                [175, 255, 255],
                [50, 20, 200],
                [50, 200, 20],
            ],
        ],
        dtype=np.uint8,
    )


@pytest.mark.parametrize(
    "threshold",
    [threshold_hsv, threshold_hsv_numpy],
)
def test_green_segmentation(hsv_image, threshold):
    bounds = HSVRange(
        hue_min=35,
        hue_max=85,
        saturation_min=80,
        value_min=70,
    )

    result = threshold(hsv_image, bounds)

    np.testing.assert_array_equal(
        result,
        [
            [0, 255, 0],
            [0, 0, 0],
        ],
    )


@pytest.mark.parametrize(
    "threshold",
    [threshold_hsv, threshold_hsv_numpy],
)
def test_red_wraparound(hsv_image, threshold):
    bounds = HSVRange(
        hue_min=170,
        hue_max=10,
        saturation_min=100,
    )

    result = threshold(hsv_image, bounds)

    np.testing.assert_array_equal(
        result,
        [
            [255, 0, 0],
            [255, 0, 0],
        ],
    )


@pytest.mark.parametrize(
    "threshold",
    [threshold_hsv, threshold_hsv_numpy],
)
def test_inclusive_bounds(threshold):
    image = np.array(
        [
            [
                [35, 80, 70],
                [85, 200, 220],
                [34, 80, 70],
                [86, 200, 220],
            ]
        ],
        dtype=np.uint8,
    )

    bounds = HSVRange(35, 85, 80, 200, 70, 220)

    np.testing.assert_array_equal(
        threshold(image, bounds),
        [[255, 255, 0, 0]],
    )


@pytest.mark.parametrize(
    "bounds",
    [
        HSVRange(),
        HSVRange(35, 85, 80, 255, 70, 255),
        HSVRange(170, 10, 100, 255, 50, 255),
        HSVRange(50, 50),
        HSVRange(179, 0),
    ],
)
def test_against_opencv(bounds):
    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(256, 256, 3),
        dtype=np.uint8,
    )

    image[..., 0] %= 180

    expected = threshold_hsv(image, bounds)
    actual = threshold_hsv_numpy(image, bounds)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hue_min": -1},
        {"hue_max": 180},
        {"saturation_min": -1},
        {"saturation_max": 256},
        {"value_min": -1},
        {"value_max": 256},
        {"saturation_min": 200, "saturation_max": 100},
        {"value_min": 200, "value_max": 100},
    ],
)
def test_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        HSVRange(**kwargs)


@pytest.mark.parametrize("value", [1.5, True, None])
def test_invalid_bound_type(value):
    with pytest.raises(TypeError):
        HSVRange(hue_min=value)


@pytest.mark.parametrize(
    "threshold",
    [threshold_hsv, threshold_hsv_numpy],
)
def test_invalid_hue(threshold):
    image = np.array(
        [[[180, 255, 255]]],
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        threshold(image, HSVRange())


def test_segment_bgr():
    image = np.array(
        [
            [
                [0, 0, 255],
                [50, 200, 100],
                [255, 0, 0],
            ]
        ],
        dtype=np.uint8,
    )

    bounds = HSVRange(35, 85, 80, 255, 70, 255)

    result = segment_color(image, bounds)

    np.testing.assert_array_equal(
        result,
        [[0, 255, 0]],
    )


@pytest.mark.parametrize(
    "operation,expected",
    [
        (mask_and, [[0, 255, 0, 0]]),
        (mask_or, [[255, 255, 255, 0]]),
        (mask_xor, [[255, 0, 255, 0]]),
    ],
)
def test_binary_mask_operations(operation, expected):
    first = np.array(
        [[255, 255, 0, 0]],
        dtype=np.uint8,
    )

    second = np.array(
        [[0, 255, 255, 0]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        operation(first, second),
        expected,
    )


def test_mask_not():
    mask = np.array(
        [[0, 255, 0, 255]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        mask_not(mask),
        [[255, 0, 255, 0]],
    )


def test_foreground_ratio():
    mask = np.array(
        [[255, 0, 255, 0]],
        dtype=np.uint8,
    )

    assert foreground_ratio(mask) == pytest.approx(0.5)


def test_apply_mask():
    image = np.array(
        [[[10, 20, 30], [40, 50, 60]]],
        dtype=np.uint8,
    )

    mask = np.array(
        [[255, 0]],
        dtype=np.uint8,
    )

    result = apply_mask(image, mask)

    np.testing.assert_array_equal(
        result,
        [[[10, 20, 30], [0, 0, 0]]],
    )


@pytest.mark.parametrize(
    "mask",
    [
        np.array([[128]], dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.empty((0, 0), dtype=np.uint8),
    ],
)
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        validate_mask(mask)


def test_invalid_mask_dtype():
    with pytest.raises(TypeError):
        validate_mask(np.zeros((2, 2), dtype=np.float32))


def test_mismatched_masks():
    first = np.zeros((2, 2), dtype=np.uint8)
    second = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        mask_and(first, second)


def test_mismatched_image_and_mask():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_mask(image, mask)
