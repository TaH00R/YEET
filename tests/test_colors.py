import numpy as np
import pytest

from yeet.vision.colors import (
    bgr_to_hsv,
    bgr_to_hsv_opencv,
    bgr_to_rgb,
    hsv_to_opencv,
    rgb_to_bgr,
    rgb_to_hsv,
)


@pytest.mark.parametrize(
    "rgb,expected",
    [
        ([255, 0, 0], [0, 1, 1]),
        ([255, 255, 0], [60, 1, 1]),
        ([0, 255, 0], [120, 1, 1]),
        ([0, 255, 255], [180, 1, 1]),
        ([0, 0, 255], [240, 1, 1]),
        ([255, 0, 255], [300, 1, 1]),
        ([255, 255, 255], [0, 0, 1]),
        ([0, 0, 0], [0, 0, 0]),
        ([128, 128, 128], [0, 0, 128 / 255]),
        ([100, 200, 50], [100, 0.75, 200 / 255]),
    ],
)
def test_rgb_to_hsv_known_colors(rgb, expected):
    image = np.array([[rgb]], dtype=np.uint8)

    result = rgb_to_hsv(image)

    assert result.dtype == np.float32

    np.testing.assert_allclose(
        result[0, 0],
        expected,
        atol=1e-4,
    )


def test_channel_conversion():
    image = np.array(
        [[[10, 20, 30]]],
        dtype=np.uint8,
    )

    rgb = bgr_to_rgb(image)

    np.testing.assert_array_equal(
        rgb,
        [[[30, 20, 10]]],
    )

    np.testing.assert_array_equal(
        rgb_to_bgr(rgb),
        image,
    )

    assert not np.shares_memory(rgb, image)


def test_bgr_to_hsv():
    image = np.array(
        [[[50, 200, 100]]],
        dtype=np.uint8,
    )

    np.testing.assert_allclose(
        bgr_to_hsv(image)[0, 0],
        [100, 0.75, 200 / 255],
        atol=1e-4,
    )


def test_hsv_brightness_invariance():
    image = np.array(
        [[[100, 200, 50], [50, 100, 25]]],
        dtype=np.uint8,
    )

    hsv = rgb_to_hsv(image)

    np.testing.assert_allclose(
        hsv[0, 0, :2],
        hsv[0, 1, :2],
        atol=1e-4,
    )

    assert hsv[0, 0, 2] == pytest.approx(hsv[0, 1, 2] * 2)


def test_opencv_representation():
    image = np.array(
        [[[100.0, 0.75, 200 / 255]]],
        dtype=np.float32,
    )

    result = hsv_to_opencv(image)

    assert result.dtype == np.uint8

    np.testing.assert_array_equal(
        result,
        [[[50, 191, 200]]],
    )


def test_hue_wraparound():
    image = np.array(
        [[[359.9, 1.0, 1.0]]],
        dtype=np.float32,
    )

    result = hsv_to_opencv(image)

    assert result[0, 0, 0] == 0


def test_random_images_against_opencv():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(256, 256, 3),
        dtype=np.uint8,
    )

    actual = hsv_to_opencv(bgr_to_hsv(image))
    expected = bgr_to_hsv_opencv(image)

    difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))

    hue_difference = np.minimum(
        difference[..., 0],
        180 - difference[..., 0],
    )

    assert np.max(hue_difference) <= 1
    assert np.max(difference[..., 1]) <= 1
    assert np.max(difference[..., 2]) == 0


@pytest.mark.parametrize(
    "converter",
    [
        bgr_to_rgb,
        rgb_to_bgr,
        rgb_to_hsv,
        bgr_to_hsv,
        bgr_to_hsv_opencv,
    ],
)
def test_reject_grayscale(converter):
    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        converter(image)


@pytest.mark.parametrize(
    "pixel",
    [
        [-1, 1, 1],
        [360, 1, 1],
        [100, -0.1, 1],
        [100, 1.1, 1],
        [100, 1, -0.1],
        [100, 1, 1.1],
        [np.nan, 1, 1],
    ],
)
def test_invalid_hsv_values(pixel):
    image = np.array(
        [[pixel]],
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        hsv_to_opencv(image)
