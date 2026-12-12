import numpy as np
import pytest

from yeet.vision.preprocessing import (
    grayscale,
    normalize,
    resize,
    validate_image,
)


def test_grayscale_conversion():
    image = np.array(
        [
            [
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
            ]
        ],
        dtype=np.uint8,
    )

    result = grayscale(image)

    np.testing.assert_array_equal(
        result,
        [[29, 150, 76]],
    )


def test_grayscale_returns_copy():
    image = np.zeros((10, 10), dtype=np.uint8)

    result = grayscale(image)

    np.testing.assert_array_equal(result, image)

    assert not np.shares_memory(result, image)


def test_normalization():
    image = np.array(
        [[0, 128, 255]],
        dtype=np.uint8,
    )

    result = normalize(image)

    assert result.dtype == np.float32

    np.testing.assert_allclose(
        result,
        [[0.0, 128 / 255, 1.0]],
    )


def test_resize_dimensions():
    image = np.zeros(
        (100, 200, 3),
        dtype=np.uint8,
    )

    result = resize(image, width=50, height=25)

    assert result.shape == (25, 50, 3)
    assert result.dtype == np.uint8


def test_resize_preserves_constant_image():
    image = np.full(
        (100, 100, 3),
        128,
        dtype=np.uint8,
    )

    result = resize(image, width=200, height=200)

    assert np.all(result == 128)


@pytest.mark.parametrize(
    "image",
    [
        np.empty((0, 0), dtype=np.uint8),
        np.zeros((10,), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_invalid_image_shape(image):
    with pytest.raises(ValueError):
        validate_image(image)


def test_invalid_image_dtype():
    image = np.zeros((10, 10), dtype=np.float32)

    with pytest.raises(TypeError):
        validate_image(image)


@pytest.mark.parametrize(
    "width,height",
    [
        (0, 10),
        (10, 0),
        (-1, 10),
    ],
)
def test_invalid_resize_dimensions(width, height):
    image = np.zeros((10, 10), dtype=np.uint8)

    with pytest.raises(ValueError):
        resize(image, width, height)
