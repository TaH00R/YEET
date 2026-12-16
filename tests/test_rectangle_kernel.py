import cv2
import numpy as np
import pytest

from yeet.vision.detectors.block_decomposition import (
    BlockDecomposer,
    DecompositionConfig,
    RectangleRegion,
    largest_rectangle,
    largest_rectangle_reference,
)


@pytest.fixture
def config():
    return DecompositionConfig(
        min_area=16,
        min_side=2,
        max_aspect_ratio=50,
        min_remaining_fraction=0,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (10, 20),
        (100, 100),
        (240, 320),
    ],
)
def test_empty_mask(shape, config):
    mask = np.zeros(shape, dtype=np.uint8)

    assert largest_rectangle(mask, config) is None


@pytest.mark.parametrize(
    "shape",
    [
        (10, 10),
        (20, 100),
        (100, 20),
        (120, 160),
    ],
)
def test_full_mask(shape, config):
    mask = np.full(shape, 255, dtype=np.uint8)

    expected = largest_rectangle_reference(mask, config)
    actual = largest_rectangle(mask, config)

    assert actual == expected


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("density", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_randomized_equivalence(seed, density, config):
    rng = np.random.default_rng(seed)

    mask = (rng.random((80, 100)) < density).astype(np.uint8) * 255

    expected = largest_rectangle_reference(mask, config)
    actual = largest_rectangle(mask, config)

    assert actual == expected


@pytest.mark.parametrize("seed", range(30))
def test_structural_equivalence(seed, config):
    rng = np.random.default_rng(seed)

    mask = np.zeros((120, 160), dtype=np.uint8)

    for _ in range(15):
        x = rng.integers(0, 120)
        y = rng.integers(0, 80)
        width = rng.integers(4, 40)
        height = rng.integers(4, 40)

        mask[y : y + height, x : x + width] = 255

    expected = largest_rectangle_reference(mask, config)
    actual = largest_rectangle(mask, config)

    assert actual == expected


@pytest.mark.parametrize(
    "angle",
    [-75, -45, -30, 0, 30, 45, 75],
)
def test_rotated_equivalence(angle, config):
    mask = np.zeros((160, 160), dtype=np.uint8)

    rectangle = (
        (80.0, 80.0),
        (70.0, 20.0),
        float(angle),
    )

    points = np.rint(cv2.boxPoints(rectangle)).astype(np.int32)

    cv2.fillConvexPoly(mask, points, 255)

    expected = largest_rectangle_reference(mask, config)
    actual = largest_rectangle(mask, config)

    assert actual == expected


def test_non_contiguous_input(config):
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:60, 40:140] = 255

    cropped = mask[:, ::2]

    assert not cropped.flags.c_contiguous

    expected = largest_rectangle_reference(cropped, config)
    actual = largest_rectangle(cropped, config)

    assert actual == expected


def test_tie_breaking(config):
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[10:30, 10:30] = 255
    mask[60:80, 60:80] = 255

    assert largest_rectangle(mask, config) == RectangleRegion(10, 10, 20, 20)


def test_input_unchanged(config):
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:50, 30:60] = 255

    original = mask.copy()

    largest_rectangle(mask, config)

    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize(
    "max_aspect_ratio",
    [1.0, 2.0, 5.0, 10.0, 20.0],
)
def test_aspect_ratio_equivalence(max_aspect_ratio):
    config = DecompositionConfig(
        min_area=4,
        min_side=2,
        max_aspect_ratio=max_aspect_ratio,
    )

    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[10:20, 10:80] = 255
    mask[30:80, 30:40] = 255
    mask[70:90, 60:80] = 255

    assert largest_rectangle(mask, config) == largest_rectangle_reference(mask, config)


@pytest.mark.parametrize("seed", range(20))
def test_decomposition_conservation(seed, config):
    rng = np.random.default_rng(seed)

    mask = np.zeros((120, 160), dtype=np.uint8)

    for _ in range(20):
        x = rng.integers(0, 140)
        y = rng.integers(0, 100)

        mask[y : y + 20, x : x + 20] = 255

    result = BlockDecomposer(config).decompose(mask)

    reconstructed = result.residual.copy()

    for rectangle in result.rectangles:
        region = reconstructed[
            rectangle.y : rectangle.y + rectangle.height,
            rectangle.x : rectangle.x + rectangle.width,
        ]

        assert not np.any(region)

        region[:] = 255

    np.testing.assert_array_equal(reconstructed, mask)

    assert result.explained_pixels + result.remaining_pixels == result.original_pixels
