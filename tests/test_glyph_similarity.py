import numpy as np
import pytest

from yeet.vision.glyph_similarity import (
    aligned_similarity,
    glyph_iou,
)


def glyph(x=5, y=5):
    image = np.zeros(
        (36, 24),
        dtype=np.uint8,
    )

    image[y : y + 20, x : x + 8] = 255

    return image


def test_identical():
    image = glyph()

    assert glyph_iou(image, image) == 1
    assert aligned_similarity(image, image) == 1


def test_empty():
    image = np.zeros(
        (36, 24),
        dtype=np.uint8,
    )

    assert glyph_iou(image, image) == 0
    assert aligned_similarity(image, image) == 0


def test_disjoint():
    first = glyph(x=1)
    second = glyph(x=15)

    assert glyph_iou(first, second) == 0
    assert aligned_similarity(first, second) == 0


@pytest.mark.parametrize(
    ("dx", "dy"),
    [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ],
)
def test_translation(dx, dy):
    first = glyph()
    second = glyph(
        x=5 + dx,
        y=5 + dy,
    )

    assert glyph_iou(first, second) < 1

    assert (
        aligned_similarity(
            first,
            second,
        )
        == 1
    )


def test_zero_shift():
    first = glyph()
    second = glyph(x=6)

    assert aligned_similarity(
        first,
        second,
        max_shift=0,
    ) == glyph_iou(first, second)


def test_symmetry():
    first = glyph()
    second = glyph(x=8, y=7)

    assert aligned_similarity(
        first,
        second,
    ) == aligned_similarity(
        second,
        first,
    )


def test_no_wraparound():
    first = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    second = first.copy()

    first[:, 0] = 255
    second[:, -1] = 255

    assert (
        aligned_similarity(
            first,
            second,
            max_shift=1,
        )
        == 0
    )


@pytest.mark.parametrize(
    "shift",
    [-1, 1.5, True],
)
def test_invalid_shift(shift):
    with pytest.raises(ValueError):
        aligned_similarity(
            glyph(),
            glyph(),
            max_shift=shift,
        )


@pytest.mark.parametrize(
    "shape",
    [
        (10, 10),
        (36, 24, 3),
        (0, 0),
    ],
)
def test_invalid_dimensions(shape):
    with pytest.raises(ValueError):
        aligned_similarity(
            glyph(),
            np.zeros(shape, dtype=np.uint8),
        )


def test_foreground_intensity_irrelevant():
    first = glyph()
    second = first // 2

    assert glyph_iou(first, second) == 1


def test_partial_overlap():
    first = glyph()
    second = glyph(x=9)

    assert glyph_iou(
        first,
        second,
    ) == pytest.approx(1 / 3)
