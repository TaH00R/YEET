import cv2
import numpy as np
import pytest

from yeet.vision.contours import (
    contour_perimeter,
    convex_hull,
    find_contours,
    largest_contour,
    polygon_area,
)


@pytest.fixture
def rectangle():
    return np.array(
        [[0, 0], [6, 0], [6, 4], [0, 4]],
        dtype=np.int32,
    )


def test_rectangle_area(rectangle):
    assert polygon_area(rectangle) == 24.0


def test_rectangle_perimeter(rectangle):
    assert contour_perimeter(rectangle) == 20.0


def test_open_perimeter(rectangle):
    assert (
        contour_perimeter(
            rectangle,
            closed=False,
        )
        == 16.0
    )


def test_triangle_area():
    contour = np.array(
        [[0, 0], [4, 0], [0, 3]],
        dtype=np.int32,
    )

    assert polygon_area(contour) == 6.0
    assert contour_perimeter(contour) == 12.0


def test_irregular_polygon():
    contour = np.array(
        [[1, 1], [5, 1], [4, 3], [2, 4]],
        dtype=np.int32,
    )

    assert polygon_area(contour) == 7.5


def test_translation_invariance(rectangle):
    translated = rectangle + 100

    assert polygon_area(translated) == polygon_area(rectangle)

    assert contour_perimeter(translated) == contour_perimeter(rectangle)


def test_reverse_order(rectangle):
    assert polygon_area(rectangle[::-1]) == polygon_area(rectangle)


def test_single_point():
    contour = np.array([[1, 1]], dtype=np.int32)

    assert polygon_area(contour) == 0.0
    assert contour_perimeter(contour) == 0.0


def test_convex_hull():
    contour = np.array(
        [
            [0, 0],
            [4, 0],
            [4, 4],
            [2, 2],
            [0, 4],
        ],
        dtype=np.int32,
    )

    assert polygon_area(contour) == 12.0
    assert polygon_area(convex_hull(contour)) == 16.0


def test_find_contours():
    mask = np.zeros((50, 50), dtype=np.uint8)

    mask[5:15, 5:15] = 255
    mask[30:45, 30:45] = 255

    assert len(find_contours(mask)) == 2

    contour = largest_contour(mask)

    assert contour is not None
    assert polygon_area(contour) == 196.0


def test_empty_foreground():
    mask = np.zeros((10, 10), dtype=np.uint8)

    assert find_contours(mask) == ()
    assert largest_contour(mask) is None


@pytest.mark.parametrize("seed", range(10))
def test_against_opencv(seed):
    rng = np.random.default_rng(seed)

    points = rng.integers(
        0,
        100,
        size=(30, 2),
        dtype=np.int32,
    )

    contour = cv2.convexHull(points)

    assert polygon_area(contour) == pytest.approx(cv2.contourArea(contour))

    assert contour_perimeter(contour) == pytest.approx(
        cv2.arcLength(contour, True),
        rel=1e-6,
    )
