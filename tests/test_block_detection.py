import cv2
import numpy as np
import pytest

from yeet.vision.detectors.blocks import (
    BlockDetector,
    BlockDetectorConfig,
    BlockShape,
    normalize_rectangle,
)
from yeet.vision.detectors.materials import MaterialSegmentation
from yeet.world.entities import Material


@pytest.fixture
def detector():
    return BlockDetector()


@pytest.fixture
def empty_mask():
    return np.zeros((240, 320), dtype=np.uint8)


def test_empty_mask(detector, empty_mask):
    assert (
        detector.detect_mask(
            empty_mask,
            Material.WOOD,
        )
        == ()
    )


@pytest.mark.parametrize(
    "material",
    [
        Material.WOOD,
        Material.STONE,
        Material.ICE,
    ],
)
def test_single_rectangle(detector, empty_mask, material):
    empty_mask[50:70, 80:140] = 255

    candidates = detector.detect_mask(
        empty_mask,
        material,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.material == material
    assert candidate.shape == BlockShape.RECTANGLE
    assert candidate.is_primitive
    assert candidate.pixel_area == 1200
    assert candidate.bbox == (80, 50, 60, 20)
    assert candidate.center == pytest.approx((109.5, 59.5))
    assert candidate.width == pytest.approx(59)
    assert candidate.height == pytest.approx(19)
    assert candidate.rotation == pytest.approx(0)
    assert candidate.rectangularity == pytest.approx(1)
    assert candidate.solidity == pytest.approx(1)
    assert candidate.interior_coverage == pytest.approx(1)


def test_vertical_rectangle(detector, empty_mask):
    empty_mask[40:120, 100:110] = 255

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert candidate.shape == BlockShape.RECTANGLE
    assert candidate.width == pytest.approx(79)
    assert candidate.height == pytest.approx(9)
    assert candidate.rotation == pytest.approx(-90)


@pytest.mark.parametrize(
    "angle",
    [-75, -45, -30, 0, 15, 30, 45, 75],
)
def test_rotated_rectangle(detector, empty_mask, angle):
    rectangle = (
        (160.0, 120.0),
        (70.0, 20.0),
        float(angle),
    )

    points = cv2.boxPoints(rectangle)
    points = np.rint(points).astype(np.int32)

    cv2.fillConvexPoly(
        empty_mask,
        points,
        255,
    )

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert candidate.shape == BlockShape.RECTANGLE

    assert candidate.center == pytest.approx(
        (160, 120),
        abs=1,
    )

    assert candidate.rotation == pytest.approx(
        angle,
        abs=3,
    )

    assert candidate.width == pytest.approx(
        70,
        abs=3,
    )

    assert candidate.height == pytest.approx(
        20,
        abs=3,
    )


def test_triangle(detector, empty_mask):
    points = np.array(
        [[80, 50], [80, 100], [130, 100]],
        dtype=np.int32,
    )

    cv2.fillConvexPoly(empty_mask, points, 255)

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.STONE,
    )

    assert candidate.shape == BlockShape.TRIANGLE
    assert candidate.is_primitive
    assert len(candidate.polygon) == 3


def test_l_shape_is_composite(detector, empty_mask):
    empty_mask[40:120, 50:65] = 255
    empty_mask[105:120, 50:130] = 255

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert candidate.shape == BlockShape.COMPOSITE
    assert not candidate.is_primitive


def test_hollow_rectangle_is_composite(detector, empty_mask):
    empty_mask[40:140, 60:160] = 255
    empty_mask[50:130, 70:150] = 0

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert candidate.shape == BlockShape.COMPOSITE
    assert candidate.interior_coverage < 0.5


def test_tower_is_composite(detector, empty_mask):
    empty_mask[40:120, 60:70] = 255
    empty_mask[40:120, 120:130] = 255
    empty_mask[40:50, 60:130] = 255
    empty_mask[110:120, 60:130] = 255

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert candidate.shape == BlockShape.COMPOSITE


def test_disconnected_blocks(detector, empty_mask):
    empty_mask[30:50, 40:80] = 255
    empty_mask[80:100, 120:160] = 255
    empty_mask[150:180, 200:220] = 255

    candidates = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert len(candidates) == 3
    assert all(c.is_primitive for c in candidates)


def test_noise_rejected(detector, empty_mask):
    empty_mask[30:33, 40:43] = 255

    assert (
        detector.detect_mask(
            empty_mask,
            Material.STONE,
        )
        == ()
    )


def test_thin_line_rejected(detector, empty_mask):
    empty_mask[30:150, 40] = 255

    assert (
        detector.detect_mask(
            empty_mask,
            Material.WOOD,
        )
        == ()
    )


def test_roi_coordinates_preserved(detector, empty_mask):
    empty_mask[170:190, 250:290] = 255

    (candidate,) = detector.detect_mask(
        empty_mask,
        Material.ICE,
    )

    assert candidate.bbox == (250, 170, 40, 20)

    assert candidate.center == pytest.approx((269.5, 179.5))

    for x, y in candidate.polygon:
        assert 249 <= x <= 290
        assert 169 <= y <= 190


def test_input_not_modified(detector, empty_mask):
    empty_mask[50:70, 80:140] = 255

    original = empty_mask.copy()

    detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    np.testing.assert_array_equal(
        empty_mask,
        original,
    )


def test_multiple_materials(detector, empty_mask):
    wood = empty_mask.copy()
    stone = empty_mask.copy()
    ice = empty_mask.copy()

    wood[40:60, 50:90] = 255
    stone[80:110, 100:120] = 255
    ice[140:160, 180:220] = 255

    result = detector.detect(
        MaterialSegmentation(
            wood=wood,
            stone=stone,
            ice=ice,
        )
    )

    assert len(result.candidates) == 3
    assert len(result.primitives) == 3
    assert len(result.composites) == 0
    assert len(result.unknown) == 0

    assert len(result.by_material(Material.WOOD)) == 1
    assert len(result.by_material(Material.STONE)) == 1
    assert len(result.by_material(Material.ICE)) == 1


@pytest.mark.parametrize(
    "rectangle",
    [
        ((0, 0), (50, 10), 0),
        ((0, 0), (10, 50), 90),
        ((0, 0), (50, 10), 180),
        ((0, 0), (10, 50), -90),
    ],
)
def test_rectangle_normalization(rectangle):
    width, height, angle = normalize_rectangle(rectangle)

    assert width == pytest.approx(50)
    assert height == pytest.approx(10)
    assert angle == pytest.approx(0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": 0},
        {"min_side": 0},
        {"min_rectangularity": 1.1},
        {"min_solidity": -1},
        {"min_triangle_solidity": 0},
        {"min_interior_coverage": 0},
        {"polygon_epsilon": 0},
        {"max_aspect_ratio": 0.5},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BlockDetectorConfig(**kwargs)


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((0, 0), dtype=np.uint8),
    ],
)
def test_invalid_mask(detector, mask):
    with pytest.raises(ValueError):
        detector.detect_mask(
            mask,
            Material.WOOD,
        )


def test_deterministic_detection(detector, empty_mask):
    empty_mask[40:60, 60:100] = 255
    empty_mask[80:120, 130:150] = 255

    first = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    second = detector.detect_mask(
        empty_mask,
        Material.WOOD,
    )

    assert first == second
