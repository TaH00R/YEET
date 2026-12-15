import cv2
import numpy as np
import pytest

from yeet.vision.detectors.materials import (
    MaterialDetector,
    MaterialDetectorConfig,
)
from yeet.vision.segmentation import HSVRange
from yeet.world.entities import Material


@pytest.fixture
def detector():
    return MaterialDetector()


@pytest.mark.parametrize(
    ("hsv", "expected"),
    [
        ((18, 208, 208), Material.WOOD),
        ((16, 207, 198), Material.WOOD),
        ((9, 155, 97), Material.WOOD),
        ((20, 255, 244), Material.WOOD),
        ((105, 5, 148), Material.STONE),
        ((0, 0, 148), Material.STONE),
        ((165, 3, 149), Material.STONE),
        ((179, 30, 165), Material.STONE),
        ((99, 114, 232), Material.ICE),
        ((100, 99, 236), Material.ICE),
        ((90, 68, 182), Material.ICE),
        ((107, 188, 255), Material.ICE),
        ((60, 220, 200), Material.UNKNOWN),
        ((0, 255, 255), Material.UNKNOWN),
        ((110, 115, 92), Material.UNKNOWN),
        ((106, 24, 249), Material.UNKNOWN),
        ((0, 0, 0), Material.UNKNOWN),
        ((0, 0, 255), Material.UNKNOWN),
    ],
)
def test_material_classification(
    detector,
    hsv,
    expected,
):
    image = np.array([[hsv]], dtype=np.uint8)

    result = detector.segment_hsv(image)

    assert result.classify(0, 0) == expected


def test_mixed_material_image(detector):
    hsv = np.array(
        [
            [
                [18, 208, 208],
                [105, 5, 148],
            ],
            [
                [99, 114, 232],
                [60, 220, 200],
            ],
        ],
        dtype=np.uint8,
    )

    result = detector.segment_hsv(hsv)

    assert result.classify(0, 0) == Material.WOOD
    assert result.classify(1, 0) == Material.STONE
    assert result.classify(0, 1) == Material.ICE
    assert result.classify(1, 1) == Material.UNKNOWN


@pytest.mark.parametrize(
    "material",
    [
        Material.WOOD,
        Material.STONE,
        Material.ICE,
    ],
)
def test_mask_properties(detector, material):
    hsv = np.zeros((10, 20, 3), dtype=np.uint8)

    mask = detector.segment_hsv(hsv).mask(material)

    assert mask.shape == (10, 20)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})


def test_combined_and_unknown(detector):
    hsv = np.array(
        [
            [
                [18, 208, 208],
                [105, 5, 148],
                [99, 114, 232],
                [0, 0, 0],
            ]
        ],
        dtype=np.uint8,
    )

    result = detector.segment_hsv(hsv)

    assert result.combined.tolist() == [[255, 255, 255, 0]]

    assert result.unknown.tolist() == [[0, 0, 0, 255]]


def test_pixel_count(detector):
    hsv = np.full(
        (10, 10, 3),
        (18, 208, 208),
        dtype=np.uint8,
    )

    result = detector.segment_hsv(hsv)

    assert result.pixel_count(Material.WOOD) == 100
    assert result.pixel_count(Material.STONE) == 0
    assert result.pixel_count(Material.ICE) == 0


def test_coverage(detector):
    hsv = np.zeros((10, 10, 3), dtype=np.uint8)
    hsv[:5] = (18, 208, 208)

    result = detector.segment_hsv(hsv)

    assert result.coverage(Material.WOOD) == 0.5


def test_bgr_input(detector):
    hsv = np.full(
        (10, 10, 3),
        (18, 208, 208),
        dtype=np.uint8,
    )

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    result = detector.segment(bgr)

    assert result.classify(5, 5) == Material.WOOD


@pytest.mark.parametrize(
    "material",
    [
        Material.UNKNOWN,
        Material.TERRAIN,
        Material.TNT,
    ],
)
def test_unsupported_material(detector, material):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    result = detector.segment_hsv(image)

    with pytest.raises(ValueError):
        result.mask(material)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (-1, 0),
        (0, -1),
        (10, 0),
        (0, 10),
    ],
)
def test_invalid_coordinates(detector, x, y):
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    result = detector.segment_hsv(image)

    with pytest.raises(IndexError):
        result.classify(x, y)


def test_ambiguous_classification():
    bounds = HSVRange()

    detector = MaterialDetector(
        MaterialDetectorConfig(
            wood=bounds,
            stone=bounds,
            ice=bounds,
        )
    )

    hsv = np.array(
        [[[18, 208, 208]]],
        dtype=np.uint8,
    )

    result = detector.segment_hsv(hsv)

    assert result.classify(0, 0) == Material.UNKNOWN


def test_input_not_modified(detector):
    hsv = np.full(
        (10, 10, 3),
        (18, 208, 208),
        dtype=np.uint8,
    )

    original = hsv.copy()

    detector.segment_hsv(hsv)

    np.testing.assert_array_equal(hsv, original)


def test_deterministic_segmentation(detector):
    rng = np.random.default_rng(42)

    hsv = rng.integers(
        0,
        256,
        size=(100, 100, 3),
        dtype=np.uint8,
    )

    hsv[..., 0] %= 180

    first = detector.segment_hsv(hsv)
    second = detector.segment_hsv(hsv)

    np.testing.assert_array_equal(
        first.combined,
        second.combined,
    )
