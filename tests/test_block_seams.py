import cv2
import numpy as np
import pytest

from yeet.vision.detectors.block_decomposition import RectangleRegion
from yeet.vision.detectors.block_seams import (
    BlockSeamDetector,
    Seam,
    SeamConfig,
    seam_profile,
    to_grayscale,
)


@pytest.fixture
def detector():
    return BlockSeamDetector()


@pytest.fixture
def image():
    return np.full((120, 160), 180, dtype=np.uint8)


def test_uniform_rectangle(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    result = detector.refine(image, region)

    assert result.rectangles == (region,)
    assert result.split_count == 0


def test_vertical_seam(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 70] = 60

    seams = detector.detect(image, region)

    assert seams
    assert seams[0].axis == "vertical"
    assert seams[0].position == 50


def test_horizontal_seam(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[40, 20:120] = 60

    seams = detector.detect(image, region)

    assert seams
    assert seams[0].axis == "horizontal"
    assert seams[0].position == 20


def test_vertical_split(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 70] = 60

    result = detector.refine(image, region)

    assert result.rectangles == (
        RectangleRegion(20, 20, 50, 40),
        RectangleRegion(70, 20, 50, 40),
    )

    assert result.split_count == 1
    assert result.area == region.area


def test_horizontal_split(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[40, 20:120] = 60

    result = detector.refine(image, region)

    assert result.rectangles == (
        RectangleRegion(20, 20, 100, 20),
        RectangleRegion(20, 40, 100, 20),
    )


def test_multiple_seams(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    for x in (45, 70, 95):
        image[20:60, x] = 60

    result = detector.refine(image, region)

    assert len(result.rectangles) == 4
    assert result.split_count == 3
    assert result.area == region.area

    assert all(item.width == 25 for item in result.rectangles)


def test_grid_of_blocks(detector, image):
    region = RectangleRegion(20, 20, 100, 80)

    image[20:100, 70] = 40
    image[60, 20:120] = 40

    result = detector.refine(image, region)

    assert len(result.rectangles) == 4
    assert result.area == region.area


def test_short_texture_rejected(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[30:40, 70] = 20

    result = detector.refine(image, region)

    assert result.split_count == 0


def test_low_contrast_rejected(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 70] = 175

    result = detector.refine(image, region)

    assert result.split_count == 0


def test_smooth_gradient_rejected(detector):
    gradient = np.linspace(50, 200, 160, dtype=np.uint8)

    image = np.tile(gradient, (120, 1))

    result = detector.refine(
        image,
        RectangleRegion(20, 20, 100, 40),
    )

    assert result.split_count == 0


def test_boundary_seam_rejected(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 22] = 30

    result = detector.refine(image, region)

    assert result.split_count == 0


def test_min_area_constraint(image):
    detector = BlockSeamDetector(SeamConfig(min_area=1500))

    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 40] = 30

    result = detector.refine(image, region)

    assert result.split_count == 0


def test_depth_limit(image):
    detector = BlockSeamDetector(SeamConfig(max_depth=1))

    region = RectangleRegion(20, 20, 100, 40)

    for x in (45, 70, 95):
        image[20:60, x] = 30

    result = detector.refine(image, region)

    assert len(result.rectangles) == 2


def test_part_limit(image):
    detector = BlockSeamDetector(SeamConfig(max_parts=2))

    region = RectangleRegion(20, 20, 100, 40)

    for x in (45, 70, 95):
        image[20:60, x] = 30

    result = detector.refine(image, region)

    assert len(result.rectangles) == 2


def test_bgr_equivalence(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 70] = 30

    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    assert detector.refine(image, region) == detector.refine(bgr, region)


def test_grayscale_conversion(image):
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    np.testing.assert_array_equal(
        to_grayscale(bgr),
        image,
    )


def test_input_unchanged(detector, image):
    region = RectangleRegion(20, 20, 100, 40)

    image[20:60, 70] = 30

    original = image.copy()

    detector.refine(image, region)

    np.testing.assert_array_equal(image, original)


def test_seam_profile(image):
    image[:, 80] = 40

    strengths, continuity = seam_profile(
        image,
        SeamConfig(),
    )

    assert np.argmax(strengths) == 80
    assert continuity[80] == pytest.approx(1)


def test_small_patch():
    patch = np.zeros((4, 4), dtype=np.uint8)

    strengths, continuity = seam_profile(
        patch,
        SeamConfig(),
    )

    assert not np.any(strengths)
    assert not np.any(continuity)


@pytest.mark.parametrize("seed", range(20))
def test_area_conservation(detector, seed):
    rng = np.random.default_rng(seed)

    image = np.full((120, 160), 180, dtype=np.uint8)

    region = RectangleRegion(10, 10, 140, 100)

    for x in rng.integers(20, 140, size=8):
        image[10:110, x] = 30

    for y in rng.integers(20, 100, size=5):
        image[y, 10:150] = 30

    result = detector.refine(image, region)

    coverage = np.zeros_like(image)

    for rectangle in result.rectangles:
        target = coverage[
            rectangle.y : rectangle.y + rectangle.height,
            rectangle.x : rectangle.x + rectangle.width,
        ]

        assert not np.any(target)

        target[:] = 255

    expected = np.zeros_like(image)
    expected[10:110, 10:150] = 255

    np.testing.assert_array_equal(coverage, expected)

    assert result.area == region.area


@pytest.mark.parametrize(
    "region",
    [
        RectangleRegion(-1, 0, 10, 10),
        RectangleRegion(0, -1, 10, 10),
        RectangleRegion(0, 0, 0, 10),
        RectangleRegion(0, 0, 200, 10),
    ],
)
def test_invalid_region(detector, image, region):
    with pytest.raises(ValueError):
        detector.refine(image, region)


@pytest.mark.parametrize(
    "seam",
    [
        Seam("vertical", 0, 20, 1),
        Seam("vertical", 100, 20, 1),
        Seam("horizontal", 40, 20, 1),
        Seam("invalid", 10, 20, 1),
    ],
)
def test_invalid_split(seam):
    region = RectangleRegion(20, 20, 100, 40)

    with pytest.raises(ValueError):
        BlockSeamDetector.split(region, seam)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_side": 0},
        {"min_area": 0},
        {"sampling_radius": 0},
        {"min_contrast": 0},
        {"min_continuity": 1.1},
        {"max_depth": -1},
        {"max_parts": 0},
        {"trim_fraction": 0.5},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SeamConfig(**kwargs)
