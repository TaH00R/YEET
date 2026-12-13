import cv2
import numpy as np
import pytest

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.base import ShapeConstraints
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    BirdProfile,
    BirdType,
    bbox_iou,
    red_profile,
    suppress_duplicates,
)
from yeet.vision.segmentation import HSVRange

RED = (20, 20, 220)
GREEN = (50, 200, 100)
BLUE = (220, 100, 30)
YELLOW = (20, 230, 230)


@pytest.fixture
def detector():
    return BirdDetector()


@pytest.fixture
def scene():
    return np.zeros((300, 500, 3), dtype=np.uint8)


def test_empty_scene(detector, scene):
    assert detector.detect(scene).count == 0


def test_single_red_bird(detector, scene):
    cv2.circle(scene, (100, 150), 12, RED, -1)

    result = detector.detect(scene)

    assert result.count == 1
    assert result.detections[0].kind == "red"

    np.testing.assert_allclose(
        result.detections[0].center,
        (100, 150),
        atol=1,
    )


def test_multiple_red_birds(detector, scene):
    centers = [(100, 100), (200, 150), (300, 200)]

    for center in centers:
        cv2.circle(scene, center, 12, RED, -1)

    result = detector.detect(scene)

    assert result.count == 3

    np.testing.assert_allclose(
        [item.center for item in result.detections],
        centers,
        atol=1,
    )


def test_reject_other_colors(detector, scene):
    cv2.circle(scene, (100, 100), 12, GREEN, -1)
    cv2.circle(scene, (200, 100), 12, BLUE, -1)
    cv2.circle(scene, (300, 100), 12, YELLOW, -1)

    assert detector.detect(scene).count == 0


def test_reject_small_noise(detector, scene):
    cv2.circle(scene, (100, 100), 2, RED, -1)

    assert detector.detect(scene).count == 0


def test_reject_long_red_structure(detector, scene):
    scene[100:110, 50:450] = RED

    assert detector.detect(scene).count == 0


def test_mixed_scene(detector, scene):
    cv2.circle(scene, (100, 100), 12, RED, -1)
    cv2.circle(scene, (200, 100), 15, GREEN, -1)
    cv2.circle(scene, (300, 100), 2, RED, -1)

    scene[250:260, :] = RED

    result = detector.detect(scene)

    assert result.count == 1
    assert result.detections[0].kind == "red"


def test_custom_profile(scene):
    profile = BirdProfile(
        kind=BirdType.YELLOW,
        colors=HSVRange(
            hue_min=20,
            hue_max=35,
            saturation_min=100,
            value_min=100,
        ),
        constraints=ShapeConstraints(
            min_area=60,
            min_circularity=0.25,
        ),
        opening_size=3,
    )

    detector = BirdDetector(BirdDetectorConfig(profiles=(red_profile(), profile)))

    cv2.circle(scene, (100, 100), 12, RED, -1)
    cv2.circle(scene, (300, 150), 12, YELLOW, -1)

    result = detector.detect(scene)

    assert result.count == 2

    assert [item.kind for item in result.detections] == ["red", "yellow"]


def test_precomputed_hsv(detector, scene):
    cv2.circle(scene, (100, 100), 12, RED, -1)

    direct = detector.detect(scene)

    converted = detector.detect_hsv(bgr_to_hsv_opencv(scene))

    assert direct.detections == converted.detections


def test_input_not_modified(detector, scene):
    cv2.circle(scene, (100, 100), 12, RED, -1)

    original = scene.copy()

    detector.detect(scene)

    np.testing.assert_array_equal(scene, original)


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
        ((0, 0, 10, 10), (20, 20, 10, 10), 0.0),
        ((0, 0, 10, 10), (5, 0, 10, 10), 1 / 3),
        ((0, 0, 10, 10), (0, 0, 5, 5), 0.25),
        ((0, 0, 10, 10), (10, 0, 10, 10), 0.0),
    ],
)
def test_bbox_iou(first, second, expected):
    assert bbox_iou(first, second) == pytest.approx(expected)


def test_duplicate_suppression(detector, scene):
    cv2.circle(scene, (100, 100), 12, RED, -1)

    detection = detector.detect(scene).detections[0]

    result = suppress_duplicates(
        [detection, detection],
        0.5,
    )

    assert len(result) == 1


def test_duplicate_profiles():
    with pytest.raises(ValueError):
        BirdDetectorConfig(profiles=(red_profile(), red_profile()))


def test_empty_profiles():
    with pytest.raises(ValueError):
        BirdDetectorConfig(profiles=())


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1])
def test_invalid_duplicate_threshold(threshold):
    with pytest.raises(ValueError):
        BirdDetectorConfig(duplicate_iou=threshold)
