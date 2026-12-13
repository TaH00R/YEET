import cv2
import numpy as np
import pytest

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.base import ShapeConstraints
from yeet.vision.detectors.pigs import (
    PigDetector,
    PigDetectorConfig,
)

GREEN = (50, 200, 100)
RED = (0, 0, 255)
BLUE = (255, 0, 0)


@pytest.fixture
def detector():
    return PigDetector()


@pytest.fixture
def scene():
    return np.zeros(
        (300, 500, 3),
        dtype=np.uint8,
    )


def test_empty_scene(detector, scene):
    result = detector.detect(scene)

    assert result.count == 0
    assert result.total_components == 0


def test_single_pig(detector, scene):
    cv2.circle(
        scene,
        (250, 150),
        15,
        GREEN,
        -1,
    )

    result = detector.detect(scene)

    assert result.count == 1

    detection = result.detections[0]

    assert detection.kind == "pig"

    np.testing.assert_allclose(
        detection.center,
        (250, 150),
        atol=1,
    )

    assert 0 <= detection.score <= 1


def test_multiple_pigs(detector, scene):
    centers = [
        (100, 100),
        (250, 150),
        (400, 200),
    ]

    for center in centers:
        cv2.circle(
            scene,
            center,
            15,
            GREEN,
            -1,
        )

    result = detector.detect(scene)

    assert result.count == 3

    np.testing.assert_allclose(
        [item.center for item in result.detections],
        centers,
        atol=1,
    )


def test_reject_grass(detector, scene):
    scene[270:280, :] = GREEN

    result = detector.detect(scene)

    assert result.total_components == 1
    assert result.geometry_candidates == 0
    assert result.count == 0


def test_reject_small_noise(detector, scene):
    cv2.circle(
        scene,
        (100, 100),
        3,
        GREEN,
        -1,
    )

    result = detector.detect(scene)

    assert result.count == 0


def test_reject_other_colors(detector, scene):
    cv2.circle(
        scene,
        (100, 100),
        15,
        RED,
        -1,
    )

    cv2.circle(
        scene,
        (300, 150),
        15,
        BLUE,
        -1,
    )

    result = detector.detect(scene)

    assert result.count == 0


def test_pig_with_small_holes(detector, scene):
    cv2.circle(
        scene,
        (250, 150),
        20,
        GREEN,
        -1,
    )

    scene[145, 245] = 0
    scene[145, 255] = 0

    result = detector.detect(scene)

    assert result.count == 1


def test_mixed_scene(detector, scene):
    cv2.circle(
        scene,
        (250, 150),
        15,
        GREEN,
        -1,
    )

    scene[270:280, :] = GREEN

    cv2.circle(
        scene,
        (100, 100),
        3,
        GREEN,
        -1,
    )

    cv2.circle(
        scene,
        (400, 100),
        15,
        RED,
        -1,
    )

    result = detector.detect(scene)

    assert result.count == 1

    assert result.total_components > result.count

    np.testing.assert_allclose(
        result.detections[0].center,
        (250, 150),
        atol=1,
    )


def test_precomputed_hsv(detector, scene):
    cv2.circle(
        scene,
        (250, 150),
        15,
        GREEN,
        -1,
    )

    first = detector.detect(scene)

    hsv = bgr_to_hsv_opencv(scene)

    second = detector.detect_hsv(hsv)

    assert first.detections == second.detections

    np.testing.assert_array_equal(
        first.cleaned_mask,
        second.cleaned_mask,
    )


def test_custom_constraints(scene):
    detector = PigDetector(
        PigDetectorConfig(
            constraints=ShapeConstraints(
                min_area=2000,
            )
        )
    )

    cv2.circle(
        scene,
        (250, 150),
        15,
        GREEN,
        -1,
    )

    assert detector.detect(scene).count == 0


def test_input_not_modified(detector, scene):
    cv2.circle(
        scene,
        (250, 150),
        15,
        GREEN,
        -1,
    )

    original = scene.copy()

    detector.detect(scene)

    np.testing.assert_array_equal(
        scene,
        original,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": 0},
        {"min_area": 500, "max_area": 100},
        {"min_aspect": 0},
        {"min_aspect": 2, "max_aspect": 1},
        {"min_fill": -0.1},
        {"min_circularity": 1.1},
        {"min_solidity": 1.5},
    ],
)
def test_invalid_constraints(kwargs):
    with pytest.raises(ValueError):
        ShapeConstraints(**kwargs)
