from dataclasses import replace

import cv2
import numpy as np
import pytest

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    universal_profiles,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    BirdSearchRegion,
    ContextualBirdDetector,
    build_search_region,
)
from yeet.vision.detectors.slingshot import SlingshotDetection


@pytest.fixture
def slingshot():
    return SlingshotDetection(
        bbox=(280, 220, 40, 80),
        anchor=(300.0, 210.0),
        score=0.95,
        scale=1.0,
    )


@pytest.fixture
def scene():
    return np.zeros((600, 1000, 3), dtype=np.uint8)


@pytest.fixture
def detector():
    return ContextualBirdDetector(BirdDetector())


def test_region_dimensions(slingshot):
    region, fallback = build_search_region(
        1000,
        600,
        slingshot,
        BirdSearchConfig(),
    )

    assert not fallback
    assert region.bbox == (180, 146, 440, 192)
    assert region.area == 84_480


def test_region_clipping(slingshot):
    slingshot = replace(
        slingshot,
        bbox=(0, 10, 40, 80),
        anchor=(20.0, 5.0),
    )

    region, fallback = build_search_region(
        1000,
        600,
        slingshot,
        BirdSearchConfig(),
    )

    assert not fallback
    assert region.x0 == 0
    assert region.y0 == 0


def test_reverse_queue(slingshot):
    region, fallback = build_search_region(
        1000,
        600,
        slingshot,
        BirdSearchConfig(queue_direction=-1),
    )

    assert not fallback
    assert region.x0 == 0
    assert region.x1 == 420


def test_missing_slingshot():
    region, fallback = build_search_region(
        1000,
        600,
        None,
        BirdSearchConfig(),
    )

    assert fallback
    assert region.bbox == (0, 0, 1000, 600)


@pytest.mark.parametrize("score", [0.0, 0.5, float("nan")])
def test_unreliable_slingshot(slingshot, score):
    region, fallback = build_search_region(
        1000,
        600,
        replace(slingshot, score=score),
        BirdSearchConfig(),
    )

    assert fallback
    assert region.area == 600_000


def test_invalid_anchor(slingshot):
    region, fallback = build_search_region(
        1000,
        600,
        replace(slingshot, anchor=(-10.0, 200.0)),
        BirdSearchConfig(),
    )

    assert fallback
    assert region.area == 600_000


def test_scale_adaptation(slingshot):
    original, _ = build_search_region(
        2000,
        1200,
        slingshot,
        BirdSearchConfig(),
    )

    scaled = replace(
        slingshot,
        bbox=(560, 440, 80, 160),
        anchor=(600.0, 420.0),
        scale=2.0,
    )

    enlarged, _ = build_search_region(
        2000,
        1200,
        scaled,
        BirdSearchConfig(),
    )

    assert enlarged.width == original.width * 2
    assert enlarged.height == original.height * 2
    assert enlarged.area == original.area * 4


def test_coordinate_restoration(detector, scene, slingshot):
    cv2.circle(scene, (300, 210), 12, (20, 20, 220), -1)

    hsv = bgr_to_hsv_opencv(scene)

    baseline = detector.detector.detect_hsv(hsv)
    contextual = detector.detect_hsv(hsv, slingshot)

    assert baseline.count == contextual.count == 1

    original = baseline.detections[0]
    restored = contextual.detections[0]

    assert original.bbox == restored.bbox
    assert original.area == restored.area
    assert original.kind == restored.kind

    np.testing.assert_allclose(
        original.center,
        restored.center,
    )

    assert original.score == pytest.approx(restored.score)


def test_outside_candidate_rejection(
    detector,
    scene,
    slingshot,
):
    cv2.circle(scene, (300, 210), 12, (20, 20, 220), -1)
    cv2.circle(scene, (850, 400), 12, (20, 20, 220), -1)

    hsv = bgr_to_hsv_opencv(scene)

    baseline = detector.detector.detect_hsv(hsv)
    contextual = detector.detect_hsv(hsv, slingshot)

    assert baseline.count == 2
    assert contextual.count == 1


def test_waiting_birds(detector, scene, slingshot):
    for x in (360, 400, 440):
        cv2.circle(scene, (x, 290), 12, (20, 20, 220), -1)

    result = detector.detect_hsv(
        bgr_to_hsv_opencv(scene),
        slingshot,
    )

    assert result.count == 3


def test_fallback_equivalence(detector, scene):
    cv2.circle(scene, (850, 400), 12, (20, 20, 220), -1)

    hsv = bgr_to_hsv_opencv(scene)

    baseline = detector.detector.detect_hsv(hsv)
    contextual = detector.detect_hsv(hsv, None)

    assert contextual.used_fallback
    assert contextual.detections == baseline.detections
    assert contextual.pixel_reduction == 0.0


def test_cropped_masks(detector, scene, slingshot):
    result = detector.detect_hsv(
        bgr_to_hsv_opencv(scene),
        slingshot,
    )

    expected = (
        result.region.height,
        result.region.width,
    )

    for mask in result.local_result.raw_masks.values():
        assert mask.shape == expected

    for mask in result.local_result.cleaned_masks.values():
        assert mask.shape == expected


def test_pixel_reduction(detector, scene, slingshot):
    result = detector.detect_hsv(
        bgr_to_hsv_opencv(scene),
        slingshot,
    )

    assert result.processed_pixels == 84_480
    assert result.frame_area == 600_000
    assert result.pixel_reduction == pytest.approx(0.8592)


def test_input_unchanged(detector, scene, slingshot):
    hsv = bgr_to_hsv_opencv(scene)
    original = hsv.copy()

    detector.detect_hsv(hsv, slingshot)

    np.testing.assert_array_equal(hsv, original)


def test_universal_contextual_detection(scene, slingshot):
    detector = ContextualBirdDetector(
        BirdDetector(
            BirdDetectorConfig(
                profiles=universal_profiles(),
            )
        )
    )

    cv2.circle(scene, (300, 210), 12, (20, 20, 220), -1)
    cv2.circle(scene, (360, 290), 12, (20, 230, 230), -1)
    cv2.circle(scene, (400, 290), 8, (220, 100, 30), -1)

    cv2.circle(scene, (850, 400), 12, (20, 230, 230), -1)

    result = detector.detect_hsv(
        bgr_to_hsv_opencv(scene),
        slingshot,
    )

    assert result.count == 3

    assert {detection.kind for detection in result.detections} == {
        "red",
        "yellow",
        "blue",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"forward_extent": 0.0},
        {"backward_extent": -1.0},
        {"upward_extent": float("inf")},
        {"downward_extent": float("nan")},
        {"min_slingshot_score": 1.1},
        {"queue_direction": 0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BirdSearchConfig(**kwargs)


def test_invalid_region():
    with pytest.raises(ValueError):
        BirdSearchRegion(100, 100, 50, 50)


def test_invalid_image(detector):
    with pytest.raises(ValueError):
        detector.detect_hsv(
            np.zeros((100, 100), dtype=np.uint8),
            None,
        )
