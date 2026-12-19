from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.pig_templates import box_iou
from yeet.vision.detectors.sprite_pigs import SpritePigConfig, SpritePigDetector


def make_detector(*, search_scale=0.5):
    rng = np.random.default_rng(71)
    hsv = np.empty((32, 32, 3), dtype=np.uint8)
    hsv[:, :, 0] = rng.integers(42, 83, (32, 32))
    hsv[:, :, 1] = rng.integers(100, 255, (32, 32))
    hsv[:, :, 2] = rng.integers(110, 255, (32, 32))
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    sprite = SimpleNamespace(
        name="synthetic_green_shape",
        image=image,
        mask=np.full((32, 32), 255, dtype=np.uint8),
        width=32,
        height=32,
    )
    registry = Mock()
    registry.get.return_value = (sprite,)
    detector = SpritePigDetector(
        registry,
        SpritePigConfig(
            sizes=(24, 32),
            min_score=0.97,
            search_scale=search_scale,
        ),
    )
    scene = np.zeros((128, 240, 3), dtype=np.uint8)
    scene[60:92, 100:132] = hsv
    scene[60:92, 140:172] = hsv
    return detector, scene


def test_shared_search_retains_both_objects():
    detector, scene = make_detector()
    tiles = ((0, 0, 160, 128), (80, 0, 160, 128))
    reference = detector.detect_regions_reference(scene, tiles, min_extent=32)
    reference_stats = detector.last_result
    shared = detector.detect_regions(scene, tiles, min_extent=32)
    shared_stats = detector.last_result

    assert len(reference) == len(shared) == 2
    for expected in ((100, 60, 32, 32), (140, 60, 32, 32)):
        assert max(box_iou(expected, item.bbox) for item in shared) >= 0.90
    assert [item.bbox for item in shared] == [item.bbox for item in reference]
    assert [item.score for item in shared] == pytest.approx(
        [item.score for item in reference], abs=1e-4
    )
    assert shared_stats.templates_searched == reference_stats.templates_searched
    assert shared_stats.response_evaluations < reference_stats.response_evaluations


def test_unaligned_tiles_use_reference():
    detector, scene = make_detector()
    tiles = ((1, 1, 160, 126), (80, 0, 160, 128))
    detector.detect_regions_reference(scene, tiles)
    expected = detector.last_result
    detector.detect_regions_shared(scene, tiles)
    assert detector.last_result == expected


def test_non_half_scale_uses_reference():
    detector, scene = make_detector(search_scale=0.75)
    tiles = ((0, 0, 160, 128), (80, 0, 160, 128))
    detector.detect_regions_reference(scene, tiles)
    expected = detector.last_result
    detector.detect_regions_shared(scene, tiles)
    assert detector.last_result == expected


def test_empty_search_resets_statistics():
    detector, scene = make_detector()
    tiles = ((0, 0, 160, 128), (80, 0, 160, 128))
    detector.detect_regions_shared(scene, tiles)
    assert not detector.detect_regions_shared(scene, ())
    assert detector.last_result.count == 0
    assert detector.last_result.response_evaluations == 0
    assert not detector.detect_regions_shared(np.zeros_like(scene), tiles)
    assert detector.last_result.response_evaluations == 0


def test_min_extent_filters_templates_without_mutating_bank():
    detector, scene = make_detector()
    tiles = ((0, 0, 160, 128), (80, 0, 160, 128))
    initial = detector.templates
    assert not detector.detect_regions(scene, tiles, min_extent=48)
    assert detector.last_result.templates_searched == 0
    assert detector.templates is initial
    assert detector.detect_regions(scene, tiles, min_extent=32)


def test_invalid_min_extent():
    detector, scene = make_detector()
    with pytest.raises(ValueError, match="extent"):
        detector.detect_regions(scene, (), min_extent=0)


def test_default_search_preserves_reference_behavior():
    detector, scene = make_detector()
    tiles = ((0, 0, 160, 128), (80, 0, 160, 128))
    detector.detect_regions_reference(scene, tiles)
    expected = detector.last_result
    detector.detect_regions(scene, tiles)
    assert detector.last_result == expected
