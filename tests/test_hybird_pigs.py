from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.hybrid_pigs import (
    HybridPigDetector,
    merge_detections,
    same_pig,
)
from yeet.vision.detectors.pig_templates import (
    PigMatch,
    PigTemplateConfig,
    PigTemplateDetector,
    box_iou,
    suppress_matches,
)
from yeet.vision.detectors.pigs import PigDetectionResult


def detection(x, y, w=20, h=20, score=0.95):
    return SimpleNamespace(
        bbox=(x, y, w, h),
        center=(x + w / 2, y + h / 2),
        score=score,
    )


def test_identical_boxes():
    assert (
        box_iou(
            (0, 0, 20, 20),
            (0, 0, 20, 20),
        )
        == 1
    )


def test_disjoint_boxes():
    assert (
        box_iou(
            (0, 0, 20, 20),
            (30, 30, 20, 20),
        )
        == 0
    )


def test_partial_overlap():
    assert box_iou(
        (0, 0, 20, 20),
        (10, 0, 20, 20),
    ) == pytest.approx(1 / 3)


def test_same_pig():
    assert same_pig(
        detection(100, 100),
        detection(102, 101),
    )


def test_adjacent_pigs():
    assert not same_pig(
        detection(100, 100),
        detection(122, 100),
    )


def test_merge_duplicate():
    first = detection(100, 100)
    second = detection(101, 102)

    assert merge_detections(
        (first,),
        (second,),
    ) == (first,)


def test_merge_missed_pig():
    first = detection(100, 100)
    second = detection(200, 100)

    assert merge_detections(
        (first,),
        (second,),
    ) == (first, second)


def test_merge_empty_baseline():
    first = detection(100, 100)

    assert merge_detections(
        (),
        (first,),
    ) == (first,)


def test_suppress_duplicate_templates():
    low = PigMatch(
        (100, 100, 20, 20),
        0.86,
        0.8,
    )

    high = PigMatch(
        (101, 101, 20, 20),
        0.97,
        0.8,
    )

    assert suppress_matches(
        (low, high),
        0.30,
    ) == (high,)


def test_preserve_adjacent_templates():
    first = PigMatch(
        (100, 100, 20, 20),
        0.95,
        0.8,
    )

    second = PigMatch(
        (122, 100, 20, 20),
        0.95,
        0.8,
    )

    assert (
        len(
            suppress_matches(
                (first, second),
                0.30,
            )
        )
        == 2
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scales": ()},
        {"scales": (-1,)},
        {"scales": (float("nan"),)},
        {"threshold": 0},
        {"threshold": 1.1},
        {"min_green_fraction": -1},
        {"overlap_threshold": 0},
        {"candidates_per_template": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        PigTemplateConfig(**kwargs)


@pytest.fixture
def template_directory(tmp_path):
    image = np.zeros(
        (24, 24, 3),
        dtype=np.uint8,
    )

    cv2.circle(
        image,
        (12, 12),
        11,
        (40, 200, 80),
        -1,
    )

    for x in (5, 19):
        cv2.circle(
            image,
            (x, 10),
            3,
            (240, 240, 240),
            -1,
        )

    cv2.ellipse(
        image,
        (12, 14),
        (6, 4),
        0,
        0,
        360,
        (60, 240, 140),
        -1,
    )

    for x in (10, 14):
        cv2.circle(
            image,
            (x, 14),
            1,
            (0, 50, 0),
            -1,
        )

    mask = np.full(
        (24, 24),
        255,
        dtype=np.uint8,
    )

    cv2.imwrite(
        str(tmp_path / "pig_001.png"),
        image,
    )

    cv2.imwrite(
        str(tmp_path / "pig_001_mask.png"),
        mask,
    )

    return tmp_path, image


def test_template_recognition(template_directory):
    directory, pig = template_directory

    detector = PigTemplateDetector(
        directory,
        PigTemplateConfig(scales=(1.0,)),
    )

    image = np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )

    image[80:104, 100:124] = pig

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    matches = detector.match_hsv(hsv)

    assert any(match.bbox == (100, 80, 24, 24) for match in matches)


def test_empty_scene(template_directory):
    directory, _ = template_directory

    detector = PigTemplateDetector(
        directory,
        PigTemplateConfig(scales=(1.0,)),
    )

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    assert detector.match_hsv(image) == ()


def test_plain_grass(template_directory):
    directory, _ = template_directory

    detector = PigTemplateDetector(
        directory,
        PigTemplateConfig(scales=(1.0,)),
    )

    image = np.zeros(
        (200, 300, 3),
        dtype=np.uint8,
    )

    image[150:180] = (50, 200, 100)

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    assert detector.match_hsv(hsv) == ()


def test_missing_templates(tmp_path):
    with pytest.raises(ValueError):
        PigTemplateDetector(tmp_path)


def test_hybrid_preserves_diagnostics(tmp_path):
    mask = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    baseline = Mock()

    baseline.detect_hsv.return_value = PigDetectionResult(
        detections=(),
        raw_mask=mask,
        cleaned_mask=mask,
        total_components=1,
        geometry_candidates=0,
    )

    appearance = Mock()

    appearance.detect_hsv.return_value = (detection(20, 20),)

    detector = HybridPigDetector(
        tmp_path,
        baseline=baseline,
        appearance=appearance,
    )

    result = detector.detect_hsv(
        np.zeros(
            (100, 100, 3),
            dtype=np.uint8,
        )
    )

    assert result.count == 1
    assert result.total_components == 1
    assert result.geometry_candidates == 0
    assert result.raw_mask is mask
