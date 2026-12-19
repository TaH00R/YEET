from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.candidate_pigs import (
    CandidatePigConfig,
    CandidatePigDetector,
)
from yeet.vision.detectors.sprite_pigs import (
    PigSpriteMatch,
    SpritePigConfig,
    SpritePigDetector,
    match_to_detection,
    suppress_pig_matches,
)


@pytest.fixture
def registry():
    image = np.zeros(
        (24, 24, 3),
        dtype=np.uint8,
    )

    mask = np.zeros(
        (24, 24),
        dtype=np.uint8,
    )

    cv2.circle(
        mask,
        (12, 12),
        10,
        255,
        -1,
    )

    image[mask > 0] = (45, 190, 95)

    cv2.circle(
        image,
        (8, 9),
        3,
        (230, 240, 230),
        -1,
    )

    cv2.circle(
        image,
        (16, 9),
        3,
        (230, 240, 230),
        -1,
    )

    cv2.circle(
        image,
        (12, 15),
        4,
        (30, 120, 65),
        -1,
    )

    sprite = SimpleNamespace(
        name="PIG_TEST",
        image=image,
        mask=mask,
        width=24,
        height=24,
    )

    result = Mock()
    result.get.return_value = (sprite,)

    return result


@pytest.fixture
def detector(registry):
    return SpritePigDetector(
        registry,
        SpritePigConfig(
            search_scale=1.0,
            sizes=(24,),
            min_score=0.90,
        ),
    )


def make_match(
    bbox=(10, 10, 24, 24),
    score=0.95,
):
    return PigSpriteMatch(
        bbox=bbox,
        score=score,
        sprite_name="PIG_TEST",
        green_fraction=0.75,
    )


def test_invalid_search_scale():
    with pytest.raises(ValueError):
        SpritePigConfig(search_scale=0)


def test_invalid_sizes():
    with pytest.raises(ValueError):
        SpritePigConfig(sizes=())


def test_invalid_candidate_budget():
    with pytest.raises(ValueError):
        SpritePigConfig(max_candidates=0)


def test_template_construction(detector):
    assert len(detector.templates) == 1
    assert detector.templates[0].active_pixels > 0


def test_empty_scene(detector):
    hsv = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    assert detector.detect_hsv(hsv) == ()


def test_invalid_image(detector):
    with pytest.raises(ValueError):
        detector.detect_hsv(np.zeros((100, 100), dtype=np.uint8))


def test_match_conversion():
    detection = match_to_detection(make_match())

    assert detection.kind == "pig"
    assert detection.bbox == (10, 10, 24, 24)
    assert detection.center == (22, 22)
    assert detection.score == 0.95


def test_overlap_suppression():
    matches = (
        make_match(score=0.95),
        make_match(
            bbox=(11, 11, 24, 24),
            score=0.90,
        ),
    )

    result = suppress_pig_matches(
        matches,
        0.30,
        10,
    )

    assert len(result) == 1
    assert result[0].score == 0.95


def test_separate_matches_preserved():
    matches = (
        make_match(),
        make_match(
            bbox=(60, 60, 24, 24),
        ),
    )

    result = suppress_pig_matches(
        matches,
        0.30,
        10,
    )

    assert len(result) == 2


def test_candidate_limit():
    matches = tuple(
        make_match(
            bbox=(index * 30, 10, 24, 24),
        )
        for index in range(10)
    )

    result = suppress_pig_matches(
        matches,
        0.30,
        3,
    )

    assert len(result) == 3


def test_synthetic_sprite_localization(
    registry,
    detector,
):
    sprite = registry.get.return_value[0]

    image = np.full(
        (100, 100, 3),
        40,
        dtype=np.uint8,
    )

    patch = image[40:64, 30:54]

    active = sprite.mask > 0

    patch[active] = sprite.image[active]

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    result = detector.search(hsv)

    assert result.count >= 1

    best = max(
        result.matches,
        key=lambda match: match.score,
    )

    assert abs(best.bbox[0] - 30) <= 2
    assert abs(best.bbox[1] - 40) <= 2
    assert best.score >= 0.90


def test_sprite_recovery_called():
    hsv = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    sprite_detector = Mock()

    sprite_detector.detect_hsv.return_value = (match_to_detection(make_match()),)

    detector = CandidatePigDetector(
        sprite_detector=sprite_detector,
    )

    assert detector.detect_hsv(hsv).count == 1

    sprite_detector.detect_hsv.assert_called_once()


def test_sprite_recovery_cached():
    hsv = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    sprite_detector = Mock()

    sprite_detector.detect_hsv.return_value = (match_to_detection(make_match()),)

    detector = CandidatePigDetector(
        sprite_detector=sprite_detector,
    )

    for _ in range(5):
        detector.detect_hsv(hsv)

    sprite_detector.detect_hsv.assert_called_once()

    assert detector.cache_info().hits == 4
    assert detector.cache_info().sprite_calls == 1


def test_sprite_recovery_disabled():
    hsv = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    sprite_detector = Mock()

    detector = CandidatePigDetector(
        sprite_detector=sprite_detector,
        config=CandidatePigConfig(
            sprite_recovery_enabled=False,
        ),
    )

    detector.detect_hsv(hsv)

    sprite_detector.detect_hsv.assert_not_called()


def test_forced_sprite_recovery():
    hsv = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    sprite_detector = Mock()

    sprite_detector.detect_hsv.return_value = ()

    detector = CandidatePigDetector(
        sprite_detector=sprite_detector,
        config=CandidatePigConfig(
            recover_empty=False,
        ),
    )

    detector.detect_hsv(hsv)

    sprite_detector.detect_hsv.assert_not_called()

    detector.detect_hsv(
        hsv,
        force_recovery=True,
    )

    sprite_detector.detect_hsv.assert_called_once()
