from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.candidate_pigs import (
    CandidatePigConfig,
    CandidatePigDetector,
    relaxed_pig_config,
)
from yeet.vision.detectors.pigs import (
    PigDetectionResult,
    PigDetector,
)


@pytest.fixture
def hsv():
    return np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )


def empty_result(hsv):
    mask = np.zeros(
        hsv.shape[:2],
        dtype=np.uint8,
    )

    return PigDetectionResult(
        detections=(),
        raw_mask=mask,
        cleaned_mask=mask.copy(),
        total_components=0,
        geometry_candidates=0,
    )


def test_relaxed_config():
    config = relaxed_pig_config()

    assert config.opening_size == 3
    assert config.constraints.min_area == 24
    assert config.colors.saturation_min == 50


def test_relaxed_small_candidate(hsv):
    hsv[30:37, 30:37] = (55, 180, 180)

    strict = PigDetector()
    relaxed = PigDetector(relaxed_pig_config())

    assert strict.detect_hsv(hsv).count == 0
    assert relaxed.detect_hsv(hsv).count == 1


def test_relaxed_candidate_generation(hsv):
    hsv[30:37, 30:37] = (55, 180, 180)

    detector = CandidatePigDetector(
        config=CandidatePigConfig(
            relaxed_enabled=True,
        )
    )

    assert detector.detect_hsv(hsv).count == 1


def test_strict_candidate_preserved(hsv):
    hsv[30:50, 30:50] = (55, 180, 180)

    detector = CandidatePigDetector(
        config=CandidatePigConfig(
            relaxed_enabled=True,
        )
    )

    assert detector.detect_hsv(hsv).count == 1


def test_partial_group_recovery(hsv):
    hsv[20:40, 20:40] = (55, 180, 180)
    hsv[60:67, 60:67] = (55, 180, 180)

    detector = CandidatePigDetector(
        config=CandidatePigConfig(
            relaxed_enabled=True,
        )
    )

    assert detector.detect_hsv(hsv).count == 2


def test_relaxed_disabled_by_default(hsv):
    hsv[30:37, 30:37] = (55, 180, 180)

    detector = CandidatePigDetector()

    assert detector.detect_hsv(hsv).count == 0


def test_identical_frame_cache(hsv):
    detector = CandidatePigDetector()

    first = detector.detect_hsv(hsv)
    second = detector.detect_hsv(hsv.copy())

    assert first is second
    assert detector.cache_info().hits == 1
    assert detector.cache_info().misses == 1


def test_changed_frame_invalidates_cache(hsv):
    detector = CandidatePigDetector()

    detector.detect_hsv(hsv)

    hsv[10, 10] = (55, 180, 180)

    detector.detect_hsv(hsv)

    assert detector.cache_info().hits == 0
    assert detector.cache_info().misses == 2


def test_explicit_invalidation(hsv):
    detector = CandidatePigDetector()

    detector.detect_hsv(hsv)
    detector.invalidate()
    detector.detect_hsv(hsv)

    assert detector.cache_info().misses == 2


def test_force_recovery_cache_key(hsv):
    recovery = Mock()
    recovery.detect_hsv.return_value = empty_result(hsv)

    detector = CandidatePigDetector(
        recovery=recovery,
        config=CandidatePigConfig(
            recover_empty=False,
        ),
    )

    detector.detect_hsv(hsv)

    recovery.detect_hsv.assert_not_called()

    detector.detect_hsv(
        hsv,
        force_recovery=True,
    )

    recovery.detect_hsv.assert_called_once()


def test_expensive_fallback_cached(hsv):
    recovery = Mock()
    recovery.detect_hsv.return_value = empty_result(hsv)

    detector = CandidatePigDetector(
        recovery=recovery,
    )

    for _ in range(5):
        detector.detect_hsv(hsv)

    recovery.detect_hsv.assert_called_once()

    stats = detector.cache_info()

    assert stats.hits == 4
    assert stats.fallback_calls == 1


def test_cache_disabled(hsv):
    detector = CandidatePigDetector(
        config=CandidatePigConfig(
            cache_enabled=False,
        )
    )

    detector.detect_hsv(hsv)
    detector.detect_hsv(hsv)

    assert detector.cache_info().hits == 0
    assert detector.cache_info().misses == 2


def test_invalid_candidate_budget():
    with pytest.raises(ValueError):
        CandidatePigConfig(
            max_relaxed_candidates=0,
        )


def test_relaxed_budget(hsv):
    hsv[20:27, 20:27] = (55, 180, 180)
    hsv[40:47, 40:47] = (55, 180, 180)
    hsv[60:67, 60:67] = (55, 180, 180)

    detector = CandidatePigDetector(
        config=CandidatePigConfig(
            relaxed_enabled=True,
            max_relaxed_candidates=2,
        )
    )

    assert detector.detect_hsv(hsv).count == 2
