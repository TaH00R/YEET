from unittest.mock import Mock

import numpy as np
import pytest

from yeet.vision.detectors.candidate_pigs import (
    CandidatePigConfig,
    CandidatePigDetector,
)


@pytest.fixture
def hsv():
    return np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )


def test_baseline_fast_path(hsv):
    baseline = Mock()
    recovery = Mock()

    baseline.detect_hsv.return_value.count = 8

    detector = CandidatePigDetector(
        baseline=baseline,
        recovery=recovery,
    )

    result = detector.detect_hsv(hsv)

    assert result.count == 8

    recovery.detect_hsv.assert_not_called()


def test_empty_recovery(hsv):
    baseline = Mock()
    recovery = Mock()

    baseline.detect_hsv.return_value.count = 0
    recovery.detect_hsv.return_value.count = 2

    detector = CandidatePigDetector(
        baseline=baseline,
        recovery=recovery,
    )

    assert detector.detect_hsv(hsv).count == 2

    recovery.detect_hsv.assert_called_once_with(hsv)


def test_forced_recovery(hsv):
    baseline = Mock()
    recovery = Mock()

    baseline.detect_hsv.return_value.count = 1
    recovery.detect_hsv.return_value.count = 3

    detector = CandidatePigDetector(
        baseline=baseline,
        recovery=recovery,
    )

    result = detector.detect_hsv(
        hsv,
        force_recovery=True,
    )

    assert result.count == 3


def test_disabled_recovery(hsv):
    baseline = Mock()
    recovery = Mock()

    baseline.detect_hsv.return_value.count = 0

    detector = CandidatePigDetector(
        baseline=baseline,
        recovery=recovery,
        config=CandidatePigConfig(
            recover_empty=False,
        ),
    )

    assert detector.detect_hsv(hsv).count == 0

    recovery.detect_hsv.assert_not_called()


def test_no_recovery_detector(hsv):
    baseline = Mock()

    baseline.detect_hsv.return_value.count = 0

    detector = CandidatePigDetector(
        baseline=baseline,
    )

    assert detector.detect_hsv(hsv).count == 0
