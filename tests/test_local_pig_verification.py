from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from yeet.control.local_pig_verification import (
    locations_confirmed,
    matches_position,
    overlap_score,
    reverify_pig_count,
    search_regions,
)
from yeet.world.geometry import BoundingBox


def test_identical_overlap():
    box = BoundingBox(40, 40, 24, 24)

    assert overlap_score(box, box) == 1.0


def test_small_movement():
    assert matches_position(
        BoundingBox(40, 40, 24, 24),
        BoundingBox(43, 39, 24, 24),
    )


def test_unrelated_position():
    assert not matches_position(
        BoundingBox(40, 40, 24, 24),
        BoundingBox(80, 80, 24, 24),
    )


def test_fragment_rejected():
    assert not matches_position(
        BoundingBox(40, 40, 24, 24),
        BoundingBox(45, 45, 8, 8),
    )


def test_search_region():
    assert search_regions(
        (BoundingBox(40, 40, 24, 24),),
        100,
        100,
    ) == ((24, 24, 56, 56),)


def test_clipped_region():
    assert search_regions(
        (BoundingBox(0, 0, 24, 24),),
        100,
        100,
    ) == ((0, 0, 40, 40),)


def test_multiple_locations():
    expected = (
        BoundingBox(10, 40, 24, 24),
        BoundingBox(50, 40, 24, 24),
    )

    detected = (
        BoundingBox(51, 41, 24, 24),
        BoundingBox(11, 39, 24, 24),
    )

    assert locations_confirmed(expected, detected)


def test_missing_location():
    expected = (
        BoundingBox(10, 40, 24, 24),
        BoundingBox(50, 40, 24, 24),
    )

    assert not locations_confirmed(
        expected,
        expected[:1],
    )


def test_duplicate_location():
    first = BoundingBox(10, 40, 24, 24)
    second = BoundingBox(50, 40, 24, 24)

    assert not locations_confirmed(
        (first, second),
        (first, first),
    )


@patch("yeet.control.local_pig_verification.make_candidate")
def test_local_reverification(make_candidate):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    known = (BoundingBox(40, 40, 24, 24),)

    detector = Mock()
    detector.config.sizes = (16, 20, 24, 32)
    detector.detect_regions.return_value = (Mock(),)

    verifier = Mock()
    verifier.verify.return_value.pigs = (SimpleNamespace(bbox=(42, 40, 24, 24)),)

    assert (
        reverify_pig_count(
            image,
            known,
            (),
            detector,
            verifier,
        )
        == 1
    )

    detector.detect_regions.assert_called_once()
    verifier.verify.assert_called_once()
    make_candidate.assert_called_once()


def test_no_local_matches():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detector = Mock()
    detector.config.sizes = (16, 20, 24, 32)
    detector.detect_regions.return_value = ()

    verifier = Mock()

    assert (
        reverify_pig_count(
            image,
            (BoundingBox(40, 40, 24, 24),),
            (),
            detector,
            verifier,
        )
        is None
    )

    verifier.verify.assert_not_called()
