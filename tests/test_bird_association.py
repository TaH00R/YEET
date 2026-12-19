from dataclasses import replace
from itertools import permutations

import cv2
import numpy as np
import pytest

from yeet.vision.detectors.bird_association import (
    BirdAssociationConfig,
    BirdComponentAssociator,
    containment,
    evaluate_fragment,
)
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    universal_profiles,
)


@pytest.fixture
def detector():
    return BirdDetector(
        BirdDetectorConfig(
            profiles=universal_profiles(),
        )
    )


@pytest.fixture
def associator():
    return BirdComponentAssociator()


@pytest.fixture
def candidates(detector):
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.circle(image, (60, 80), 12, (20, 20, 220), -1)
    cv2.circle(image, (150, 80), 6, (20, 130, 240), -1)

    detections = detector.detect(image).detections

    red = next(item for item in detections if item.kind == "red")
    orange = next(item for item in detections if item.kind == "orange")

    return red, orange


def move_detection(detection, x, y):
    component = detection.features.component

    dx = x - component.x
    dy = y - component.y

    component = replace(
        component,
        x=x,
        y=y,
        center_x=component.center_x + dx,
        center_y=component.center_y + dy,
    )

    return replace(
        detection,
        features=replace(
            detection.features,
            component=component,
        ),
    )


def make_fragment(parent, fragment):
    x, y, width, height = parent.bbox
    _, _, fw, fh = fragment.bbox

    return move_detection(
        fragment,
        x + (width - fw) // 2,
        y + (height - fh) // 2,
    )


def test_containment_complete():
    assert (
        containment(
            (10, 10, 5, 5),
            (0, 0, 20, 20),
        )
        == 1.0
    )


def test_containment_partial():
    assert (
        containment(
            (15, 0, 10, 10),
            (0, 0, 20, 20),
        )
        == 0.5
    )


def test_containment_disjoint():
    assert (
        containment(
            (30, 30, 10, 10),
            (0, 0, 20, 20),
        )
        == 0.0
    )


def test_containment_asymmetric():
    small = (5, 5, 10, 10)
    large = (0, 0, 20, 20)

    assert containment(small, large) == 1.0
    assert containment(large, small) == 0.25


def test_invalid_bbox():
    assert (
        containment(
            (0, 0, 0, 10),
            (0, 0, 20, 20),
        )
        == 0.0
    )


def test_empty(associator):
    result = associator.associate(())

    assert result.count == 0
    assert result.removed_count == 0
    assert result.comparisons == 0
    assert result.reduction == 0.0


def test_single_candidate(associator, candidates):
    red, _ = candidates

    result = associator.associate((red,))

    assert result.detections == (red,)
    assert result.removed_count == 0


def test_independent_birds(associator, candidates):
    result = associator.associate(candidates)

    assert result.count == 2
    assert result.removed_count == 0


def test_fragment_association(associator, candidates):
    red, orange = candidates
    orange = make_fragment(red, orange)

    result = associator.associate((red, orange))

    assert result.detections == (red,)
    assert result.removed_count == 1
    assert result.fragments[0].parent == red
    assert result.fragments[0].fragment == orange
    assert result.reduction == 0.5


def test_high_score_fragment(associator, candidates):
    red, orange = candidates

    red = replace(red, score=0.55)
    orange = replace(
        make_fragment(red, orange),
        score=0.99,
    )

    result = associator.associate((orange, red))

    assert result.detections == (red,)


def test_unrelated_species(associator, candidates):
    red, orange = candidates

    blue = replace(
        make_fragment(red, orange),
        kind="blue",
    )

    result = associator.associate((red, blue))

    assert result.count == 2


def test_same_species_retained(associator, candidates):
    red, orange = candidates

    smaller_red = replace(
        make_fragment(red, orange),
        kind="red",
    )

    result = associator.associate((red, smaller_red))

    assert result.count == 2


def test_similar_size_retained(associator, candidates):
    red, _ = candidates
    orange = replace(red, kind="orange")

    result = associator.associate((red, orange))

    assert result.count == 2


def test_weak_parent(candidates):
    red, orange = candidates

    red = replace(red, score=0.10)
    orange = make_fragment(red, orange)

    result = evaluate_fragment(
        orange,
        red,
        BirdAssociationConfig(),
    )

    assert result is None


def test_deterministic_order(associator, candidates):
    red, orange = candidates

    fragment = make_fragment(red, orange)
    scene = (red, orange, fragment)

    expected = associator.associate(scene)

    for ordering in permutations(scene):
        assert associator.associate(ordering) == expected


def test_accounting_invariant(associator, candidates):
    red, orange = candidates

    result = associator.associate((red, orange, make_fragment(red, orange)))

    assert result.count + result.removed_count == result.input_count


def test_idempotency(associator, candidates):
    red, orange = candidates

    first = associator.associate((red, orange, make_fragment(red, orange)))

    second = associator.associate(first.detections)

    assert first.detections == second.detections
    assert second.removed_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_fragment_area_ratio": 0},
        {"min_containment": -1},
        {"max_center_distance": float("nan")},
        {"max_fragment_extent_ratio": 1.1},
        {"min_body_score": float("inf")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        BirdAssociationConfig(**kwargs)
