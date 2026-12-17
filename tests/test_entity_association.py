import math

import pytest

from yeet.vision.association import (
    AssociationConfig,
    associate_entities,
    association_cost,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox


def observation(
    entity_id: int,
    x: int,
    y: int,
    width: int = 30,
    height: int = 30,
) -> EntityObservation:
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=0.95,
    )


def test_identical_observation():
    entity = observation(1, 100, 100)

    assert association_cost(entity, entity) == 0.0


@pytest.mark.parametrize("offset", range(1, 21))
def test_displacement_increases_cost(offset):
    previous = observation(1, 100, 100)
    current = observation(2, 100 + offset, 100)
    farther = observation(3, 101 + offset, 100)

    assert association_cost(previous, current) < association_cost(previous, farther)


def test_distance_gate():
    previous = observation(1, 100, 100)
    current = observation(2, 500, 500)

    assert math.isinf(association_cost(previous, current))


def test_size_gate():
    previous = observation(1, 100, 100)
    current = observation(2, 90, 90, 100, 100)

    assert math.isinf(association_cost(previous, current))


def test_reordered_detections():
    tracks = [
        observation(1, 100, 100),
        observation(2, 200, 100),
        observation(3, 300, 100),
    ]

    detections = [
        observation(1, 302, 101),
        observation(2, 102, 102),
        observation(3, 198, 100),
    ]

    result = associate_entities(tracks, detections)

    assert [(m.track_index, m.detection_index) for m in result.matches] == [
        (0, 1),
        (1, 2),
        (2, 0),
    ]

    assert not result.unmatched_tracks
    assert not result.unmatched_detections


def test_missing_detection():
    tracks = [
        observation(1, 100, 100),
        observation(2, 200, 100),
        observation(3, 300, 100),
    ]

    detections = [
        observation(1, 101, 100),
        observation(2, 301, 100),
    ]

    result = associate_entities(tracks, detections)

    assert len(result.matches) == 2
    assert result.unmatched_tracks == (1,)
    assert not result.unmatched_detections


def test_new_detection():
    tracks = [observation(1, 100, 100)]

    detections = [
        observation(1, 102, 100),
        observation(2, 500, 500),
    ]

    result = associate_entities(tracks, detections)

    assert len(result.matches) == 1
    assert result.unmatched_detections == (1,)


def test_one_to_one_matching():
    tracks = [
        observation(1, 100, 100),
        observation(2, 105, 100),
    ]

    detections = [observation(1, 102, 100)]

    result = associate_entities(tracks, detections)

    assert len(result.matches) == 1
    assert len(result.unmatched_tracks) == 1


def test_empty_tracks():
    result = associate_entities(
        [],
        [observation(1, 100, 100)],
    )

    assert not result.matches
    assert result.unmatched_detections == (0,)


def test_empty_detections():
    result = associate_entities(
        [observation(1, 100, 100)],
        [],
    )

    assert not result.matches
    assert result.unmatched_tracks == (0,)


def test_empty_inputs():
    result = associate_entities([], [])

    assert not result.matches
    assert not result.unmatched_tracks
    assert not result.unmatched_detections


def test_deterministic_tie():
    tracks = [
        observation(1, 100, 100),
        observation(2, 100, 100),
    ]

    detections = [
        observation(1, 100, 100),
        observation(2, 100, 100),
    ]

    result = associate_entities(tracks, detections)

    assert [(m.track_index, m.detection_index) for m in result.matches] == [
        (0, 0),
        (1, 1),
    ]


@pytest.mark.parametrize(
    "config",
    [
        {"distance_weight": -1.0},
        {"iou_weight": 0.9},
        {"max_distance": 0.0},
        {"max_size_ratio": 0.5},
        {"max_cost": -1.0},
        {"max_cost": float("nan")},
    ],
)
def test_invalid_configuration(config):
    with pytest.raises(ValueError):
        AssociationConfig(**config)


@pytest.mark.parametrize("scale", [1, 2, 3, 4, 5])
def test_scale_invariance(scale):
    previous = observation(
        1,
        100 * scale,
        100 * scale,
        30 * scale,
        30 * scale,
    )

    current = observation(
        2,
        105 * scale,
        103 * scale,
        30 * scale,
        30 * scale,
    )

    baseline = association_cost(
        observation(1, 100, 100),
        observation(2, 105, 103),
    )

    assert association_cost(previous, current) == pytest.approx(baseline)
