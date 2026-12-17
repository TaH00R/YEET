from math import isinf
from random import Random

import pytest

from yeet.vision.kalman import (
    KalmanConfig,
    KalmanFilter,
)
from yeet.vision.motion_association import (
    MotionAssociationConfig,
    MotionCandidate,
    associate_motion,
    chi_squared_threshold,
    motion_association_cost,
    squared_mahalanobis,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox, Point


def observation(
    entity_id=1,
    x=100,
    y=100,
    size=30,
):
    bbox = BoundingBox(x, y, size, size)

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=0.95,
    )


def candidate(
    x=100,
    y=100,
    variance=25.0,
    vx=0.0,
    vy=0.0,
    size=30,
):
    detection = observation(
        x=x,
        y=y,
        size=size,
    )

    kf = KalmanFilter(
        KalmanConfig(
            initial_position_variance=variance,
        )
    )

    state = kf.initialize(
        detection.center,
        Point(vx, vy),
    )

    return MotionCandidate(
        detection,
        state,
    )


@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.90, 4.605170),
        (0.95, 5.991465),
        (0.975, 7.377759),
        (0.99, 9.210340),
        (0.999, 13.815511),
    ],
)
def test_chi_squared_threshold(
    probability,
    expected,
):
    assert chi_squared_threshold(probability) == pytest.approx(
        expected,
        abs=1e-6,
    )


@pytest.mark.parametrize(
    "probability",
    [
        -1.0,
        0.0,
        1.0,
        2.0,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_probability(probability):
    with pytest.raises(ValueError):
        chi_squared_threshold(probability)


def test_mahalanobis_zero():
    track = candidate()

    distance = squared_mahalanobis(
        track.prediction,
        track.observation,
        25.0,
    )

    assert distance == 0.0


def test_mahalanobis_known_value():
    track = candidate(variance=25.0)

    detection = observation(
        x=110,
        y=110,
    )

    distance = squared_mahalanobis(
        track.prediction,
        detection,
        25.0,
    )

    assert distance == pytest.approx(4.0)


@pytest.mark.parametrize("offset", range(1, 21))
def test_distance_monotonicity(offset):
    track = candidate()

    near = observation(x=100 + offset)
    far = observation(x=101 + offset)

    assert squared_mahalanobis(
        track.prediction,
        near,
        25.0,
    ) < squared_mahalanobis(
        track.prediction,
        far,
        25.0,
    )


def test_uncertainty_reduces_distance():
    certain = candidate(variance=1.0)
    uncertain = candidate(variance=100.0)

    detection = observation(x=120)

    assert squared_mahalanobis(
        uncertain.prediction,
        detection,
        25.0,
    ) < squared_mahalanobis(
        certain.prediction,
        detection,
        25.0,
    )


def test_statistical_gate_rejection():
    track = candidate(variance=1.0)
    detection = observation(x=150)

    assert isinf(
        motion_association_cost(
            track,
            detection,
        )
    )


def test_statistical_gate_acceptance():
    track = candidate(variance=100.0)
    detection = observation(x=120)

    assert not isinf(
        motion_association_cost(
            track,
            detection,
        )
    )


def test_uncertainty_penalty():
    certain = candidate(variance=1.0)
    uncertain = candidate(variance=100.0)

    detection = observation()

    assert motion_association_cost(
        certain,
        detection,
    ) < motion_association_cost(
        uncertain,
        detection,
    )


def test_size_gate():
    track = candidate()
    detection = observation(size=100)

    assert isinf(
        motion_association_cost(
            track,
            detection,
        )
    )


def test_size_penalty():
    track = candidate()

    same = observation()

    larger = observation(
        x=95,
        y=95,
        size=40,
    )

    assert motion_association_cost(
        track,
        same,
    ) < motion_association_cost(
        track,
        larger,
    )


def test_prediction_used_instead_of_last_position():
    previous = observation()

    kf = KalmanFilter()

    state = kf.initialize(
        previous.center,
        Point(50.0, 0.0),
    )

    predicted = kf.predict(state)

    track = MotionCandidate(
        previous,
        predicted,
    )

    detection = observation(x=150)

    assert (
        squared_mahalanobis(
            predicted,
            detection,
            25.0,
        )
        == 0.0
    )

    result = associate_motion(
        [track],
        [detection],
    )

    assert len(result.matches) == 1


def test_reordered_detections():
    tracks = [
        candidate(x=100),
        candidate(x=200),
        candidate(x=300),
    ]

    detections = [
        observation(x=302),
        observation(x=101),
        observation(x=198),
    ]

    result = associate_motion(
        tracks,
        detections,
    )

    assert [(m.track_index, m.detection_index) for m in result.matches] == [
        (0, 1),
        (1, 2),
        (2, 0),
    ]


def test_missing_detection():
    tracks = [
        candidate(x=100),
        candidate(x=200),
    ]

    result = associate_motion(
        tracks,
        [observation(x=102)],
    )

    assert len(result.matches) == 1
    assert result.unmatched_tracks == (1,)


def test_new_detection():
    result = associate_motion(
        [candidate()],
        [
            observation(x=102),
            observation(x=500),
        ],
    )

    assert len(result.matches) == 1
    assert result.unmatched_detections == (1,)


def test_one_to_one():
    result = associate_motion(
        [
            candidate(x=100),
            candidate(x=102),
        ],
        [observation(x=101)],
    )

    assert len(result.matches) == 1
    assert len(result.unmatched_tracks) == 1


def test_deterministic_ties():
    result = associate_motion(
        [candidate(), candidate()],
        [observation(), observation()],
    )

    assert [(m.track_index, m.detection_index) for m in result.matches] == [
        (0, 0),
        (1, 1),
    ]


def test_empty_inputs():
    result = associate_motion([], [])

    assert not result.matches
    assert not result.unmatched_tracks
    assert not result.unmatched_detections


def test_empty_tracks():
    result = associate_motion(
        [],
        [observation()],
    )

    assert result.unmatched_detections == (0,)


def test_empty_detections():
    result = associate_motion(
        [candidate()],
        [],
    )

    assert result.unmatched_tracks == (0,)


@pytest.mark.parametrize(
    "probability",
    [0.90, 0.95, 0.99],
)
def test_empirical_gate_coverage(probability):
    rng = Random(42)

    threshold = chi_squared_threshold(probability)

    accepted = 0
    samples = 20000

    for _ in range(samples):
        x = rng.gauss(0.0, 1.0)
        y = rng.gauss(0.0, 1.0)

        distance = x * x + y * y

        accepted += distance <= threshold

    assert accepted / samples == pytest.approx(
        probability,
        abs=0.015,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gate_probability": 0.0},
        {"gate_probability": 1.0},
        {"gate_probability": float("nan")},
        {"measurement_variance": 0.0},
        {"measurement_variance": -1.0},
        {"measurement_variance": float("inf")},
        {"size_weight": -1.0},
        {"size_weight": float("nan")},
        {"max_size_ratio": 0.5},
        {"max_size_ratio": float("inf")},
        {"assignment": "invalid"},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MotionAssociationConfig(**kwargs)


@pytest.mark.parametrize(
    "strategy",
    ["greedy", "optimal"],
)
def test_assignment_strategies(strategy):
    tracks = [
        candidate(x=100),
        candidate(x=200),
        candidate(x=300),
    ]

    detections = [
        observation(x=301),
        observation(x=102),
        observation(x=199),
    ]

    result = associate_motion(
        tracks,
        detections,
        MotionAssociationConfig(
            assignment=strategy,
        ),
    )

    assert [(m.track_index, m.detection_index) for m in result.matches] == [
        (0, 1),
        (1, 2),
        (2, 0),
    ]


def test_optimal_rejects_invalid_matches():
    result = associate_motion(
        [candidate()],
        [observation(x=1000)],
        MotionAssociationConfig(
            assignment="optimal",
        ),
    )

    assert not result.matches
    assert result.unmatched_tracks == (0,)
    assert result.unmatched_detections == (0,)


def test_optimal_empty_tracks():
    result = associate_motion(
        [],
        [observation()],
        MotionAssociationConfig(
            assignment="optimal",
        ),
    )

    assert result.unmatched_detections == (0,)


def test_optimal_empty_detections():
    result = associate_motion(
        [candidate()],
        [],
        MotionAssociationConfig(
            assignment="optimal",
        ),
    )

    assert result.unmatched_tracks == (0,)


def test_optimal_empty_inputs():
    result = associate_motion(
        [],
        [],
        MotionAssociationConfig(
            assignment="optimal",
        ),
    )

    assert not result.matches
    assert not result.unmatched_tracks
    assert not result.unmatched_detections


def test_optimal_deterministic_ties():
    config = MotionAssociationConfig(
        assignment="optimal",
    )

    tracks = [
        candidate(),
        candidate(),
        candidate(),
    ]

    detections = [
        observation(),
        observation(),
        observation(),
    ]

    first = associate_motion(
        tracks,
        detections,
        config,
    )

    for _ in range(20):
        assert (
            associate_motion(
                tracks,
                detections,
                config,
            )
            == first
        )


@pytest.mark.parametrize("seed", range(20))
def test_optimal_assignment_dominates_greedy(seed):
    rng = Random(seed)

    tracks = [
        candidate(
            x=rng.randint(100, 200),
            y=rng.randint(100, 200),
            variance=100.0,
        )
        for _ in range(10)
    ]

    detections = [
        observation(
            entity_id=i + 1,
            x=rng.randint(100, 200),
            y=rng.randint(100, 200),
        )
        for i in range(10)
    ]

    greedy = associate_motion(
        tracks,
        detections,
        MotionAssociationConfig(
            assignment="greedy",
        ),
    )

    optimal = associate_motion(
        tracks,
        detections,
        MotionAssociationConfig(
            assignment="optimal",
        ),
    )

    assert len(optimal.matches) >= len(greedy.matches)

    if len(optimal.matches) == len(greedy.matches):
        greedy_cost = sum(match.cost for match in greedy.matches)

        optimal_cost = sum(match.cost for match in optimal.matches)

        assert optimal_cost <= greedy_cost + 1e-8


@pytest.mark.parametrize(
    "strategy",
    ["greedy", "optimal"],
)
def test_assignment_one_to_one_constraint(strategy):
    tracks = [candidate(x=100 + i * 5) for i in range(10)]

    detections = [
        observation(
            entity_id=i + 1,
            x=102 + i * 5,
        )
        for i in range(8)
    ]

    result = associate_motion(
        tracks,
        detections,
        MotionAssociationConfig(
            assignment=strategy,
        ),
    )

    track_indices = [match.track_index for match in result.matches]

    detection_indices = [match.detection_index for match in result.matches]

    assert len(track_indices) == len(set(track_indices))

    assert len(detection_indices) == len(set(detection_indices))

    assert len(result.matches) + len(result.unmatched_tracks) == len(tracks)

    assert len(result.matches) + len(result.unmatched_detections) == len(detections)


@pytest.mark.parametrize(
    "strategy",
    ["greedy", "optimal"],
)
def test_assignment_respects_size_gate(strategy):
    result = associate_motion(
        [candidate(size=30)],
        [observation(size=100)],
        MotionAssociationConfig(
            assignment=strategy,
        ),
    )

    assert not result.matches
    assert result.unmatched_tracks == (0,)
    assert result.unmatched_detections == (0,)
