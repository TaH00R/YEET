import pytest

from yeet.vision.tracking import (
    EntityTracker,
    TrackingConfig,
    TrackState,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox


def observation(
    entity_id=1,
    x=100,
    y=100,
    score=0.95,
):
    bbox = BoundingBox(x, y, 30, 30)

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=score,
    )


def confirmed_tracker(config=None):
    tracker = EntityTracker(config or TrackingConfig())

    for _ in range(tracker.config.min_hits):
        tracker.update([observation()])

    return tracker


def test_initial_state():
    tracker = EntityTracker()

    assert tracker.frame == 0
    assert tracker.tracks == ()


def test_first_detection():
    tracker = EntityTracker()
    result = tracker.update([observation()])

    assert result.created == (1,)
    assert len(result.tracks) == 1
    assert result.tracks[0].state == TrackState.TENTATIVE


@pytest.mark.parametrize("min_hits", range(1, 11))
def test_confirmation_threshold(min_hits):
    tracker = EntityTracker(TrackingConfig(min_hits=min_hits))

    for i in range(min_hits):
        track = tracker.update([observation()]).tracks[0]

        expected = TrackState.CONFIRMED if i + 1 >= min_hits else TrackState.TENTATIVE

        assert track.state == expected


def test_persistent_identity():
    tracker = EntityTracker()

    first = tracker.update([observation(entity_id=100)]).tracks[0]

    second = tracker.update([observation(entity_id=999)]).tracks[0]

    assert first.id == second.id
    assert second.observation.id == 999


def test_occlusion():
    tracker = confirmed_tracker()
    result = tracker.update([])

    assert len(result.occluded) == 1
    assert result.occluded[0].misses == 1
    assert not result.visible


@pytest.mark.parametrize("misses", range(1, 6))
def test_occlusion_recovery(misses):
    tracker = confirmed_tracker()
    original_id = tracker.tracks[0].id

    for _ in range(misses):
        tracker.update([])

    result = tracker.update([observation(x=102)])

    assert result.recovered == (original_id,)
    assert result.tracks[0].id == original_id
    assert result.tracks[0].misses == 0
    assert result.tracks[0].state == TrackState.CONFIRMED


@pytest.mark.parametrize("max_misses", range(11))
def test_loss_threshold(max_misses):
    tracker = confirmed_tracker(
        TrackingConfig(
            max_misses=max_misses,
            tentative_max_misses=0,
        )
    )

    for _ in range(max_misses):
        result = tracker.update([])
        assert len(result.tracks) == 1

    result = tracker.update([])

    assert not result.tracks
    assert len(result.lost) == 1
    assert result.lost[0].state == TrackState.LOST


def test_tentative_expiry():
    tracker = EntityTracker()

    tracker.update([observation()])
    tracker.update([])
    result = tracker.update([])

    assert not result.tracks
    assert len(result.lost) == 1


def test_confirmation_requires_consecutive_hits():
    tracker = EntityTracker(TrackingConfig(min_hits=3))

    tracker.update([observation()])
    tracker.update([observation()])
    tracker.update([])

    result = tracker.update([observation()])

    assert result.tracks[0].state == TrackState.TENTATIVE
    assert result.tracks[0].consecutive_hits == 1


@pytest.mark.parametrize(
    "decay",
    [
        0.0,
        0.25,
        0.5,
        0.75,
        0.85,
        1.0,
    ],
)
def test_confidence_decay(decay):
    tracker = confirmed_tracker(TrackingConfig(confidence_decay=decay))

    initial = tracker.tracks[0].confidence

    for i in range(1, 6):
        track = tracker.update([]).tracks[0]

        assert track.confidence == pytest.approx(initial * decay**i)


@pytest.mark.parametrize(
    "alpha",
    [
        0.0,
        0.1,
        0.35,
        0.5,
        0.9,
        1.0,
    ],
)
def test_confidence_smoothing(alpha):
    tracker = EntityTracker(TrackingConfig(confidence_alpha=alpha))

    tracker.update([observation(score=0.8)])

    track = tracker.update([observation(score=0.4)]).tracks[0]

    assert track.confidence == pytest.approx(0.8 * (1.0 - alpha) + 0.4 * alpha)


def test_reordered_detections():
    tracker = EntityTracker()

    tracker.update(
        [
            observation(1, x=100),
            observation(2, x=200),
            observation(3, x=300),
        ]
    )

    result = tracker.update(
        [
            observation(9, x=302),
            observation(8, x=102),
            observation(7, x=202),
        ]
    )

    assert [(t.id, t.observation.id) for t in result.tracks] == [(1, 8), (2, 7), (3, 9)]


def test_new_track():
    tracker = confirmed_tracker()

    result = tracker.update(
        [
            observation(),
            observation(2, x=500),
        ]
    )

    assert result.created == (2,)
    assert len(result.tracks) == 2


def test_lost_identity_not_reused():
    tracker = confirmed_tracker()

    for _ in range(6):
        tracker.update([])

    result = tracker.update([observation()])

    assert result.created == (2,)


def test_age_and_hits():
    tracker = confirmed_tracker()

    tracker.update([])
    result = tracker.update([observation()])

    track = result.tracks[0]

    assert track.age == 4
    assert track.hits == 3
    assert track.first_frame == 1
    assert track.last_seen_frame == 4


def test_historical_snapshot():
    tracker = EntityTracker()

    first = tracker.update([observation()])
    tracker.update([observation()])

    assert first.tracks[0].age == 1
    assert first.tracks[0].state == TrackState.TENTATIVE


def test_empty_updates():
    tracker = EntityTracker()

    for i in range(1, 11):
        result = tracker.update([])

        assert result.frame == i
        assert not result.tracks


def test_reset():
    tracker = confirmed_tracker()
    tracker.reset()

    assert tracker.frame == 0
    assert not tracker.tracks

    result = tracker.update([observation()])

    assert result.created == (1,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_hits": 0},
        {"min_hits": 1.5},
        {"max_misses": -1},
        {"tentative_max_misses": -1},
        {"tentative_max_misses": 6},
        {"confidence_alpha": -0.1},
        {"confidence_alpha": 1.1},
        {"confidence_decay": -0.1},
        {"confidence_decay": 1.1},
        {"confidence_decay": float("nan")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        TrackingConfig(**kwargs)
