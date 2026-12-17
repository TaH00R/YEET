from random import Random

import pytest

from yeet.vision.kalman import KalmanConfig
from yeet.vision.motion_association import (
    MotionAssociationConfig,
)
from yeet.vision.motion_tracking import (
    MotionEntityTracker,
    MotionTrackingConfig,
)
from yeet.vision.tracking import (
    TrackingConfig,
    TrackState,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import BoundingBox, Point


def observation(
    entity_id=1,
    x=100,
    y=100,
    score=0.95,
):
    bbox = BoundingBox(
        round(x),
        round(y),
        30,
        30,
    )

    return EntityObservation(
        id=entity_id,
        center=bbox.center,
        bbox=bbox,
        score=score,
    )


def confirmed_tracker(config=None):
    tracker = MotionEntityTracker(config or MotionTrackingConfig())

    for _ in range(tracker.config.tracking.min_hits):
        tracker.update([observation()])

    return tracker


def moving_tracker(vx=5.0, vy=-2.0):
    tracker = MotionEntityTracker(
        MotionTrackingConfig(
            kalman=KalmanConfig(
                measurement_variance=1.0,
                acceleration_variance=0.01,
            ),
        )
    )

    for i in range(50):
        tracker.update(
            [
                observation(
                    x=100 + vx * i,
                    y=300 + vy * i,
                )
            ]
        )

    return tracker


def test_initial_state():
    tracker = MotionEntityTracker()

    assert tracker.frame == 0
    assert not tracker.tracks


def test_first_detection():
    tracker = MotionEntityTracker()

    detection = observation()

    result = tracker.update([detection])

    assert result.created == (1,)
    assert len(result.tracks) == 1

    track = result.tracks[0]

    assert track.position == detection.center
    assert track.velocity == Point(0.0, 0.0)
    assert track.track.state == TrackState.TENTATIVE


def test_confirmation():
    tracker = confirmed_tracker()

    assert len(tracker.tracks) == 1

    assert tracker.tracks[0].track.state == TrackState.CONFIRMED


def test_persistent_identity():
    tracker = MotionEntityTracker()

    first = tracker.update([observation(entity_id=100)])

    second = tracker.update([observation(entity_id=999, x=102)])

    assert first.tracks[0].id == second.tracks[0].id

    assert second.tracks[0].track.observation.id == 999


@pytest.mark.parametrize(
    "vx,vy",
    [
        (0.0, 0.0),
        (1.0, 2.0),
        (5.0, -2.0),
        (-5.0, 3.0),
        (10.0, -5.0),
    ],
)
def test_velocity_estimation(vx, vy):
    tracker = moving_tracker(vx, vy)

    track = tracker.tracks[0]

    assert track.velocity.x == pytest.approx(
        vx,
        abs=0.1,
    )

    assert track.velocity.y == pytest.approx(
        vy,
        abs=0.1,
    )


def test_prediction_during_occlusion():
    tracker = moving_tracker()

    before = tracker.tracks[0]

    result = tracker.update([])
    after = result.tracks[0]

    assert after.id == before.id
    assert after.track.state == TrackState.OCCLUDED

    assert after.position.x == pytest.approx(before.position.x + before.velocity.x)

    assert after.position.y == pytest.approx(before.position.y + before.velocity.y)

    assert after.uncertainty > before.uncertainty


@pytest.mark.parametrize("missing", range(1, 6))
def test_moving_occlusion_recovery(missing):
    tracker = moving_tracker()

    original = tracker.tracks[0]

    for _ in range(missing):
        result = tracker.update([])

        assert len(result.tracks) == 1
        assert result.tracks[0].id == original.id

    frame = 50 + missing

    detection = observation(
        entity_id=999,
        x=100 + 5 * frame,
        y=300 - 2 * frame,
    )

    result = tracker.update([detection])

    assert result.recovered == (original.id,)
    assert result.tracks[0].id == original.id
    assert result.tracks[0].visible


def test_expired_track_removes_motion_state():
    tracker = confirmed_tracker()

    original_id = tracker.tracks[0].id

    for _ in range(6):
        result = tracker.update([])

    assert not result.tracks
    assert len(result.lost) == 1
    assert result.lost[0].id == original_id
    assert not tracker._engine.motion_states


def test_uncertainty_expiration():
    tracker = confirmed_tracker(
        MotionTrackingConfig(
            tracking=TrackingConfig(
                max_misses=100,
            ),
            max_position_uncertainty=20.0,
        )
    )

    for _ in range(100):
        result = tracker.update([])

        if result.lost:
            break

    assert not result.tracks
    assert len(result.lost) == 1
    assert result.frame < 102


def test_reordered_detections():
    tracker = MotionEntityTracker()

    tracker.update(
        [
            observation(1, x=100),
            observation(2, x=200),
            observation(3, x=300),
        ]
    )

    result = tracker.update(
        [
            observation(3, x=302),
            observation(1, x=102),
            observation(2, x=198),
        ]
    )

    assert [(track.id, track.track.observation.id) for track in result.tracks] == [
        (1, 1),
        (2, 2),
        (3, 3),
    ]


def test_independent_motion_states():
    tracker = MotionEntityTracker(
        MotionTrackingConfig(
            kalman=KalmanConfig(
                measurement_variance=1.0,
                acceleration_variance=0.01,
            ),
        )
    )

    for i in range(50):
        tracker.update(
            [
                observation(
                    1,
                    x=100 + 5 * i,
                    y=100,
                ),
                observation(
                    2,
                    x=700 - 5 * i,
                    y=300,
                ),
            ]
        )

    first, second = tracker.tracks

    assert first.velocity.x == pytest.approx(
        5.0,
        abs=0.1,
    )

    assert second.velocity.x == pytest.approx(
        -5.0,
        abs=0.1,
    )


def test_measurement_and_estimate_are_separate():
    tracker = confirmed_tracker()

    detection = observation(x=110)

    result = tracker.update([detection])
    track = result.tracks[0]

    assert track.track.observation == detection

    assert track.position.x != detection.center.x


def test_new_detection():
    tracker = confirmed_tracker()

    result = tracker.update(
        [
            observation(),
            observation(2, x=500),
        ]
    )

    assert result.created == (2,)
    assert len(result.tracks) == 2


def test_rejected_detection_creates_separate_track():
    tracker = confirmed_tracker()

    result = tracker.update([observation(2, x=1000)])

    assert result.created == (2,)
    assert len(result.occluded) == 1
    assert result.occluded[0].id == 1


def test_historical_snapshot():
    tracker = MotionEntityTracker()

    first = tracker.update([observation(x=100)])

    original_position = first.tracks[0].position

    tracker.update([observation(x=110)])

    assert first.tracks[0].position == original_position
    assert first.tracks[0].track.age == 1


def test_variable_timestep():
    tracker = moving_tracker()

    before = tracker.tracks[0]

    result = tracker.update(
        [],
        dt=0.5,
    )

    after = result.tracks[0]

    assert after.position.x == pytest.approx(
        before.position.x + before.velocity.x * 0.5
    )

    assert after.position.y == pytest.approx(
        before.position.y + before.velocity.y * 0.5
    )


def test_shared_measurement_variance():
    tracker = MotionEntityTracker(
        MotionTrackingConfig(
            kalman=KalmanConfig(
                measurement_variance=100.0,
            ),
            association=MotionAssociationConfig(
                measurement_variance=25.0,
            ),
        )
    )

    assert tracker._engine.association_config.measurement_variance == 100.0


def test_noise_reduction():
    rng = Random(42)

    tracker = MotionEntityTracker(
        MotionTrackingConfig(
            kalman=KalmanConfig(
                measurement_variance=25.0,
                acceleration_variance=0.01,
            ),
        )
    )

    truth = Point(515.0, 315.0)

    raw_error = 0.0
    filtered_error = 0.0

    for i in range(500):
        detection = observation(
            x=500 + rng.randint(-5, 5),
            y=300 + rng.randint(-5, 5),
        )

        result = tracker.update([detection])

        assert len(result.visible) == 1

        if i < 20:
            continue

        track = result.visible[0]

        raw_error += detection.center.distance_to(truth) ** 2

        filtered_error += track.position.distance_to(truth) ** 2

    assert filtered_error < raw_error


@pytest.mark.parametrize(
    "dt",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_timestep(dt):
    tracker = MotionEntityTracker()

    with pytest.raises(ValueError):
        tracker.update([], dt=dt)

    assert tracker.frame == 0


@pytest.mark.parametrize(
    "limit",
    [0.0, -1.0, float("inf"), float("nan")],
)
def test_invalid_uncertainty_limit(limit):
    with pytest.raises(ValueError):
        MotionTrackingConfig(max_position_uncertainty=limit)


def test_empty_updates():
    tracker = MotionEntityTracker()

    for i in range(1, 11):
        result = tracker.update([])

        assert result.frame == i
        assert not result.tracks


def test_reset():
    tracker = moving_tracker()

    tracker.reset()

    assert tracker.frame == 0
    assert not tracker.tracks
    assert not tracker._engine.motion_states

    result = tracker.update([observation()])

    assert result.created == (1,)
