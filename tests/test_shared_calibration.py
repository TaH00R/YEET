from random import Random

import pytest

from yeet.physics import (
    Projectile,
    TrajectoryObservation,
    fit_fixed_gravity,
    fit_projectile,
    fit_shared_gravity,
)
from yeet.world.geometry import Point


def observe(
    projectile,
    duration=2,
    count=60,
    noise=0,
    seed=42,
    offset=0,
):
    rng = Random(seed)

    observations = []

    for index in range(count):
        time = duration * index / (count - 1)
        point = projectile.position_at(time)

        observations.append(
            TrajectoryObservation(
                offset + time,
                Point(
                    point.x + rng.gauss(0, noise),
                    point.y + rng.gauss(0, noise),
                ),
            )
        )

    return observations


@pytest.fixture
def projectile():
    return Projectile(
        Point(10, 20),
        Point(100, 150),
        230,
    )


@pytest.fixture
def flights():
    return [
        observe(
            Projectile(
                Point(index * 10, index * 20),
                Point(100 + index * 30, 150 + index * 20),
                230,
            ),
            duration=0.5 + index * 0.5,
        )
        for index in range(5)
    ]


def test_fixed_gravity(projectile):
    result = fit_fixed_gravity(
        observe(projectile),
        230,
    )

    assert result.gravity == 230
    assert result.rmse < 1e-9

    assert result.projectile.origin.as_tuple() == (pytest.approx((10, 20)))

    assert result.projectile.velocity.as_tuple() == (pytest.approx((100, 150)))


def test_fixed_gravity_two_samples(projectile):
    result = fit_fixed_gravity(
        observe(projectile, count=2),
        230,
    )

    assert result.rmse < 1e-9

    assert result.projectile.velocity.as_tuple() == (pytest.approx((100, 150)))


def test_fixed_gravity_short_flight(projectile):
    result = fit_fixed_gravity(
        observe(
            projectile,
            duration=0.1,
            count=20,
        ),
        230,
    )

    assert result.rmse < 1e-9


def test_fixed_gravity_timestamp_offset(projectile):
    result = fit_fixed_gravity(
        observe(projectile, offset=1000),
        230,
    )

    assert result.reference_time == 1000
    assert result.rmse < 1e-8


def test_shared_gravity(flights):
    result = fit_shared_gravity(flights)

    assert result.gravity == pytest.approx(230)
    assert result.rmse < 1e-9
    assert result.maximum_error < 1e-9


def test_shared_flight_count(flights):
    result = fit_shared_gravity(flights)

    assert len(result.flights) == 5
    assert result.observations == 300


def test_shared_weights(flights):
    result = fit_shared_gravity(flights)

    assert sum(result.weights) == pytest.approx(1)
    assert all(weight > 0 for weight in result.weights)


def test_longer_flight_weight(projectile):
    flights = [
        observe(projectile, duration=0.5),
        observe(projectile, duration=2),
    ]

    result = fit_shared_gravity(flights)

    assert (result.weights[1] / result.weights[0]) == pytest.approx(256)


def test_single_flight_equivalence(projectile):
    observations = observe(
        projectile,
        noise=0.5,
    )

    independent = fit_projectile(observations)
    shared = fit_shared_gravity([observations])

    assert shared.gravity == pytest.approx(independent.gravity)

    assert shared.rmse == pytest.approx(independent.rmse)


def test_shared_gravity_noisy():
    flights = [
        observe(
            Projectile(
                Point(0, 0),
                Point(100 + index * 10, 200),
                230,
            ),
            duration=1 + index * 0.2,
            noise=0.5,
            seed=index,
        )
        for index in range(10)
    ]

    result = fit_shared_gravity(flights)

    assert result.gravity == pytest.approx(
        230,
        abs=1,
    )

    assert result.rmse < 1


def test_shared_unsorted(flights):
    for flight in flights:
        Random(42).shuffle(flight)

    result = fit_shared_gravity(flights)

    assert result.gravity == pytest.approx(230)


def test_shared_prediction(flights):
    result = fit_shared_gravity(flights)

    for flight, calibration in zip(
        flights,
        result.flights,
        strict=True,
    ):
        for observation in flight:
            predicted = calibration.position_at(observation.time)

            assert predicted.as_tuple() == pytest.approx(
                observation.position.as_tuple(),
                abs=1e-8,
            )


def test_fixed_wrong_gravity(projectile):
    observations = observe(projectile)

    correct = fit_fixed_gravity(observations, 230)
    wrong = fit_fixed_gravity(observations, 100)

    assert wrong.rmse > correct.rmse


def test_empty_flights():
    with pytest.raises(ValueError):
        fit_shared_gravity([])


def test_insufficient_observations(projectile):
    with pytest.raises(ValueError):
        fit_shared_gravity([observe(projectile, count=2)])


def test_fixed_insufficient_observations():
    with pytest.raises(ValueError):
        fit_fixed_gravity([], 230)


def test_duplicate_timestamps():
    observations = [
        TrajectoryObservation(0, Point(0, 0)),
        TrajectoryObservation(0, Point(1, 1)),
        TrajectoryObservation(0, Point(2, 2)),
    ]

    with pytest.raises(ValueError):
        fit_shared_gravity([observations])


def test_negative_estimated_gravity():
    observations = [
        TrajectoryObservation(
            float(time),
            Point(time, time**2),
        )
        for time in range(10)
    ]

    with pytest.raises(ValueError):
        fit_shared_gravity([observations])


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_fixed_gravity(projectile, gravity):
    with pytest.raises(ValueError):
        fit_fixed_gravity(
            observe(projectile),
            gravity,
        )
