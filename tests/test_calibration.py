from random import Random

import pytest

from yeet.physics import (
    Projectile,
    TrajectoryObservation,
    fit_projectile,
)
from yeet.world.geometry import Point


@pytest.fixture
def projectile():
    return Projectile(
        Point(10, 20),
        Point(30, 40),
        9.81,
    )


def observe(
    projectile,
    count=50,
    duration=3,
    noise=0,
    offset=0,
    seed=42,
):
    rng = Random(seed)
    observations = []

    for index in range(count):
        time = duration * index / (count - 1)
        position = projectile.position_at(time)

        observations.append(
            TrajectoryObservation(
                time + offset,
                Point(
                    position.x + rng.gauss(0, noise),
                    position.y + rng.gauss(0, noise),
                ),
            )
        )

    return observations


def test_exact_recovery(projectile):
    result = fit_projectile(observe(projectile))

    assert result.gravity == pytest.approx(9.81)
    assert result.projectile.origin.as_tuple() == (pytest.approx((10, 20)))
    assert result.projectile.velocity.as_tuple() == (pytest.approx((30, 40)))
    assert result.rmse < 1e-10
    assert result.maximum_error < 1e-10
    assert result.r_squared == pytest.approx(1)


def test_launch_speed(projectile):
    result = fit_projectile(observe(projectile))

    assert result.launch_speed == pytest.approx(50)


def test_observation_count(projectile):
    result = fit_projectile(observe(projectile, count=100))

    assert result.observations == 100
    assert result.duration == pytest.approx(3)


@pytest.mark.parametrize("count", [3, 5, 10, 100, 1000])
def test_sample_counts(projectile, count):
    result = fit_projectile(observe(projectile, count=count))

    assert result.gravity == pytest.approx(9.81)
    assert result.rmse < 1e-9


@pytest.mark.parametrize("duration", [0.1, 1, 5, 10])
def test_different_durations(projectile, duration):
    result = fit_projectile(observe(projectile, duration=duration))

    assert result.gravity == pytest.approx(
        9.81,
        abs=1e-8,
    )


def test_unsorted_observations(projectile):
    observations = observe(projectile)

    Random(42).shuffle(observations)

    result = fit_projectile(observations)

    assert result.gravity == pytest.approx(9.81)


def test_nonzero_reference_time(projectile):
    result = fit_projectile(observe(projectile, offset=1000))

    assert result.reference_time == 1000
    assert result.gravity == pytest.approx(9.81)

    assert result.position_at(1002).as_tuple() == (
        pytest.approx(projectile.position_at(2).as_tuple())
    )


def test_large_timestamps(projectile):
    result = fit_projectile(observe(projectile, offset=1e9))

    assert result.gravity == pytest.approx(
        9.81,
        abs=1e-4,
    )


def test_irregular_sampling(projectile):
    rng = Random(42)

    times = sorted(rng.uniform(0, 5) for _ in range(100))

    observations = [
        TrajectoryObservation(
            time,
            projectile.position_at(time),
        )
        for time in times
    ]

    result = fit_projectile(observations)

    assert result.gravity == pytest.approx(9.81)

    expected = projectile.velocity_at(times[0])

    assert result.projectile.velocity.as_tuple() == (pytest.approx(expected.as_tuple()))


def test_missing_frames(projectile):
    observations = observe(projectile, count=100)

    result = fit_projectile(observations[::5])

    assert result.gravity == pytest.approx(9.81)
    assert result.observations == 20


def test_duplicate_timestamps(projectile):
    observations = observe(projectile)

    result = fit_projectile(observations + observations)

    assert result.gravity == pytest.approx(9.81)
    assert result.observations == 100


@pytest.mark.parametrize("seed", range(10))
def test_noisy_observations(projectile, seed):
    result = fit_projectile(
        observe(
            projectile,
            count=200,
            duration=5,
            noise=0.2,
            seed=seed,
        )
    )

    assert result.gravity == pytest.approx(
        9.81,
        abs=0.1,
    )
    assert result.projectile.velocity.as_tuple() == (pytest.approx((30, 40), abs=0.3))
    assert 0 < result.rmse < 0.5
    assert result.r_squared > 0.99


def test_unseen_prediction(projectile):
    result = fit_projectile(observe(projectile, duration=2))

    expected = projectile.position_at(4)
    predicted = result.position_at(4)

    assert predicted.as_tuple() == pytest.approx(
        expected.as_tuple(),
        abs=1e-8,
    )


def test_noisy_unseen_prediction(projectile):
    result = fit_projectile(
        observe(
            projectile,
            count=200,
            duration=3,
            noise=0.1,
        )
    )

    expected = projectile.position_at(4)
    predicted = result.position_at(4)

    assert predicted.as_tuple() == pytest.approx(
        expected.as_tuple(),
        abs=1,
    )


@pytest.mark.parametrize("seed", range(10))
def test_randomized_recovery(seed):
    rng = Random(seed)

    projectile = Projectile(
        Point(
            rng.uniform(-100, 100),
            rng.uniform(-100, 100),
        ),
        Point(
            rng.uniform(-50, 50),
            rng.uniform(-50, 50),
        ),
        rng.uniform(1, 100),
    )

    result = fit_projectile(
        observe(
            projectile,
            count=100,
            duration=4,
        )
    )

    assert result.gravity == pytest.approx(
        projectile.gravity,
    )

    assert result.projectile.velocity.as_tuple() == (
        pytest.approx(projectile.velocity.as_tuple())
    )

    assert result.rmse < 1e-9


@pytest.mark.parametrize("count", [0, 1, 2])
def test_insufficient_observations(projectile, count):
    observations = observe(projectile)[:count]

    with pytest.raises(ValueError):
        fit_projectile(observations)


def test_identical_timestamps():
    observations = [TrajectoryObservation(0, Point(index, index)) for index in range(5)]

    with pytest.raises(ValueError):
        fit_projectile(observations)


def test_insufficient_distinct_timestamps():
    observations = [
        TrajectoryObservation(0, Point(0, 0)),
        TrajectoryObservation(1, Point(1, 1)),
        TrajectoryObservation(1, Point(1, 1)),
    ]

    with pytest.raises(ValueError):
        fit_projectile(observations)


def test_degenerate_quadratic():
    observations = [
        TrajectoryObservation(0, Point(0, 0)),
        TrajectoryObservation(1e-12, Point(1e-12, 0)),
        TrajectoryObservation(1, Point(1, -1)),
    ]

    with pytest.raises(ValueError):
        fit_projectile(observations)


def test_invalid_gravity():
    observations = [
        TrajectoryObservation(
            float(time),
            Point(time, time**2),
        )
        for time in range(10)
    ]

    with pytest.raises(ValueError):
        fit_projectile(observations)


@pytest.mark.parametrize(
    "time",
    [-1, float("nan"), float("inf")],
)
def test_invalid_observation_time(time):
    with pytest.raises(ValueError):
        TrajectoryObservation(time, Point(0, 0))
