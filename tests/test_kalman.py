from math import isfinite
from random import Random

import pytest

from yeet.vision.kalman import (
    AxisState,
    KalmanConfig,
    KalmanFilter,
    correct_axis,
    initialize_axis,
    predict_axis,
)
from yeet.world.geometry import Point


def test_initialization():
    state = initialize_axis(100.0)

    assert state.position == 100.0
    assert state.velocity == 0.0
    assert state.position_variance == 25.0
    assert state.velocity_variance == 100.0
    assert state.covariance == 0.0


@pytest.mark.parametrize(
    "dt",
    [
        0.01,
        0.1,
        0.5,
        1.0,
        2.0,
        5.0,
    ],
)
@pytest.mark.parametrize(
    "velocity",
    [
        -20.0,
        -5.0,
        0.0,
        5.0,
        20.0,
    ],
)
def test_constant_velocity_prediction(dt, velocity):
    state = initialize_axis(
        100.0,
        velocity=velocity,
    )

    predicted = predict_axis(state, dt, 0.0)

    assert predicted.position == pytest.approx(100.0 + velocity * dt)

    assert predicted.velocity == velocity


def test_covariance_prediction():
    state = AxisState(
        position=100.0,
        velocity=5.0,
        position_variance=4.0,
        covariance=2.0,
        velocity_variance=9.0,
    )

    result = predict_axis(state, 2.0, 1.0)

    assert result.position == 110.0
    assert result.position_variance == 52.0
    assert result.covariance == 24.0
    assert result.velocity_variance == 13.0


def test_scalar_bayesian_correction():
    state = AxisState(
        position=110.0,
        velocity=10.0,
        position_variance=4.0,
        covariance=0.0,
        velocity_variance=9.0,
    )

    result = correct_axis(state, 118.0, 16.0)

    assert result.position_gain == pytest.approx(0.2)
    assert result.velocity_gain == 0.0
    assert result.state.position == pytest.approx(111.6)
    assert result.state.position_variance == pytest.approx(3.2)
    assert result.innovation == 8.0
    assert result.innovation_variance == 20.0


@pytest.mark.parametrize(
    "variance",
    [
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
        1000.0,
    ],
)
def test_gain_formula(variance):
    state = initialize_axis(100.0)

    result = correct_axis(
        state,
        110.0,
        variance,
    )

    expected = 25.0 / (25.0 + variance)

    assert result.position_gain == pytest.approx(expected)


def test_noisy_measurement_trusted_less():
    state = initialize_axis(100.0)

    accurate = correct_axis(state, 120.0, 1.0)
    noisy = correct_axis(state, 120.0, 1000.0)

    assert accurate.position_gain > noisy.position_gain

    assert accurate.state.position > noisy.state.position


def test_velocity_inferred_from_position():
    state = initialize_axis(0.0)

    predicted = predict_axis(state, 1.0, 0.1)

    corrected = correct_axis(
        predicted,
        10.0,
        1.0,
    )

    assert corrected.state.velocity > 0.0
    assert corrected.velocity_gain > 0.0


def test_zero_innovation():
    state = initialize_axis(
        100.0,
        velocity=5.0,
    )

    predicted = predict_axis(state, 1.0, 1.0)

    result = correct_axis(
        predicted,
        predicted.position,
        25.0,
    )

    assert result.innovation == 0.0
    assert result.state.position == predicted.position
    assert result.state.velocity == predicted.velocity


def test_correction_reduces_uncertainty():
    state = initialize_axis(100.0)

    predicted = predict_axis(state, 1.0, 1.0)

    corrected = correct_axis(
        predicted,
        102.0,
        25.0,
    ).state

    assert corrected.position_variance < predicted.position_variance

    assert corrected.velocity_variance < predicted.velocity_variance


@pytest.mark.parametrize(
    "steps",
    [
        1,
        2,
        5,
        10,
        20,
        50,
        100,
    ],
)
def test_missing_measurement(steps):
    kf = KalmanFilter()

    state = kf.initialize(
        Point(100.0, 200.0),
        Point(5.0, -3.0),
    )

    initial_uncertainty = state.position_uncertainty

    for _ in range(steps):
        state = kf.step(state, None)

    assert state.position.x == pytest.approx(100.0 + 5.0 * steps)

    assert state.position.y == pytest.approx(200.0 - 3.0 * steps)

    assert state.position_uncertainty > initial_uncertainty


def test_stationary_convergence():
    kf = KalmanFilter()

    state = kf.initialize(Point(0.0, 0.0))

    for _ in range(100):
        state = kf.step(
            state,
            Point(100.0, 200.0),
        )

    assert state.position.x == pytest.approx(100.0, abs=0.01)

    assert state.position.y == pytest.approx(200.0, abs=0.01)

    assert state.velocity.x == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize(
    "vx,vy",
    [
        (0.0, 0.0),
        (1.0, 2.0),
        (-1.0, 2.0),
        (10.0, -5.0),
        (-10.0, -5.0),
        (20.0, 20.0),
    ],
)
def test_velocity_convergence(vx, vy):
    kf = KalmanFilter(
        KalmanConfig(
            measurement_variance=1.0,
            acceleration_variance=0.01,
        )
    )

    state = kf.initialize(Point(0.0, 0.0))

    for i in range(1, 101):
        state = kf.step(
            state,
            Point(vx * i, vy * i),
        )

    assert state.velocity.x == pytest.approx(vx, abs=0.01)

    assert state.velocity.y == pytest.approx(vy, abs=0.01)


@pytest.mark.parametrize(
    "noise",
    [
        1.0,
        5.0,
        10.0,
        20.0,
    ],
)
def test_noise_reduction(noise):
    rng = Random(42)

    kf = KalmanFilter(
        KalmanConfig(
            measurement_variance=noise**2,
            acceleration_variance=0.001,
        )
    )

    truth = Point(500.0, 300.0)
    state = kf.initialize(truth)

    raw_error = 0.0
    filtered_error = 0.0

    for _ in range(1000):
        measurement = Point(
            truth.x + rng.gauss(0, noise),
            truth.y + rng.gauss(0, noise),
        )

        state = kf.step(state, measurement)

        raw_error += measurement.distance_to(truth) ** 2

        filtered_error += state.position.distance_to(truth) ** 2

    assert filtered_error < raw_error


@pytest.mark.parametrize("seed", range(10))
def test_covariance_positive_semidefinite(seed):
    rng = Random(seed)
    kf = KalmanFilter()
    state = kf.initialize(Point(0.0, 0.0))

    for _ in range(1000):
        measurement = (
            None
            if rng.random() < 0.2
            else Point(
                rng.gauss(0, 20),
                rng.gauss(0, 20),
            )
        )

        state = kf.step(
            state,
            measurement,
            dt=rng.uniform(0.01, 2.0),
        )

        for axis in (state.x, state.y):
            a = axis.position_variance
            b = axis.covariance
            c = axis.velocity_variance

            assert isfinite(a)
            assert isfinite(b)
            assert isfinite(c)

            assert a >= 0.0
            assert c >= 0.0
            assert a * c - b * b >= -1e-8


def test_axis_independence():
    kf = KalmanFilter()

    state = kf.initialize(Point(100.0, 200.0))

    result = kf.step(
        state,
        Point(120.0, 200.0),
    )

    assert result.position.x > 100.0
    assert result.position.y == 200.0
    assert result.velocity.y == 0.0


def test_normalized_innovation():
    state = AxisState(
        100.0,
        0.0,
        9.0,
        0.0,
        4.0,
    )

    result = correct_axis(state, 110.0, 16.0)

    assert result.normalized_innovation == pytest.approx(2.0)


def test_historical_state_unchanged():
    kf = KalmanFilter()

    state = kf.initialize(Point(100.0, 100.0))

    kf.step(state, Point(110.0, 110.0))

    assert state.position == Point(100.0, 100.0)
    assert state.velocity == Point(0.0, 0.0)


@pytest.mark.parametrize(
    "dt",
    [
        0.0,
        -1.0,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_timestep(dt):
    with pytest.raises(ValueError):
        predict_axis(
            initialize_axis(0.0),
            dt,
            1.0,
        )


@pytest.mark.parametrize(
    "variance",
    [
        0.0,
        -1.0,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_measurement_variance(variance):
    with pytest.raises(ValueError):
        correct_axis(
            initialize_axis(0.0),
            1.0,
            variance,
        )


@pytest.mark.parametrize(
    "variance",
    [
        -1.0,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_process_variance(variance):
    with pytest.raises(ValueError):
        predict_axis(
            initialize_axis(0.0),
            1.0,
            variance,
        )


@pytest.mark.parametrize(
    "measurement",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_measurement(measurement):
    with pytest.raises(ValueError):
        correct_axis(
            initialize_axis(0.0),
            measurement,
            25.0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"measurement_variance": 0.0},
        {"measurement_variance": -1.0},
        {"acceleration_variance": -1.0},
        {"initial_position_variance": -1.0},
        {"initial_velocity_variance": -1.0},
        {"measurement_variance": float("nan")},
        {"acceleration_variance": float("inf")},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        KalmanConfig(**kwargs)
