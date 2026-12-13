from math import cos, exp, sin

import pytest

from yeet.physics import (
    IntegrationMethod,
    MotionState,
    Projectile,
    constant_gravity,
    integrate,
    integrate_step,
)
from yeet.world.geometry import Point


@pytest.fixture
def initial():
    return MotionState(
        time=0,
        position=Point(0, 0),
        velocity=Point(10, 20),
    )


def test_euler_step(initial):
    state = integrate_step(
        initial,
        constant_gravity(10),
        1,
        IntegrationMethod.EULER,
    )

    assert state.time == 1
    assert state.position == Point(10, 20)
    assert state.velocity == Point(10, 10)


def test_semi_implicit_step(initial):
    state = integrate_step(
        initial,
        constant_gravity(10),
        1,
        IntegrationMethod.SEMI_IMPLICIT,
    )

    assert state.time == 1
    assert state.position == Point(10, 10)
    assert state.velocity == Point(10, 10)


def test_rk4_step(initial):
    state = integrate_step(
        initial,
        constant_gravity(10),
        1,
        IntegrationMethod.RK4,
    )

    assert state.time == 1
    assert state.position == Point(10, 15)
    assert state.velocity == Point(10, 10)


@pytest.mark.parametrize("method", list(IntegrationMethod))
def test_constant_velocity(initial, method):
    states = integrate(
        initial,
        lambda _: Point(0, 0),
        4,
        100,
        method,
    )

    assert states[-1].position.as_tuple() == pytest.approx((40, 80))
    assert states[-1].velocity == initial.velocity


@pytest.mark.parametrize("steps", [1, 10, 100, 1000])
def test_rk4_matches_analytical(initial, steps):
    projectile = Projectile(
        initial.position,
        initial.velocity,
        10,
    )

    states = integrate(
        initial,
        constant_gravity(10),
        4,
        steps,
    )

    for state in states:
        expected = projectile.position_at(state.time)

        assert state.position.as_tuple() == pytest.approx(
            expected.as_tuple(),
            abs=1e-9,
        )

        assert state.velocity.as_tuple() == pytest.approx(
            projectile.velocity_at(state.time).as_tuple(),
            abs=1e-9,
        )


@pytest.mark.parametrize(
    "method",
    [
        IntegrationMethod.EULER,
        IntegrationMethod.SEMI_IMPLICIT,
    ],
)
def test_first_order_convergence(initial, method):
    def error(steps):
        states = integrate(
            initial,
            constant_gravity(10),
            4,
            steps,
            method,
        )

        return abs(states[-1].position.y)

    assert error(100) / error(200) == pytest.approx(2)


def test_rk4_fourth_order_convergence():
    initial = MotionState(
        time=0,
        position=Point(1, 0),
        velocity=Point(0, 0),
    )

    def acceleration(state):
        return Point(-state.position.x, 0)

    def error(steps):
        final = integrate(
            initial,
            acceleration,
            2,
            steps,
        )[-1]

        return abs(final.position.x - cos(2))

    ratio = error(20) / error(40)

    assert 14 < ratio < 18


def test_harmonic_oscillator():
    initial = MotionState(
        time=0,
        position=Point(1, 0),
        velocity=Point(0, 0),
    )

    def acceleration(state):
        return Point(-state.position.x, 0)

    final = integrate(
        initial,
        acceleration,
        2,
        200,
    )[-1]

    assert final.position.x == pytest.approx(
        cos(2),
        abs=1e-8,
    )
    assert final.velocity.x == pytest.approx(
        -sin(2),
        abs=1e-8,
    )


def test_velocity_dependent_acceleration():
    initial = MotionState(
        time=0,
        position=Point(0, 0),
        velocity=Point(10, 0),
    )

    def acceleration(state):
        return Point(-state.velocity.x, 0)

    final = integrate(
        initial,
        acceleration,
        2,
        200,
    )[-1]

    assert final.velocity.x == pytest.approx(
        10 * exp(-2),
        abs=1e-8,
    )

    assert final.position.x == pytest.approx(
        10 * (1 - exp(-2)),
        abs=1e-8,
    )


def test_time_dependent_acceleration():
    initial = MotionState(
        time=0,
        position=Point(0, 0),
        velocity=Point(0, 0),
    )

    final = integrate(
        initial,
        lambda state: Point(state.time, 0),
        3,
        30,
    )[-1]

    assert final.velocity.x == pytest.approx(4.5)
    assert final.position.x == pytest.approx(4.5)


def test_sample_count(initial):
    states = integrate(
        initial,
        constant_gravity(10),
        4,
        100,
    )

    assert len(states) == 101
    assert states[0] == initial
    assert states[-1].time == pytest.approx(4)


def test_zero_duration(initial):
    states = integrate(
        initial,
        constant_gravity(10),
        0,
        100,
    )

    assert states == (initial,)


def test_nonzero_start_time():
    initial = MotionState(
        time=5,
        position=Point(0, 0),
        velocity=Point(10, 20),
    )

    states = integrate(
        initial,
        constant_gravity(10),
        4,
        100,
    )

    assert states[-1].time == pytest.approx(9)
    assert states[-1].position.x == pytest.approx(40)


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        constant_gravity(gravity)


@pytest.mark.parametrize(
    "dt",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_step(initial, dt):
    with pytest.raises(ValueError):
        integrate_step(
            initial,
            constant_gravity(10),
            dt,
        )


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_duration(initial, duration):
    with pytest.raises(ValueError):
        integrate(
            initial,
            constant_gravity(10),
            duration,
            100,
        )


@pytest.mark.parametrize("steps", [-1, 0])
def test_invalid_count(initial, steps):
    with pytest.raises(ValueError):
        integrate(
            initial,
            constant_gravity(10),
            4,
            steps,
        )


@pytest.mark.parametrize("steps", [True, 2.5])
def test_invalid_count_type(initial, steps):
    with pytest.raises(TypeError):
        integrate(
            initial,
            constant_gravity(10),
            4,
            steps,
        )


@pytest.mark.parametrize(
    "time",
    [-1, float("nan"), float("inf")],
)
def test_invalid_state_time(time):
    with pytest.raises(ValueError):
        MotionState(
            time,
            Point(0, 0),
            Point(0, 0),
        )


def test_unknown_method(initial):
    with pytest.raises(ValueError):
        integrate_step(
            initial,
            constant_gravity(10),
            1,
            "unknown",
        )
