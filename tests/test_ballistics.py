from math import sqrt
from random import Random

import pytest

from yeet.physics import (
    Projectile,
    minimum_launch_speed,
    solve_ballistic,
    solve_for_time,
)
from yeet.world.geometry import Point


def assert_hits(solution):
    assert solution.miss_distance < 1e-8
    assert solution.flight_time > 0


def test_two_solutions():
    solutions = solve_ballistic(
        Point(0, 0),
        Point(40, 0),
        25,
        10,
    )

    assert len(solutions) == 2
    assert solutions[0].angle < solutions[1].angle
    assert solutions[0].flight_time < solutions[1].flight_time

    for solution in solutions:
        assert_hits(solution)
        assert solution.speed == pytest.approx(25)


def test_complementary_angles():
    solutions = solve_ballistic(
        Point(0, 0),
        Point(40, 0),
        25,
        10,
    )

    assert sum(solution.angle for solution in solutions) == pytest.approx(90)


def test_maximum_range():
    solutions = solve_ballistic(
        Point(0, 0),
        Point(40, 0),
        20,
        10,
    )

    assert len(solutions) == 1
    assert solutions[0].angle == pytest.approx(45)
    assert_hits(solutions[0])


def test_unreachable():
    solutions = solve_ballistic(
        Point(0, 0),
        Point(41, 0),
        20,
        10,
    )

    assert solutions == ()


@pytest.mark.parametrize(
    "target",
    [
        Point(20, 10),
        Point(20, -10),
        Point(-20, 10),
        Point(-20, -10),
        Point(0, 10),
        Point(0, -10),
        Point(1e-8, 10),
    ],
)
def test_target_directions(target):
    solutions = solve_ballistic(
        Point(0, 0),
        target,
        30,
        10,
    )

    assert len(solutions) == 2

    for solution in solutions:
        assert_hits(solution)
        assert solution.speed == pytest.approx(30)


def test_vertical_unreachable():
    solutions = solve_ballistic(
        Point(0, 0),
        Point(0, 100),
        10,
        10,
    )

    assert solutions == ()


def test_vertical_apex():
    solutions = solve_ballistic(
        Point(0, 0),
        Point(0, 20),
        20,
        10,
    )

    assert len(solutions) == 1
    assert solutions[0].angle == pytest.approx(90)
    assert solutions[0].flight_time == pytest.approx(2)
    assert_hits(solutions[0])


def test_vertical_fall():
    solutions = solve_ballistic(
        Point(0, 20),
        Point(0, 0),
        0,
        10,
    )

    assert len(solutions) == 1
    assert solutions[0].flight_time == pytest.approx(2)
    assert solutions[0].speed == pytest.approx(0)
    assert_hits(solutions[0])


def test_nonzero_origin():
    solutions = solve_ballistic(
        Point(100, 200),
        Point(140, 210),
        30,
        10,
    )

    assert len(solutions) == 2

    for solution in solutions:
        assert_hits(solution)


def test_same_origin():
    origin = Point(10, 20)

    solutions = solve_ballistic(
        origin,
        origin,
        20,
        10,
    )

    assert len(solutions) == 1
    assert solutions[0].flight_time == pytest.approx(4)
    assert solutions[0].angle == pytest.approx(90)
    assert_hits(solutions[0])


def test_same_origin_zero_speed():
    origin = Point(10, 20)

    assert (
        solve_ballistic(
            origin,
            origin,
            0,
            10,
        )
        == ()
    )


def test_minimum_speed():
    speed = minimum_launch_speed(
        Point(0, 0),
        Point(40, 0),
        10,
    )

    assert speed == pytest.approx(20)


def test_minimum_vertical_speed():
    speed = minimum_launch_speed(
        Point(0, 0),
        Point(0, 20),
        10,
    )

    assert speed == pytest.approx(20)


def test_minimum_fall_speed():
    speed = minimum_launch_speed(
        Point(0, 20),
        Point(0, 0),
        10,
    )

    assert speed == 0


def test_minimum_speed_same_origin():
    origin = Point(0, 0)

    assert (
        minimum_launch_speed(
            origin,
            origin,
            10,
        )
        == 0
    )


def test_minimum_speed_stability():
    speed = minimum_launch_speed(
        Point(0, 0),
        Point(1, -1e8),
        10,
    )

    assert speed == pytest.approx(
        sqrt(5e-8),
        rel=1e-9,
    )


def test_minimum_speed_boundary():
    origin = Point(0, 0)
    target = Point(30, 20)

    speed = minimum_launch_speed(
        origin,
        target,
        10,
    )

    solutions = solve_ballistic(
        origin,
        target,
        speed,
        10,
    )

    assert len(solutions) == 1
    assert_hits(solutions[0])

    assert (
        solve_ballistic(
            origin,
            target,
            speed * 0.99,
            10,
        )
        == ()
    )


def test_solve_for_time():
    solution = solve_for_time(
        Point(0, 0),
        Point(40, 0),
        4,
        10,
    )

    assert solution.projectile.velocity == Point(10, 20)
    assert solution.flight_time == 4
    assert solution.impact_velocity == Point(10, -20)
    assert solution.impact_speed == pytest.approx(sqrt(500))
    assert_hits(solution)


def test_impact_speed_energy():
    solution = solve_ballistic(
        Point(0, 20),
        Point(40, 0),
        30,
        10,
    )[0]

    assert solution.impact_speed == pytest.approx(sqrt(30**2 + 2 * 10 * 20))


@pytest.mark.parametrize("seed", range(10))
def test_randomized_roundtrip(seed):
    rng = Random(seed)

    for _ in range(100):
        origin = Point(
            rng.uniform(-100, 100),
            rng.uniform(-100, 100),
        )

        speed = rng.uniform(5, 100)
        angle = rng.uniform(-180, 180)
        gravity = rng.uniform(1, 30)
        time = rng.uniform(0.1, 5)

        projectile = Projectile.from_angle(
            origin,
            speed,
            angle,
            gravity,
        )

        target = projectile.position_at(time)

        solutions = solve_ballistic(
            origin,
            target,
            speed,
            gravity,
        )

        assert solutions

        for solution in solutions:
            assert solution.miss_distance < 1e-7
            assert solution.speed == pytest.approx(
                speed,
                rel=1e-7,
            )

        assert min(abs(solution.flight_time - time) for solution in solutions) < 1e-6


@pytest.mark.parametrize(
    "speed",
    [-1, float("nan"), float("inf")],
)
def test_invalid_speed(speed):
    with pytest.raises(ValueError):
        solve_ballistic(
            Point(0, 0),
            Point(10, 10),
            speed,
            10,
        )


@pytest.mark.parametrize(
    "gravity",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_gravity(gravity):
    with pytest.raises(ValueError):
        solve_ballistic(
            Point(0, 0),
            Point(10, 10),
            20,
            gravity,
        )


@pytest.mark.parametrize(
    "flight_time",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_flight_time(flight_time):
    with pytest.raises(ValueError):
        solve_for_time(
            Point(0, 0),
            Point(10, 10),
            flight_time,
            10,
        )
