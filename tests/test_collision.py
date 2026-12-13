from random import Random

import pytest

from yeet.physics.collision import (
    CollisionBox,
    all_collisions,
    collide,
    first_collision,
    overlaps,
    trajectory_bounds,
)
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


def box(x1, y1, x2, y2, name="block"):
    return CollisionBox(
        name,
        Point(x1, y1),
        Point(x2, y2),
    )


@pytest.fixture
def projectile():
    return Projectile(
        Point(0, 0),
        Point(100, 50),
        10,
    )


def test_box_dimensions():
    obstacle = box(10, 20, 30, 50)

    assert obstacle.width == 20
    assert obstacle.height == 30


def test_box_contains():
    obstacle = box(0, 0, 10, 10)

    assert obstacle.contains(Point(5, 5))
    assert obstacle.contains(Point(0, 0))
    assert not obstacle.contains(Point(20, 20))


def test_expanded_box():
    obstacle = box(10, 20, 30, 50)
    expanded = obstacle.expanded(5)

    assert expanded.minimum == Point(5, 15)
    assert expanded.maximum == Point(35, 55)


def test_invalid_box():
    with pytest.raises(ValueError):
        box(10, 0, 0, 10)


def test_nonfinite_box():
    with pytest.raises(ValueError):
        box(0, 0, float("inf"), 10)


def test_invalid_expansion():
    with pytest.raises(ValueError):
        box(0, 0, 10, 10).expanded(-1)


def test_horizontal_entry(projectile):
    obstacle = box(100, 40, 120, 60)

    result = collide(projectile, obstacle, 5)

    assert result is not None
    assert result.time == pytest.approx(1)
    assert result.position.as_tuple() == pytest.approx((100, 45))


def test_thin_obstacle(projectile):
    obstacle = box(
        100.123,
        0,
        100.124,
        100,
    )

    result = collide(projectile, obstacle, 5)

    assert result is not None
    assert result.time == pytest.approx(1.00123)


def test_vertical_entry():
    projectile = Projectile(
        Point(0, 100),
        Point(0, 0),
        10,
    )

    obstacle = box(-10, 0, 10, 50)

    result = collide(projectile, obstacle, 10)

    assert result is not None
    assert result.time == pytest.approx(10**0.5)


def test_ascending_entry():
    projectile = Projectile(
        Point(0, 0),
        Point(0, 50),
        10,
    )

    obstacle = box(-10, 45, 10, 60)

    result = collide(projectile, obstacle, 10)

    assert result is not None
    assert result.time == pytest.approx(1)


def test_apex_tangent(projectile):
    obstacle = box(400, 125, 600, 150)

    result = collide(projectile, obstacle, 10)

    assert result is not None
    assert result.time == pytest.approx(5)


def test_no_collision(projectile):
    obstacle = box(100, 500, 120, 600)

    assert collide(projectile, obstacle, 5) is None


def test_duration_limit(projectile):
    obstacle = box(100, 40, 120, 60)

    assert collide(projectile, obstacle, 0.5) is None


def test_initial_overlap(projectile):
    obstacle = box(-5, -5, 5, 5)

    result = collide(projectile, obstacle, 5)

    assert result is not None
    assert result.time == 0


def test_zero_duration(projectile):
    obstacle = box(100, 40, 120, 60)

    assert collide(projectile, obstacle, 0) is None


def test_radius_collision(projectile):
    obstacle = box(100, 40, 120, 60)

    result = collide(
        projectile,
        obstacle,
        5,
        radius=10,
    )

    assert result is not None
    assert result.time == pytest.approx(0.9)


def test_impact_velocity(projectile):
    obstacle = box(100, 40, 120, 60)

    result = collide(projectile, obstacle, 5)

    assert result is not None

    assert result.velocity.as_tuple() == (pytest.approx((100, 40)))


def test_kinetic_energy(projectile):
    result = collide(
        projectile,
        box(100, 40, 120, 60),
        5,
    )

    assert result is not None

    assert result.kinetic_energy(2) == (pytest.approx(11600))


def test_momentum(projectile):
    result = collide(
        projectile,
        box(100, 40, 120, 60),
        5,
    )

    assert result is not None

    assert result.momentum(2).as_tuple() == (pytest.approx((200, 80)))


def test_invalid_mass(projectile):
    result = collide(
        projectile,
        box(100, 40, 120, 60),
        5,
    )

    assert result is not None

    with pytest.raises(ValueError):
        result.kinetic_energy(0)

    with pytest.raises(ValueError):
        result.momentum(-1)


def test_first_collision(projectile):
    obstacles = [
        box(200, 0, 220, 100, "second"),
        box(100, 0, 120, 100, "first"),
    ]

    result = first_collision(
        projectile,
        obstacles,
        5,
    )

    assert result is not None
    assert result.obstacle.identifier == "first"


def test_all_collisions(projectile):
    obstacles = [
        box(200, 0, 220, 100, "second"),
        box(100, 0, 120, 100, "first"),
    ]

    results = all_collisions(
        projectile,
        obstacles,
        5,
    )

    assert len(results) == 2

    assert [item.obstacle.identifier for item in results] == ["first", "second"]


def test_empty_world(projectile):
    assert first_collision(projectile, [], 5) is None
    assert all_collisions(projectile, [], 5) == ()


def test_trajectory_bounds(projectile):
    bounds = trajectory_bounds(projectile, 10)

    assert bounds.minimum == Point(0, 0)
    assert bounds.maximum == Point(1000, 125)


def test_short_trajectory_bounds(projectile):
    bounds = trajectory_bounds(projectile, 1)

    assert bounds.maximum == Point(100, 45)


def test_overlapping_boxes():
    assert overlaps(
        box(0, 0, 10, 10),
        box(5, 5, 15, 15),
    )


def test_disjoint_boxes():
    assert not overlaps(
        box(0, 0, 10, 10),
        box(20, 20, 30, 30),
    )


def test_touching_boxes():
    assert overlaps(
        box(0, 0, 10, 10),
        box(10, 10, 20, 20),
    )


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_duration(
    projectile,
    duration,
):
    with pytest.raises(ValueError):
        collide(
            projectile,
            box(0, 0, 10, 10),
            duration,
        )


@pytest.mark.parametrize(
    "radius",
    [-1, float("nan"), float("inf")],
)
def test_invalid_radius(
    projectile,
    radius,
):
    with pytest.raises(ValueError):
        collide(
            projectile,
            box(0, 0, 10, 10),
            5,
            radius,
        )


def test_negative_horizontal_velocity():
    projectile = Projectile(
        Point(0, 0),
        Point(-100, 50),
        10,
    )

    result = collide(
        projectile,
        box(-120, 40, -100, 60),
        5,
    )

    assert result is not None
    assert result.time == pytest.approx(1)


def test_randomized_broad_phase_equivalence():
    random = Random(42)

    for _ in range(100):
        projectile = Projectile(
            Point(0, 0),
            Point(
                random.uniform(-300, 300),
                random.uniform(-100, 400),
            ),
            random.uniform(10, 300),
        )

        obstacles = []

        for index in range(50):
            x = random.uniform(-1000, 1000)
            y = random.uniform(-1000, 1000)

            obstacles.append(
                box(
                    x,
                    y,
                    x + random.uniform(1, 100),
                    y + random.uniform(1, 100),
                    str(index),
                )
            )

        duration = random.uniform(0.5, 5)
        radius = random.uniform(0, 20)

        optimized = first_collision(
            projectile,
            obstacles,
            duration,
            radius,
        )

        reference = first_collision(
            projectile,
            obstacles,
            duration,
            radius,
            broad_phase=False,
        )

        assert optimized == reference
