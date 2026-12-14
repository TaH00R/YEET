from random import Random

import pytest

from yeet.physics.collision import (
    CollisionBox,
    CollisionScene,
    first_collision,
)
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


def test_empty_scene():
    scene = CollisionScene(())

    projectile = Projectile(
        Point(0, 0),
        Point(100, 100),
        200,
    )

    assert scene.first_collision(projectile, 2) is None


def test_prepared_geometry():
    obstacle = CollisionBox(
        "wood",
        Point(100, 20),
        Point(120, 60),
    )

    scene = CollisionScene([obstacle], 5)

    assert scene.obstacles == (obstacle,)
    assert scene.expanded_obstacles[0].minimum == Point(95, 15)
    assert scene.expanded_obstacles[0].maximum == Point(125, 65)


def test_equal_time_preserves_order():
    obstacles = (
        CollisionBox(
            "first",
            Point(20, -100),
            Point(40, 100),
        ),
        CollisionBox(
            "second",
            Point(20, -100),
            Point(40, 100),
        ),
    )

    projectile = Projectile(
        Point(0, 0),
        Point(100, 0),
        200,
    )

    scene = CollisionScene(obstacles)

    result = scene.first_collision(projectile, 1)

    assert result is not None
    assert result.obstacle.identifier == "first"


@pytest.mark.parametrize("radius", [0, 5, 15])
def test_randomized_scene_equivalence(radius):
    rng = Random(42)

    obstacles = []

    for index in range(50):
        x = rng.uniform(-500, 500)
        y = rng.uniform(-500, 500)

        obstacles.append(
            CollisionBox(
                str(index),
                Point(x, y),
                Point(
                    x + rng.uniform(5, 100),
                    y + rng.uniform(5, 100),
                ),
            )
        )

    scene = CollisionScene(obstacles, radius)

    for _ in range(500):
        projectile = Projectile(
            Point(
                rng.uniform(-50, 50),
                rng.uniform(-50, 50),
            ),
            Point(
                rng.uniform(-500, 500),
                rng.uniform(-500, 500),
            ),
            rng.uniform(50, 500),
        )

        duration = rng.uniform(0, 5)

        expected = first_collision(
            projectile,
            obstacles,
            duration,
            radius,
        )

        actual = scene.first_collision(
            projectile,
            duration,
        )

        assert actual == expected
