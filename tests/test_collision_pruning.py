from random import Random

import pytest

from yeet.physics.collision import (
    CollisionBox,
    _collision_time,
    _quadratic_roots,
)
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


def reference_collision_time(
    projectile,
    box,
    duration,
):
    origin = projectile.origin
    velocity = projectile.velocity

    if box.contains(origin):
        return 0.0

    candidates = {0.0, duration}

    if velocity.x != 0:
        candidates.add((box.minimum.x - origin.x) / velocity.x)
        candidates.add((box.maximum.x - origin.x) / velocity.x)

    for boundary in (
        box.minimum.y,
        box.maximum.y,
    ):
        candidates.update(
            _quadratic_roots(
                -0.5 * projectile.gravity,
                velocity.y,
                origin.y - boundary,
            )
        )

    for time in sorted(candidates):
        if not 0 <= time <= duration:
            continue

        if box.contains(projectile.position_at(time)):
            return time

    return None


@pytest.mark.parametrize("seed", range(10))
def test_randomized_pruning_equivalence(seed):
    rng = Random(seed)

    for index in range(1000):
        projectile = Projectile(
            Point(
                rng.uniform(-100, 100),
                rng.uniform(-100, 100),
            ),
            Point(
                rng.uniform(-500, 500),
                rng.uniform(-500, 500),
            ),
            rng.uniform(50, 500),
        )

        x = rng.uniform(-1000, 1000)
        y = rng.uniform(-1000, 1000)

        width = rng.uniform(0, 200)
        height = rng.uniform(0, 200)

        box = CollisionBox(
            str(index),
            Point(x, y),
            Point(x + width, y + height),
        )

        duration = rng.uniform(0, 10)

        expected = reference_collision_time(
            projectile,
            box,
            duration,
        )

        actual = _collision_time(
            projectile,
            box,
            duration,
        )

        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert actual == pytest.approx(
                expected,
                abs=1e-9,
            )


@pytest.mark.parametrize("vx", [-100, 0, 100])
@pytest.mark.parametrize("vy", [-100, 0, 100])
@pytest.mark.parametrize("duration", [0, 0.5, 1, 5])
def test_edge_case_equivalence(vx, vy, duration):
    projectile = Projectile(
        Point(0, 0),
        Point(vx, vy),
        200,
    )

    boxes = (
        CollisionBox(
            "origin",
            Point(-1, -1),
            Point(1, 1),
        ),
        CollisionBox(
            "right",
            Point(20, -100),
            Point(40, 100),
        ),
        CollisionBox(
            "left",
            Point(-40, -100),
            Point(-20, 100),
        ),
        CollisionBox(
            "above",
            Point(-100, 20),
            Point(100, 40),
        ),
        CollisionBox(
            "below",
            Point(-100, -40),
            Point(100, -20),
        ),
        CollisionBox(
            "point",
            Point(0, 25),
            Point(0, 25),
        ),
    )

    for box in boxes:
        expected = reference_collision_time(
            projectile,
            box,
            duration,
        )

        actual = _collision_time(
            projectile,
            box,
            duration,
        )

        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert actual == pytest.approx(
                expected,
                abs=1e-9,
            )
