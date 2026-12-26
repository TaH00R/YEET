import json
from math import hypot
from pathlib import Path

import pytest

from yeet.physics.ability_prediction import predict_ability
from yeet.physics.projectile import Projectile
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "blues_split_trails.json").read_text()
)


def trail_error(branches, x, y):
    errors = []

    for branch in branches:
        projectile = branch.projectile
        time = (x - projectile.origin.x) / projectile.velocity.x

        if time < 0:
            continue

        position = projectile.position_at(time)
        velocity = projectile.velocity_at(time)
        slope = velocity.y / velocity.x

        errors.append(abs(position.y - y) / hypot(1.0, slope))

    return min(errors, default=float("inf"))


@pytest.mark.parametrize(
    "flight", FIXTURE["flights"], ids=lambda flight: flight["recording"]
)
def test_recorded_split_trails_match_prediction(flight):
    projectile = Projectile(
        Point(0.0, 0.0),
        Point(*flight["velocity"]),
        FIXTURE["gravity"],
    )

    prediction = predict_ability(projectile, BirdAbility.SPLIT, 0.0)

    errors = sorted(trail_error(prediction.branches, x, y) for x, y in flight["trail"])

    assert errors[len(errors) // 2] < 2.0
    assert errors[int(len(errors) * 0.8)] < 5.0
