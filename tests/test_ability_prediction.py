from math import hypot

import pytest

from yeet.physics.ability_prediction import (
    AbilityPredictionConfig,
    predict_ability,
)
from yeet.physics.projectile import Projectile
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point


def projectile():
    return Projectile(
        origin=Point(0.0, 0.0),
        velocity=Point(100.0, 80.0),
        gravity=20.0,
    )


def test_ordinary_flight():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.NONE,
    )

    assert not result.activated
    assert result.branch_count == 1
    assert result.branches[0].projectile == original


def test_activation_position_continuity():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.ACCELERATE,
        0.5,
    )

    assert result.branches[0].position_at(0.5) == original.position_at(0.5)


def test_acceleration():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.ACCELERATE,
        0.5,
    )

    before = original.velocity_at(0.5)
    after = result.branches[0].velocity_at(0.5)

    assert hypot(after.x, after.y) == pytest.approx(690)
    assert after.x * before.y == pytest.approx(after.y * before.x)


def test_three_split_branches():
    result = predict_ability(
        projectile(),
        BirdAbility.SPLIT,
        0.5,
    )

    assert result.branch_count == 3

    assert {branch.label for branch in result.branches} == {"lower", "center", "upper"}


def test_split_branches_spawn_apart():
    original = projectile()
    config = AbilityPredictionConfig()

    result = predict_ability(original, BirdAbility.SPLIT, 0.5)

    position = original.position_at(0.5)
    velocity = original.velocity_at(0.5)
    lower, center, upper = (branch.position_at(0.5) for branch in result.branches)

    assert center == position
    assert lower.distance_to(position) == pytest.approx(config.split_spawn_offset)
    assert upper.distance_to(position) == pytest.approx(config.split_spawn_offset)

    along = (upper.x - lower.x) * velocity.x + (upper.y - lower.y) * velocity.y

    assert along == pytest.approx(0.0, abs=1e-6)
    assert upper.y > lower.y


@pytest.mark.parametrize("speed", [200.0, 300.0, 400.0])
def test_split_kick_does_not_depend_on_speed(speed):
    original = Projectile(Point(0.0, 0.0), Point(speed, 0.0), 230.0)

    result = predict_ability(original, BirdAbility.SPLIT, 1e-9)

    lower, center, upper = (branch.velocity_at(1e-9) for branch in result.branches)

    assert upper.y - center.y == pytest.approx(82.0, abs=1e-3)
    assert center.y - lower.y == pytest.approx(82.0, abs=1e-3)
    assert upper.x == pytest.approx(speed, abs=1e-3)


def test_split_center_unchanged():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.SPLIT,
        0.5,
    )

    center = result.branches[1]

    assert center.velocity_at(0.5) == original.velocity_at(0.5)


def test_negative_activation_rejected():
    with pytest.raises(ValueError):
        predict_ability(
            projectile(),
            BirdAbility.SPLIT,
            -0.5,
        )


def test_unsupported_activation_rejected():
    with pytest.raises(ValueError):
        predict_ability(
            projectile(),
            BirdAbility.UNKNOWN,
            0.5,
        )


def test_invalid_configuration():
    with pytest.raises(ValueError):
        AbilityPredictionConfig(
            dash_speed=-1.0,
        )


def test_branch_cannot_run_before_activation():
    result = predict_ability(
        projectile(),
        BirdAbility.ACCELERATE,
        0.5,
    )

    with pytest.raises(ValueError):
        result.branches[0].position_at(0.2)


def test_explosion_terminates_flight():
    result = predict_ability(
        projectile(),
        BirdAbility.EXPLODE,
        0.5,
    )

    assert result.activated
    assert result.branch_count == 0
    assert result.effect_count == 1


def test_explosion_center():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.EXPLODE,
        0.5,
    )

    effect = result.effects[0]

    assert effect.center == original.position_at(0.5)
    assert effect.time == 0.5


def test_area_effect_influence():
    result = predict_ability(
        projectile(),
        BirdAbility.EXPLODE,
        0.5,
    )

    effect = result.effects[0]

    midpoint = Point(
        effect.center.x + effect.radius / 2,
        effect.center.y,
    )

    outside = Point(
        effect.center.x + effect.radius * 2,
        effect.center.y,
    )

    assert effect.influence_at(effect.center) == 1.0
    assert effect.influence_at(midpoint) == pytest.approx(0.5)
    assert effect.influence_at(outside) == 0.0
    assert not effect.contains(outside)


def test_egg_drop_creates_two_branches():
    result = predict_ability(
        projectile(),
        BirdAbility.EGG_DROP,
        0.5,
    )

    assert result.branch_count == 2

    assert {branch.label for branch in result.branches} == {"egg", "recoil"}


def test_egg_travels_downward():
    result = predict_ability(
        projectile(),
        BirdAbility.EGG_DROP,
        0.5,
    )

    egg = result.branches[0]
    velocity = egg.velocity_at(0.5)

    assert velocity.x == 0.0
    assert velocity.y < 0.0


def test_egg_drop_recoil():
    result = predict_ability(
        projectile(),
        BirdAbility.EGG_DROP,
        0.5,
    )

    recoil = result.branches[1]

    assert recoil.velocity_at(0.5).y > 0.0


def test_boomerang_reverses_horizontal_velocity():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.BOOMERANG,
        0.5,
    )

    before = original.velocity_at(0.5)
    after = result.branches[0].velocity_at(0.5)

    assert after.x == pytest.approx(-before.x)
    assert after.y == pytest.approx(before.y)


def test_inflation_creates_area_effect():
    original = projectile()

    result = predict_ability(
        original,
        BirdAbility.INFLATE,
        0.5,
    )

    assert result.effect_count == 1
    assert result.effects[0].radius == 55.0
    assert result.effects[0].center == original.position_at(0.5)


def test_bubble_lift_requires_contact():
    result = predict_ability(
        projectile(),
        BirdAbility.BUBBLE_LIFT,
        0.5,
    )

    assert result.branch_count == 1
    assert result.effect_count == 0
    assert result.requires_contact


def test_bubble_contact_effect():
    result = predict_ability(
        projectile(),
        BirdAbility.BUBBLE_LIFT,
        0.5,
    )

    position = Point(150.0, 60.0)

    effect = result.contact_effect.at_contact(
        position,
        1.0,
    )

    assert effect.center == position
    assert effect.time == 1.0
    assert effect.ability == BirdAbility.BUBBLE_LIFT


def test_contact_before_activation_rejected():
    result = predict_ability(
        projectile(),
        BirdAbility.BUBBLE_LIFT,
        0.5,
    )

    with pytest.raises(ValueError):
        result.contact_effect.at_contact(
            Point(100.0, 50.0),
            0.25,
        )


@pytest.mark.parametrize(
    "ability",
    [
        BirdAbility.ACCELERATE,
        BirdAbility.SPLIT,
        BirdAbility.EXPLODE,
        BirdAbility.EGG_DROP,
        BirdAbility.BOOMERANG,
        BirdAbility.INFLATE,
        BirdAbility.BUBBLE_LIFT,
    ],
)
def test_unactivated_ability_retains_normal_flight(ability):
    original = projectile()

    result = predict_ability(
        original,
        ability,
    )

    assert not result.activated
    assert result.branch_count == 1
    assert result.branches[0].projectile == original
    assert result.effect_count == 0
    assert not result.requires_contact


@pytest.mark.parametrize(
    "parameter",
    [
        "explosion_radius",
        "egg_drop_speed",
        "recoil_multiplier",
        "recoil_lift",
        "boomerang_multiplier",
        "inflation_radius",
        "bubble_radius",
    ],
)
def test_invalid_effect_configuration(parameter):
    with pytest.raises(ValueError):
        AbilityPredictionConfig(**{parameter: -1.0})


def test_custom_explosion_radius():
    result = predict_ability(
        projectile(),
        BirdAbility.EXPLODE,
        0.5,
        AbilityPredictionConfig(
            explosion_radius=95.0,
        ),
    )

    assert result.effects[0].radius == 95.0


@pytest.mark.parametrize(
    "ability",
    [
        BirdAbility.ACCELERATE,
        BirdAbility.EGG_DROP,
        BirdAbility.BOOMERANG,
        BirdAbility.BUBBLE_LIFT,
    ],
)
def test_branch_continuity_for_all_flight_abilities(ability):
    original = projectile()

    result = predict_ability(
        original,
        ability,
        0.5,
    )

    expected = original.position_at(0.5)

    for branch in result.branches:
        assert branch.position_at(0.5) == expected
