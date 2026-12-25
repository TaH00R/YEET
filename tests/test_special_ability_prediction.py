from math import hypot

import pytest

from yeet.physics.ability_prediction import predict_ability
from yeet.physics.projectile import Projectile
from yeet.physics.special_ability_prediction import (
    SpecialAbilityConfig,
    predict_extended_ability,
)
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point

PROJECTILE = Projectile(
    Point(0, 0),
    Point(100, 50),
    10.0,
)


def test_standard_ability_passthrough():
    expected = predict_ability(
        PROJECTILE,
        BirdAbility.ACCELERATE,
        0.5,
    )

    actual = predict_extended_ability(
        PROJECTILE,
        BirdAbility.ACCELERATE,
        0.5,
    )

    assert actual == expected


@pytest.mark.parametrize(
    "ability",
    [
        BirdAbility.SHOCKWAVE,
        BirdAbility.TARGETED_DASH,
    ],
)
def test_unactivated_special_ability(ability):
    prediction = predict_extended_ability(
        PROJECTILE,
        ability,
    )

    assert not prediction.activated
    assert len(prediction.branches) == 1
    assert not prediction.effects


def test_shockwave_prediction():
    prediction = predict_extended_ability(
        PROJECTILE,
        BirdAbility.SHOCKWAVE,
        0.5,
    )

    assert prediction.activated
    assert len(prediction.effects) == 1
    assert not prediction.branches

    effect = prediction.effects[0]

    assert effect.ability == BirdAbility.SHOCKWAVE
    assert effect.center == PROJECTILE.position_at(0.5)
    assert effect.time == 0.5


def test_shockwave_custom_radius():
    prediction = predict_extended_ability(
        PROJECTILE,
        BirdAbility.SHOCKWAVE,
        0.5,
        special_config=SpecialAbilityConfig(
            shockwave_radius=150.0,
        ),
    )

    assert prediction.effects[0].radius == 150.0


def test_shockwave_influence():
    prediction = predict_extended_ability(
        PROJECTILE,
        BirdAbility.SHOCKWAVE,
        0.5,
    )

    effect = prediction.effects[0]

    center = effect.center

    assert effect.influence_at(center) == pytest.approx(1.0)

    assert effect.influence_at(Point(center.x + 50, center.y)) == pytest.approx(0.5)

    assert effect.influence_at(Point(center.x + 101, center.y)) == 0.0


def test_targeted_dash_direction_and_continuity():
    activation = 0.5

    position = PROJECTILE.position_at(activation)

    target = Point(
        position.x + 100,
        position.y - 100,
    )

    prediction = predict_extended_ability(
        PROJECTILE,
        BirdAbility.TARGETED_DASH,
        activation,
        target=target,
    )

    assert len(prediction.branches) == 1

    branch = prediction.branches[0]

    assert branch.start_time == activation
    assert branch.position_at(activation) == position

    velocity = branch.velocity_at(activation)

    assert velocity.x > 0
    assert velocity.y < 0
    assert velocity.x == pytest.approx(-velocity.y)


def test_targeted_dash_speed_multiplier():
    activation = 0.5

    prediction = predict_extended_ability(
        PROJECTILE,
        BirdAbility.TARGETED_DASH,
        activation,
        target=Point(200, 100),
        special_config=SpecialAbilityConfig(
            dash_speed_multiplier=2.0,
        ),
    )

    incoming = PROJECTILE.velocity_at(activation)

    outgoing = prediction.branches[0].velocity_at(activation)

    assert hypot(
        outgoing.x,
        outgoing.y,
    ) == pytest.approx(2 * hypot(incoming.x, incoming.y))


def test_targeted_dash_behind_projectile():
    prediction = predict_extended_ability(
        PROJECTILE,
        BirdAbility.TARGETED_DASH,
        0.5,
        target=Point(-100, 0),
    )

    assert prediction.branches[0].projectile.velocity.x < 0


def test_targeted_dash_requires_target():
    with pytest.raises(ValueError):
        predict_extended_ability(
            PROJECTILE,
            BirdAbility.TARGETED_DASH,
            0.5,
        )


def test_coincident_dash_target_rejected():
    activation = 0.5

    with pytest.raises(ValueError):
        predict_extended_ability(
            PROJECTILE,
            BirdAbility.TARGETED_DASH,
            activation,
            target=PROJECTILE.position_at(activation),
        )


@pytest.mark.parametrize(
    "activation",
    [
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_activation(activation):
    with pytest.raises(ValueError):
        predict_extended_ability(
            PROJECTILE,
            BirdAbility.SHOCKWAVE,
            activation,
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("shockwave_radius", 0.0),
        ("shockwave_radius", float("nan")),
        ("dash_speed_multiplier", -1.0),
        ("dash_speed_multiplier", float("inf")),
    ],
)
def test_invalid_special_configuration(parameter, value):
    with pytest.raises(ValueError):
        SpecialAbilityConfig(**{parameter: value})


def test_unimplemented_loop_rejected():
    with pytest.raises(ValueError):
        predict_extended_ability(
            PROJECTILE,
            BirdAbility.LOOP,
            0.5,
        )
