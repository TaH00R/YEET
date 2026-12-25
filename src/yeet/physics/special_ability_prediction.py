from dataclasses import dataclass
from math import hypot, isfinite

from yeet.physics.ability_prediction import (
    AbilityPrediction,
    AbilityPredictionConfig,
    AreaEffect,
    FlightBranch,
    predict_ability,
)
from yeet.physics.projectile import Projectile
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class SpecialAbilityConfig:
    shockwave_radius: float = 100.0
    dash_speed_multiplier: float = 1.5

    def __post_init__(self):
        for value in (
            self.shockwave_radius,
            self.dash_speed_multiplier,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid special ability configuration")


SPECIAL_ABILITIES = frozenset(
    {
        BirdAbility.SHOCKWAVE,
        BirdAbility.TARGETED_DASH,
    }
)


def predict_extended_ability(
    projectile: Projectile,
    ability: BirdAbility,
    activation_time: float | None = None,
    config: AbilityPredictionConfig | None = None,
    *,
    special_config: SpecialAbilityConfig | None = None,
    target: Point | None = None,
) -> AbilityPrediction:
    if activation_time is None or ability not in SPECIAL_ABILITIES:
        return predict_ability(
            projectile,
            ability,
            activation_time,
            config=config,
        )

    if not isfinite(activation_time) or activation_time < 0:
        raise ValueError("Invalid activation time")

    special_config = special_config or SpecialAbilityConfig()

    position = projectile.position_at(activation_time)
    velocity = projectile.velocity_at(activation_time)

    if ability == BirdAbility.SHOCKWAVE:
        effect = AreaEffect(
            ability=ability,
            center=position,
            radius=special_config.shockwave_radius,
            time=activation_time,
        )

        return AbilityPrediction(
            ability=ability,
            initial=projectile,
            activation_time=activation_time,
            branches=(),
            effects=(effect,),
        )

    if target is None:
        raise ValueError("Targeted dash requires a target point")

    if not isinstance(target, Point):
        raise TypeError("Invalid target point")

    dx = target.x - position.x
    dy = target.y - position.y

    distance = hypot(dx, dy)

    if distance <= 1e-8:
        raise ValueError("Dash target coincides with activation position")

    speed = hypot(velocity.x, velocity.y) * special_config.dash_speed_multiplier

    if speed <= 1e-8:
        raise ValueError("Dash requires positive flight speed")

    redirected_velocity = Point(
        speed * dx / distance,
        speed * dy / distance,
    )

    redirected = Projectile(
        origin=position,
        velocity=redirected_velocity,
        gravity=projectile.gravity,
    )

    branch = FlightBranch(
        projectile=redirected,
        start_time=activation_time,
        label="targeted_dash",
    )

    return AbilityPrediction(
        ability=ability,
        initial=projectile,
        activation_time=activation_time,
        branches=(branch,),
    )
