from dataclasses import dataclass
from math import hypot, isfinite

from yeet.physics.projectile import Projectile
from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class AbilityPredictionConfig:
    dash_speed: float = 690.0
    split_kick_speed: float = 82.0
    split_spawn_offset: float = 12.0
    explosion_radius: float = 70.0
    egg_drop_speed: float = 140.0
    recoil_multiplier: float = 0.7
    recoil_lift: float = 100.0
    boomerang_multiplier: float = 1.0
    inflation_radius: float = 55.0
    bubble_radius: float = 45.0

    def __post_init__(self):
        for name in (
            "dash_speed",
            "split_kick_speed",
            "split_spawn_offset",
            "explosion_radius",
            "egg_drop_speed",
            "recoil_multiplier",
            "recoil_lift",
            "boomerang_multiplier",
            "inflation_radius",
            "bubble_radius",
        ):
            value = getattr(self, name)

            if not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid parameter: {name}")


@dataclass(frozen=True, slots=True)
class FlightBranch:
    projectile: Projectile
    start_time: float
    label: str

    def position_at(self, time):
        return self.projectile.position_at(time - self.start_time)

    def velocity_at(self, time):
        return self.projectile.velocity_at(time - self.start_time)


@dataclass(frozen=True, slots=True)
class AreaEffect:
    ability: BirdAbility
    center: Point
    radius: float
    time: float

    def __post_init__(self):
        if not isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Invalid effect radius")

        if not isfinite(self.time) or self.time < 0:
            raise ValueError("Invalid effect time")

    def contains(self, point):
        return self.center.distance_to(point) <= self.radius

    def influence_at(self, point):
        distance = self.center.distance_to(point)

        return max(
            0.0,
            1.0 - distance / self.radius,
        )


@dataclass(frozen=True, slots=True)
class ContactEffect:
    ability: BirdAbility
    radius: float
    earliest_time: float

    def __post_init__(self):
        if not isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Invalid contact radius")

        if not isfinite(self.earliest_time) or self.earliest_time < 0:
            raise ValueError("Invalid contact time")

    def at_contact(self, position, time):
        if not isfinite(time) or time < self.earliest_time:
            raise ValueError("Contact occurred before activation")

        return AreaEffect(
            ability=self.ability,
            center=position,
            radius=self.radius,
            time=time,
        )


@dataclass(frozen=True, slots=True)
class AbilityPrediction:
    ability: BirdAbility
    initial: Projectile
    activation_time: float | None
    branches: tuple[FlightBranch, ...]
    effects: tuple[AreaEffect, ...] = ()
    contact_effect: ContactEffect | None = None

    @property
    def activated(self):
        return self.activation_time is not None

    @property
    def branch_count(self):
        return len(self.branches)

    @property
    def effect_count(self):
        return len(self.effects)

    @property
    def requires_contact(self):
        return self.contact_effect is not None


def perpendicular_direction(velocity):
    speed = hypot(velocity.x, velocity.y)

    if speed <= 1e-8:
        return Point(0.0, 1.0)

    return Point(-velocity.y / speed, velocity.x / speed)


def offset_point(point, direction, amount):
    return Point(
        point.x + direction.x * amount,
        point.y + direction.y * amount,
    )


def scale_velocity(velocity, multiplier):
    return Point(
        velocity.x * multiplier,
        velocity.y * multiplier,
    )


def make_branch(
    position,
    velocity,
    gravity,
    activation_time,
    label,
):
    return FlightBranch(
        Projectile(
            position,
            velocity,
            gravity,
        ),
        activation_time,
        label,
    )


def predict_ability(
    projectile,
    ability,
    activation_time=None,
    config=None,
):
    if not isinstance(ability, BirdAbility):
        raise TypeError("Expected bird ability")

    config = config if config is not None else AbilityPredictionConfig()

    if activation_time is None:
        return AbilityPrediction(
            ability=ability,
            initial=projectile,
            activation_time=None,
            branches=(
                FlightBranch(
                    projectile,
                    0.0,
                    "ordinary",
                ),
            ),
        )

    if not isfinite(activation_time) or activation_time < 0:
        raise ValueError("Invalid activation time")

    position = projectile.position_at(activation_time)
    velocity = projectile.velocity_at(activation_time)
    gravity = projectile.gravity

    branches = ()
    effects = ()
    contact_effect = None

    if ability == BirdAbility.ACCELERATE:
        speed = hypot(velocity.x, velocity.y)

        boosted = scale_velocity(
            velocity,
            max(1.0, config.dash_speed / speed) if speed > 0 else 1.0,
        )

        branches = (
            make_branch(
                position,
                boosted,
                gravity,
                activation_time,
                "accelerated",
            ),
        )

    elif ability == BirdAbility.SPLIT:
        normal = perpendicular_direction(velocity)

        branches = tuple(
            make_branch(
                offset_point(position, normal, side * config.split_spawn_offset),
                offset_point(velocity, normal, side * config.split_kick_speed),
                gravity,
                activation_time,
                label,
            )
            for label, side in (
                ("lower", -1),
                ("center", 0),
                ("upper", 1),
            )
        )

    elif ability == BirdAbility.EXPLODE:
        effects = (
            AreaEffect(
                ability=ability,
                center=position,
                radius=config.explosion_radius,
                time=activation_time,
            ),
        )

    elif ability == BirdAbility.EGG_DROP:
        egg_velocity = Point(
            0.0,
            -config.egg_drop_speed,
        )

        recoil_velocity = Point(
            velocity.x * config.recoil_multiplier,
            config.recoil_lift,
        )

        branches = (
            make_branch(
                position,
                egg_velocity,
                gravity,
                activation_time,
                "egg",
            ),
            make_branch(
                position,
                recoil_velocity,
                gravity,
                activation_time,
                "recoil",
            ),
        )

    elif ability == BirdAbility.BOOMERANG:
        return_velocity = Point(
            -velocity.x * config.boomerang_multiplier,
            velocity.y,
        )

        branches = (
            make_branch(
                position,
                return_velocity,
                gravity,
                activation_time,
                "return",
            ),
        )

    elif ability == BirdAbility.INFLATE:
        effects = (
            AreaEffect(
                ability=ability,
                center=position,
                radius=config.inflation_radius,
                time=activation_time,
            ),
        )

    elif ability == BirdAbility.BUBBLE_LIFT:
        branches = (
            make_branch(
                position,
                velocity,
                gravity,
                activation_time,
                "bubble_carrier",
            ),
        )

        contact_effect = ContactEffect(
            ability=ability,
            radius=config.bubble_radius,
            earliest_time=activation_time,
        )

    else:
        raise ValueError(f"Activation model unavailable: {ability.value}")

    return AbilityPrediction(
        ability=ability,
        initial=projectile,
        activation_time=activation_time,
        branches=branches,
        effects=effects,
        contact_effect=contact_effect,
    )
