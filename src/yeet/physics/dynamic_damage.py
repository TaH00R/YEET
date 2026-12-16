from dataclasses import dataclass
from math import isfinite

from yeet.physics.damage import predict_damage
from yeet.physics.materials import properties_for
from yeet.physics.pig_damage import predict_pig_damage
from yeet.world.entities import Block, Pig


@dataclass(frozen=True, slots=True)
class DynamicDamageConfig:
    minimum_impact_speed: float = 40.0
    minimum_impulse: float = 10.0

    def __post_init__(self):
        for value in (
            self.minimum_impact_speed,
            self.minimum_impulse,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid damage threshold")


@dataclass(frozen=True, slots=True)
class DynamicDamageEvent:
    source_id: int
    target_id: int
    time: float
    impact_speed: float
    impulse: float
    destroyed: bool
    eliminated: bool
    detonated: bool

    @property
    def removed(self):
        return self.destroyed or self.eliminated


def significant_collision(event, config):
    return (
        event.approach_speed >= config.minimum_impact_speed
        and event.normal_impulse >= config.minimum_impulse
        and event.approach_speed > 0
        and event.normal_impulse > 0
    )


def strongest_collisions(events, config):
    selected = {}

    for event in events:
        if not significant_collision(event, config):
            continue

        pair = tuple(sorted((event.first_id, event.second_id)))

        previous = selected.get(pair)

        if previous is None or (
            event.approach_speed,
            event.normal_impulse,
        ) > (
            previous.approach_speed,
            previous.normal_impulse,
        ):
            selected[pair] = event

    return tuple(selected[pair] for pair in sorted(selected))


def evaluate_dynamic_damage(
    entity,
    source_id,
    source_mass,
    event,
):
    if not isfinite(source_mass) or source_mass <= 0:
        raise ValueError("Invalid source mass")

    destroyed = False
    eliminated = False
    detonated = False

    if isinstance(entity, Pig):
        result = predict_pig_damage(
            entity,
            source_mass,
            event.approach_speed,
        )

        eliminated = result.eliminated

    elif isinstance(entity, Block):
        if not properties_for(entity.material).destructible:
            return None

        result = predict_damage(
            material=entity.material,
            target_area=(entity.bbox.width * entity.bbox.height),
            projectile_mass=source_mass,
            impact_speed=event.approach_speed,
        )

        destroyed = result.destroyed
        detonated = result.detonated

    else:
        return None

    return DynamicDamageEvent(
        source_id=source_id,
        target_id=entity.id,
        time=event.time,
        impact_speed=event.approach_speed,
        impulse=event.normal_impulse,
        destroyed=destroyed,
        eliminated=eliminated,
        detonated=detonated,
    )
