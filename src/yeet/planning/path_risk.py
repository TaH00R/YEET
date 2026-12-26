from dataclasses import dataclass
from math import inf, isfinite
from types import MappingProxyType

from yeet.physics.collision import CollisionScene
from yeet.world.abilities import BirdSpecies
from yeet.world.entities import Material

BREAKABLE_ICE_THICKNESS = MappingProxyType(
    {BirdSpecies.BLUES: inf, BirdSpecies.MATILDA: 15.0}
)


@dataclass(frozen=True, slots=True)
class PathRiskConfig:
    clearance: float = 12.0
    approach_ratio: float = 3.0
    maximum_breakable_thickness: float = 40.0

    def __post_init__(self):
        for value in (
            self.clearance,
            self.approach_ratio,
            self.maximum_breakable_thickness,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid path risk configuration")


DEFAULT_PATH_RISK_CONFIG = PathRiskConfig()


def breakable_blocks(species, blocks):
    thickness = BREAKABLE_ICE_THICKNESS.get(species, 0.0)

    return frozenset(
        block.id
        for block in blocks
        if block.material is Material.ICE
        and min(block.bbox.width, block.bbox.height) <= thickness
    )


def grazes_obstacle(projectile, scene, duration, config=DEFAULT_PATH_RISK_CONFIG):
    if config.clearance == 0:
        return False

    impact = projectile.position_at(duration)
    radius = scene.radius + config.clearance

    contact = CollisionScene(scene.obstacles, radius).first_collision(
        projectile,
        duration,
    )

    return (
        contact is not None
        and contact.position.distance_to(impact) > config.approach_ratio * radius
    )


def penetrated_blocks(
    projectile,
    scene,
    duration,
    breakable,
    config=DEFAULT_PATH_RISK_CONFIG,
):
    crossed = []
    contacts = []
    thickness = 0.0

    for box in scene.obstacles:
        if int(box.identifier) not in breakable:
            continue

        contact = CollisionScene((box,), scene.radius).first_collision(
            projectile,
            duration,
        )

        if contact is None:
            continue

        contacts.append((contact.time, contact.position))
        crossed.append(int(box.identifier))
        thickness += min(box.width, box.height)

    if thickness > config.maximum_breakable_thickness:
        return frozenset()

    if contacts:
        first = min(contacts, key=lambda item: item[0])[1]
        last = max(contacts, key=lambda item: item[0])[1]

        if first.distance_to(last) > config.maximum_breakable_thickness:
            return frozenset()

    return frozenset(crossed)


def without_blocks(scene, identifiers):
    if not identifiers:
        return scene

    return CollisionScene(
        tuple(box for box in scene.obstacles if int(box.identifier) not in identifiers),
        scene.radius,
    )
