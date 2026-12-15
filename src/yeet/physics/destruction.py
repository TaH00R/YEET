from dataclasses import dataclass
from math import isfinite

from yeet.physics.damage import predict_damage
from yeet.physics.falling import predict_falling_impact
from yeet.physics.loaded_collapse import predict_loaded_collapse
from yeet.physics.pig_damage import predict_pig_damage
from yeet.physics.secondary_damage import (
    SecondaryDamage,
    predict_secondary_damage,
)
from yeet.physics.support_graph import SupportGraph
from yeet.world.entities import Block, Pig


@dataclass(frozen=True, slots=True)
class DestructionResult:
    target_id: int
    destroyed_blocks: frozenset[int]
    eliminated_pigs: frozenset[int]
    fallen_blocks: frozenset[int]
    fallen_pigs: frozenset[int]
    detonated_blocks: frozenset[int]
    secondary_impacts: tuple[SecondaryDamage, ...]
    rounds: int

    @property
    def reward(self) -> float:
        return (
            5000 * len(self.eliminated_pigs)
            + 500 * len(self.destroyed_blocks)
            + 100 * len(self.fallen_blocks - self.destroyed_blocks)
            + 250 * len(self.fallen_pigs - self.eliminated_pigs)
        )


def simulate_destruction(
    graph: SupportGraph,
    target_id: int,
    projectile_mass: float,
    impact_speed: float,
    ground_y: float,
    gravity: float,
) -> DestructionResult:
    if target_id not in graph.entities:
        raise ValueError("Unknown target ID")

    if not isfinite(projectile_mass) or projectile_mass <= 0:
        raise ValueError("Invalid projectile mass")

    if not isfinite(impact_speed) or impact_speed < 0:
        raise ValueError("Invalid impact speed")

    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    destroyed: set[int] = set()
    eliminated: set[int] = set()
    fallen_blocks: set[int] = set()
    fallen_pigs: set[int] = set()
    detonated: set[int] = set()

    secondary_impacts: list[SecondaryDamage] = []

    target = graph.entities[target_id]
    rounds = 0

    baseline = predict_loaded_collapse(graph).fallen

    if isinstance(target, Block):
        if target_id not in graph.indestructible:
            damage = predict_damage(
                target.material,
                target.bbox.width * target.bbox.height,
                projectile_mass,
                impact_speed,
            )

            if damage.destroyed:
                destroyed.add(target_id)

            if damage.detonated:
                detonated.add(target_id)

    elif isinstance(target, Pig):
        damage = predict_pig_damage(
            target,
            projectile_mass,
            impact_speed,
        )

        if damage.eliminated:
            eliminated.add(target_id)

    while destroyed or eliminated:
        removed = destroyed | eliminated | fallen_blocks | fallen_pigs | baseline

        collapse = predict_loaded_collapse(
            graph,
            removed,
        )

        newly_fallen = collapse.fallen

        if not newly_fallen:
            break

        rounds += 1

        for identifier in newly_fallen:
            entity = graph.entities[identifier]

            if isinstance(entity, Block):
                fallen_blocks.add(identifier)
            elif isinstance(entity, Pig):
                fallen_pigs.add(identifier)

        active = set(graph.entities) - removed - newly_fallen

        sources = sorted(
            newly_fallen & fallen_blocks,
            key=lambda identifier: (
                -graph.entities[identifier].bbox.bottom,
                identifier,
            ),
        )

        for identifier in sources:
            impact = predict_falling_impact(
                graph,
                identifier,
                active,
                ground_y,
                gravity,
            )

            result = predict_secondary_damage(
                graph,
                impact,
            )

            secondary_impacts.append(result)

            hit = impact.target_id

            if hit is None:
                continue

            if result.destroyed:
                destroyed.add(hit)
                active.discard(hit)

            if result.eliminated:
                eliminated.add(hit)
                active.discard(hit)

            if result.detonated:
                detonated.add(hit)

    return DestructionResult(
        target_id=target_id,
        destroyed_blocks=frozenset(destroyed),
        eliminated_pigs=frozenset(eliminated),
        fallen_blocks=frozenset(fallen_blocks),
        fallen_pigs=frozenset(fallen_pigs),
        detonated_blocks=frozenset(detonated),
        secondary_impacts=tuple(secondary_impacts),
        rounds=rounds,
    )
