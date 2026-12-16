from dataclasses import dataclass

from yeet.physics.dynamic_damage import (
    DynamicDamageConfig,
    DynamicDamageEvent,
    evaluate_dynamic_damage,
    strongest_collisions,
)
from yeet.physics.simulation_state import SimulationResult


@dataclass(frozen=True, slots=True)
class DynamicDestructionResult:
    simulation: SimulationResult
    destroyed_blocks: frozenset[int]
    eliminated_pigs: frozenset[int]
    detonated_blocks: frozenset[int]
    damage_events: tuple[DynamicDamageEvent, ...]

    @property
    def reward(self):
        return 5000 * len(self.eliminated_pigs) + 500 * len(self.destroyed_blocks)

    @property
    def removed_ids(self):
        return self.destroyed_blocks | self.eliminated_pigs


class DynamicDestruction:
    def __init__(self, world, entities, config=None):
        self.world = world

        self.entities = dict(entities)

        self.config = config or DynamicDamageConfig()

        body_ids = {body.identifier for body in world.bodies}

        if self.entities.keys() - body_ids:
            raise ValueError("Entity has no simulation body")

        if any(identifier != entity.id for identifier, entity in self.entities.items()):
            raise ValueError("Entity identifier mismatch")

        self.destroyed_blocks = set()
        self.eliminated_pigs = set()
        self.detonated_blocks = set()
        self.damage_events = []

    def process_step(self, world, step):
        bodies = {body.identifier: body for body in world.bodies}

        removed = set()

        collisions = strongest_collisions(
            step.events,
            self.config,
        )

        for event in collisions:
            directions = (
                (event.first_id, event.second_id),
                (event.second_id, event.first_id),
            )

            for source_id, target_id in directions:
                source = bodies.get(source_id)
                target = bodies.get(target_id)

                entity = self.entities.get(target_id)

                if source is None or target is None or entity is None or target.static:
                    continue

                source_mass = target.mass if source.static else source.mass

                damage = evaluate_dynamic_damage(
                    entity,
                    source_id,
                    source_mass,
                    event,
                )

                if damage is None:
                    continue

                self.damage_events.append(damage)

                if damage.destroyed:
                    self.destroyed_blocks.add(target_id)

                if damage.eliminated:
                    self.eliminated_pigs.add(target_id)

                if damage.detonated:
                    self.detonated_blocks.add(target_id)

                if damage.removed:
                    removed.add(target_id)

        for identifier in sorted(removed):
            world.remove_body(identifier)

    def simulate(self, duration):
        simulation = self.world.simulate(
            duration,
            on_step=self.process_step,
        )

        return DynamicDestructionResult(
            simulation=simulation,
            destroyed_blocks=frozenset(self.destroyed_blocks),
            eliminated_pigs=frozenset(self.eliminated_pigs),
            detonated_blocks=frozenset(self.detonated_blocks),
            damage_events=tuple(self.damage_events),
        )
