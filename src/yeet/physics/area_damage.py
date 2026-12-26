from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from yeet.physics.damage import DamageConfig
from yeet.physics.materials import properties_for
from yeet.physics.pig_damage import (
    DEFAULT_PIG_DAMAGE_CONFIG,
    PIG_PROPERTIES,
)
from yeet.physics.support_graph import SupportGraph
from yeet.world.abilities import BirdAbility
from yeet.world.entities import Block, Pig


@dataclass(frozen=True, slots=True)
class AreaDamageConfig:
    explosion_budget: float = 0.0
    shockwave_budget: float = 0.0
    egg_drop_budget: float = 0.0

    def __post_init__(self):
        for value in (
            self.explosion_budget,
            self.shockwave_budget,
            self.egg_drop_budget,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid area damage budget")

    def budget_for(self, ability: BirdAbility) -> float:
        if ability == BirdAbility.EXPLODE:
            return self.explosion_budget

        if ability == BirdAbility.SHOCKWAVE:
            return self.shockwave_budget

        if ability == BirdAbility.EGG_DROP:
            return self.egg_drop_budget

        return 0.0


@dataclass(frozen=True, slots=True)
class AreaDamageTarget:
    target_id: int
    influence: float
    allocated_damage: float
    resistance: float
    damage_ratio: float
    is_pig: bool
    eligible_for_reward: bool

    @property
    def threshold_exceeded(self) -> bool:
        return self.damage_ratio >= 1.0

    @property
    def credit_fraction(self) -> float:
        if not self.eligible_for_reward:
            return 0.0

        return min(1.0, self.damage_ratio)


@dataclass(frozen=True, slots=True)
class AreaDamageResult:
    ability: BirdAbility
    budget: float
    targets: tuple[AreaDamageTarget, ...]

    @property
    def allocated_damage(self) -> float:
        return sum(target.allocated_damage for target in self.targets)

    @property
    def remaining_budget(self) -> float:
        return max(
            0.0,
            self.budget - self.allocated_damage,
        )

    @property
    def estimated_pig_credit(self) -> float:
        return sum(target.credit_fraction for target in self.targets if target.is_pig)

    @property
    def estimated_block_credit(self) -> float:
        return sum(
            target.credit_fraction for target in self.targets if not target.is_pig
        )


def resistance_for(
    entity: Block | Pig,
) -> float | None:
    area = entity.bbox.width * entity.bbox.height

    if isinstance(entity, Pig):
        properties = PIG_PROPERTIES[entity.variant]
        config = DEFAULT_PIG_DAMAGE_CONFIG

        return (
            config.reference_break_energy
            * properties.resistance
            * area
            / config.reference_area
        )

    properties = properties_for(entity.material)

    if not properties.destructible:
        return None

    config = DamageConfig()

    return (
        config.reference_break_energy
        * properties.strength
        * area
        / config.reference_area
    )


def estimate_area_damage(
    graph: SupportGraph,
    ability: BirdAbility,
    influences: Iterable[tuple[int, float]],
    config: AreaDamageConfig = AreaDamageConfig(),
    *,
    excluded: frozenset[int] = frozenset(),
) -> AreaDamageResult:
    budget = config.budget_for(ability)

    candidates: list[tuple[int, float, float, bool]] = []

    seen: set[int] = set()

    for identifier, influence in influences:
        if identifier in seen:
            raise ValueError("Duplicate influence target")

        seen.add(identifier)

        if identifier not in graph.entities:
            raise ValueError("Unknown influence target")

        if not isfinite(influence) or not 0 <= influence <= 1:
            raise ValueError("Invalid influence")

        if influence == 0 or identifier in graph.indestructible:
            continue

        entity = graph.entities[identifier]

        resistance = resistance_for(entity)

        if resistance is None:
            continue

        candidates.append(
            (
                identifier,
                influence,
                resistance,
                isinstance(entity, Pig),
            )
        )

    if budget == 0:
        return AreaDamageResult(
            ability=ability,
            budget=budget,
            targets=(),
        )

    normalization = max(
        1.0,
        sum(influence for _, influence, _, _ in candidates),
    )

    targets = []

    for identifier, influence, resistance, is_pig in candidates:
        allocated = budget * (influence / normalization)

        targets.append(
            AreaDamageTarget(
                target_id=identifier,
                influence=influence,
                allocated_damage=allocated,
                resistance=resistance,
                damage_ratio=allocated / resistance,
                is_pig=is_pig,
                eligible_for_reward=identifier not in excluded,
            )
        )

    return AreaDamageResult(
        ability=ability,
        budget=budget,
        targets=tuple(
            sorted(
                targets,
                key=lambda target: target.target_id,
            )
        ),
    )
