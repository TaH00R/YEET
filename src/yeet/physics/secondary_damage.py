from dataclasses import dataclass

from yeet.physics.damage import (
    DamageResult,
    predict_damage,
)
from yeet.physics.falling import FallingImpact
from yeet.physics.pig_damage import (
    PigDamageResult,
    predict_pig_damage,
)
from yeet.physics.support_graph import SupportGraph
from yeet.world.entities import Block, Pig


@dataclass(frozen=True, slots=True)
class SecondaryDamage:
    impact: FallingImpact
    damage: DamageResult | None = None
    pig_damage: PigDamageResult | None = None

    @property
    def destroyed(self) -> bool:
        return self.damage is not None and self.damage.destroyed

    @property
    def detonated(self) -> bool:
        return self.damage is not None and self.damage.detonated

    @property
    def eliminated(self) -> bool:
        return self.pig_damage is not None and self.pig_damage.eliminated

    @property
    def target_removed(self) -> bool:
        return self.destroyed or self.eliminated


def predict_secondary_damage(
    graph: SupportGraph,
    impact: FallingImpact,
) -> SecondaryDamage:
    if impact.target_id is None:
        return SecondaryDamage(impact=impact)

    target = graph.entities[impact.target_id]

    if impact.target_id in graph.indestructible:
        return SecondaryDamage(impact=impact)

    if isinstance(target, Pig):
        return SecondaryDamage(
            impact=impact,
            pig_damage=predict_pig_damage(
                target,
                impact.mass,
                impact.speed,
            ),
        )

    if isinstance(target, Block):
        area = target.bbox.width * target.bbox.height

        return SecondaryDamage(
            impact=impact,
            damage=predict_damage(
                material=target.material,
                target_area=area,
                projectile_mass=impact.mass,
                impact_speed=impact.speed,
            ),
        )

    return SecondaryDamage(impact=impact)
