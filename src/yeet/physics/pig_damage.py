from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from yeet.physics.impact import ImpactResult, solve_impact
from yeet.world.entities import Pig, PigVariant


@dataclass(frozen=True, slots=True)
class PigProperties:
    density: float
    resistance: float
    restitution: float


PIG_PROPERTIES = MappingProxyType(
    {
        PigVariant.SMALL: PigProperties(0.8, 0.65, 0.2),
        PigVariant.MEDIUM: PigProperties(1.0, 1.0, 0.2),
        PigVariant.LARGE: PigProperties(1.1, 1.4, 0.2),
        PigVariant.HELMETED: PigProperties(1.3, 2.5, 0.15),
        PigVariant.KING: PigProperties(1.2, 3.0, 0.15),
        PigVariant.UNKNOWN: PigProperties(1.0, 1.0, 0.2),
    }
)


@dataclass(frozen=True, slots=True)
class PigDamageConfig:
    reference_area: float = 100.0
    reference_break_energy: float = 4000.0
    damage_efficiency: float = 0.7

    def __post_init__(self):
        for value in (
            self.reference_area,
            self.reference_break_energy,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid reference value")

        if not isfinite(self.damage_efficiency) or not 0 <= self.damage_efficiency <= 1:
            raise ValueError("Invalid damage efficiency")


DEFAULT_PIG_DAMAGE_CONFIG = PigDamageConfig()


@dataclass(frozen=True, slots=True)
class PigDamageResult:
    pig_id: int
    variant: PigVariant
    mass: float
    resistance_energy: float
    damage_energy: float
    damage_ratio: float
    eliminated: bool
    impact: ImpactResult


def predict_pig_damage(
    pig: Pig,
    projectile_mass: float,
    impact_speed: float,
    config: PigDamageConfig = DEFAULT_PIG_DAMAGE_CONFIG,
) -> PigDamageResult:
    properties = PIG_PROPERTIES[pig.variant]

    area = pig.bbox.width * pig.bbox.height
    normalized_area = area / config.reference_area

    mass = properties.density * normalized_area

    resistance = config.reference_break_energy * properties.resistance * normalized_area

    impact = solve_impact(
        projectile_mass,
        mass,
        impact_speed,
        properties.restitution,
    )

    damage = impact.dissipated_energy * config.damage_efficiency

    ratio = damage / resistance

    return PigDamageResult(
        pig_id=pig.id,
        variant=pig.variant,
        mass=mass,
        resistance_energy=resistance,
        damage_energy=damage,
        damage_ratio=ratio,
        eliminated=ratio >= 1,
        impact=impact,
    )
