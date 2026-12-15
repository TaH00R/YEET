from dataclasses import dataclass
from math import isfinite

from yeet.physics.impact import (
    ImpactResult,
    solve_impact,
)
from yeet.physics.materials import (
    estimate_mass,
    properties_for,
)
from yeet.world.entities import Material


@dataclass(frozen=True, slots=True)
class DamageConfig:
    reference_area: float = 100.0
    reference_break_energy: float = 10000.0
    damage_efficiency: float = 0.5

    def __post_init__(self):
        for value in (
            self.reference_area,
            self.reference_break_energy,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid reference value")

        if not isfinite(self.damage_efficiency) or not 0 <= self.damage_efficiency <= 1:
            raise ValueError("Invalid damage efficiency")


@dataclass(frozen=True, slots=True)
class DamageResult:
    material: Material
    target_mass: float
    break_energy: float
    damage_energy: float
    damage_ratio: float
    destroyed: bool
    detonated: bool
    impact: ImpactResult


def predict_damage(
    material: Material,
    target_area: float,
    projectile_mass: float,
    impact_speed: float,
    config: DamageConfig = DamageConfig(),
) -> DamageResult:
    properties = properties_for(material)

    target_mass = estimate_mass(
        material,
        target_area,
        config.reference_area,
    )

    impact = solve_impact(
        projectile_mass,
        target_mass,
        impact_speed,
        properties.restitution,
    )

    break_energy = (
        config.reference_break_energy
        * properties.strength
        * target_area
        / config.reference_area
    )

    damage_energy = impact.dissipated_energy * config.damage_efficiency

    if properties.destructible:
        damage_ratio = damage_energy / break_energy
        destroyed = damage_ratio >= 1
    else:
        damage_ratio = 0.0
        destroyed = False

    return DamageResult(
        material=material,
        target_mass=target_mass,
        break_energy=break_energy,
        damage_energy=damage_energy,
        damage_ratio=damage_ratio,
        destroyed=destroyed,
        detonated=destroyed and properties.explosive,
        impact=impact,
    )
