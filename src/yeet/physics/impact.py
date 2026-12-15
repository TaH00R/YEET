from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class ImpactResult:
    incoming_energy: float
    incoming_momentum: float
    impulse: float
    projectile_velocity: float
    target_velocity: float
    dissipated_energy: float
    transferred_energy: float


def solve_impact(
    projectile_mass: float,
    target_mass: float,
    impact_speed: float,
    restitution: float,
) -> ImpactResult:
    for mass in (projectile_mass, target_mass):
        if not isfinite(mass) or mass <= 0:
            raise ValueError("Invalid mass")

    if not isfinite(impact_speed) or impact_speed < 0:
        raise ValueError("Invalid impact speed")

    if not isfinite(restitution) or not 0 <= restitution <= 1:
        raise ValueError("Invalid restitution")

    incoming_energy = 0.5 * projectile_mass * impact_speed**2

    incoming_momentum = projectile_mass * impact_speed

    impulse = (1 + restitution) * impact_speed / (1 / projectile_mass + 1 / target_mass)

    projectile_velocity = impact_speed - impulse / projectile_mass

    target_velocity = impulse / target_mass

    projectile_energy = 0.5 * projectile_mass * projectile_velocity**2

    transferred_energy = 0.5 * target_mass * target_velocity**2

    dissipated_energy = max(
        0.0,
        incoming_energy - projectile_energy - transferred_energy,
    )

    return ImpactResult(
        incoming_energy=incoming_energy,
        incoming_momentum=incoming_momentum,
        impulse=impulse,
        projectile_velocity=projectile_velocity,
        target_velocity=target_velocity,
        dissipated_energy=dissipated_energy,
        transferred_energy=transferred_energy,
    )
