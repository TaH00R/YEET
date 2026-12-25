from dataclasses import dataclass
from math import isfinite

from yeet.world.abilities import BirdSpecies


@dataclass(frozen=True, slots=True)
class ProjectileMassConfig:
    reference_mass: float = 10.0
    reference_radius: float = 14.0
    minimum_ratio: float = 0.25
    maximum_ratio: float = 4.0
    species_density: tuple[tuple[BirdSpecies, float], ...] = ()

    def __post_init__(self):
        for value in (
            self.reference_mass,
            self.reference_radius,
            self.minimum_ratio,
            self.maximum_ratio,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid mass configuration")

        if not self.minimum_ratio <= 1.0 <= self.maximum_ratio:
            raise ValueError("Invalid mass ratio bounds")

        seen: set[BirdSpecies] = set()

        for species, density in self.species_density:
            if not isinstance(species, BirdSpecies):
                raise TypeError("Invalid bird species")

            if species == BirdSpecies.UNKNOWN:
                raise ValueError("Cannot calibrate unknown species")

            if species in seen:
                raise ValueError("Duplicate species density")

            if not isfinite(density) or density <= 0:
                raise ValueError("Invalid species density")

            seen.add(species)


DEFAULT_PROJECTILE_MASS_CONFIG = ProjectileMassConfig()


def estimate_projectile_mass(
    species: BirdSpecies,
    radius: float,
    config: ProjectileMassConfig = DEFAULT_PROJECTILE_MASS_CONFIG,
) -> float:
    if not isinstance(species, BirdSpecies):
        raise TypeError("Invalid bird species")

    if not isfinite(radius) or radius <= 0:
        raise ValueError("Invalid projectile radius")

    if species == BirdSpecies.UNKNOWN:
        return config.reference_mass

    density = dict(config.species_density).get(
        species,
        1.0,
    )

    area_ratio = (radius / config.reference_radius) ** 2

    ratio = area_ratio * density

    bounded_ratio = max(
        config.minimum_ratio,
        min(config.maximum_ratio, ratio),
    )

    return config.reference_mass * bounded_ratio
