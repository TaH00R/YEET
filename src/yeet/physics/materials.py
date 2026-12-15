from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from yeet.world.entities import Material


@dataclass(frozen=True, slots=True)
class MaterialProperties:
    density: float
    strength: float
    restitution: float
    destructible: bool = True
    explosive: bool = False

    def __post_init__(self):
        if not isfinite(self.density) or self.density <= 0:
            raise ValueError("Invalid material density")

        if not isfinite(self.strength) or self.strength <= 0:
            raise ValueError("Invalid material strength")

        if not isfinite(self.restitution) or not 0 <= self.restitution <= 1:
            raise ValueError("Invalid restitution")


MATERIAL_PROPERTIES = MappingProxyType(
    {
        Material.ICE: MaterialProperties(0.6, 0.4, 0.25),
        Material.WOOD: MaterialProperties(1.0, 1.0, 0.30),
        Material.STONE: MaterialProperties(2.5, 3.0, 0.15),
        Material.TNT: MaterialProperties(0.8, 0.2, 0.10, explosive=True),
        Material.TERRAIN: MaterialProperties(5.0, 10.0, 0.10, destructible=False),
        Material.UNKNOWN: MaterialProperties(1.0, 1.5, 0.20),
    }
)


def properties_for(
    material: Material,
) -> MaterialProperties:
    if not isinstance(material, Material):
        raise TypeError("Invalid material")

    return MATERIAL_PROPERTIES[material]


def estimate_mass(
    material: Material,
    area: float,
    reference_area: float = 100.0,
) -> float:
    if not isfinite(area) or area <= 0:
        raise ValueError("Invalid area")

    if not isfinite(reference_area) or reference_area <= 0:
        raise ValueError("Invalid reference area")

    properties = properties_for(material)

    return properties.density * area / reference_area
