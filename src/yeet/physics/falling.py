from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite, sqrt

from yeet.physics.structural_load import entity_mass
from yeet.physics.support_graph import (
    SupportGraph,
    horizontal_overlap,
)


@dataclass(frozen=True, slots=True)
class FallingImpact:
    source_id: int
    target_id: int | None
    distance: float
    duration: float
    speed: float
    mass: float

    @property
    def kinetic_energy(self) -> float:
        return 0.5 * self.mass * self.speed**2

    @property
    def momentum(self) -> float:
        return self.mass * self.speed

    @property
    def hits_ground(self) -> bool:
        return self.target_id is None


def predict_falling_impact(
    graph: SupportGraph,
    source_id: int,
    active: Iterable[int],
    ground_y: float,
    gravity: float,
    minimum_overlap: float = 2.0,
) -> FallingImpact:
    if not isfinite(gravity) or gravity <= 0:
        raise ValueError("Invalid gravity")

    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    if not isfinite(minimum_overlap) or minimum_overlap <= 0:
        raise ValueError("Invalid minimum overlap")

    if source_id not in graph.entities:
        raise ValueError("Unknown source ID")

    if source_id in graph.indestructible:
        raise ValueError("Terrain cannot fall")

    active = frozenset(active)

    if active - graph.entities.keys():
        raise ValueError("Unknown active entity ID")

    source = graph.entities[source_id]
    bbox = source.bbox

    if ground_y < bbox.bottom:
        raise ValueError("Source is below ground")

    distance = ground_y - bbox.bottom
    target_id = None

    for identifier in sorted(active):
        if identifier == source_id:
            continue

        target = graph.entities[identifier]
        target_bbox = target.bbox

        if target_bbox.y < bbox.bottom:
            continue

        overlap = horizontal_overlap(
            bbox,
            target_bbox,
        )

        if overlap < minimum_overlap:
            continue

        gap = target_bbox.y - bbox.bottom

        if gap < distance:
            distance = gap
            target_id = identifier

    return FallingImpact(
        source_id=source_id,
        target_id=target_id,
        distance=distance,
        duration=sqrt(2 * distance / gravity),
        speed=sqrt(2 * gravity * distance),
        mass=entity_mass(graph, source_id),
    )
