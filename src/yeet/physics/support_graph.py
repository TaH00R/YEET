from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from yeet.world.entities import Block, Material, Pig
from yeet.world.geometry import BoundingBox


@dataclass(frozen=True, slots=True)
class SupportConfig:
    vertical_tolerance: float = 5.0
    minimum_overlap: float = 2.0

    def __post_init__(self):
        if not isfinite(self.vertical_tolerance) or self.vertical_tolerance < 0:
            raise ValueError("Invalid vertical tolerance")

        if not isfinite(self.minimum_overlap) or self.minimum_overlap <= 0:
            raise ValueError("Invalid minimum overlap")


@dataclass(frozen=True, slots=True)
class SupportGraph:
    entities: Mapping[int, Block | Pig]
    supports: Mapping[int, frozenset[int]]
    supported_by: Mapping[int, frozenset[int]]
    grounded: frozenset[int]
    indestructible: frozenset[int]

    def reachable(
        self,
        removed: Iterable[int] = (),
    ) -> frozenset[int]:
        removed = frozenset(removed)

        if removed - self.entities.keys():
            raise ValueError("Unknown entity ID")

        if removed & self.indestructible:
            raise ValueError("Cannot remove terrain")

        visited = set(self.grounded - removed)
        queue = deque(sorted(visited))

        while queue:
            current = queue.popleft()

            for neighbor in self.supports[current]:
                if neighbor in removed or neighbor in visited:
                    continue

                visited.add(neighbor)
                queue.append(neighbor)

        return frozenset(visited)

    def unsupported_after_removal(
        self,
        removed: Iterable[int],
    ) -> frozenset[int]:
        removed = frozenset(removed)

        before = self.reachable()
        after = self.reachable(removed)

        return before - after - removed


def horizontal_overlap(
    first: BoundingBox,
    second: BoundingBox,
) -> float:
    return max(
        0,
        min(first.right, second.right) - max(first.x, second.x),
    )


def provides_support(
    lower: BoundingBox,
    upper: BoundingBox,
    config: SupportConfig = SupportConfig(),
) -> bool:
    if lower.center.y <= upper.center.y:
        return False

    gap = lower.y - upper.bottom

    if abs(gap) > config.vertical_tolerance:
        return False

    return horizontal_overlap(lower, upper) >= config.minimum_overlap


def build_support_graph(
    blocks: Sequence[Block],
    pigs: Sequence[Pig],
    ground_y: float,
    config: SupportConfig = SupportConfig(),
) -> SupportGraph:
    if not isfinite(ground_y):
        raise ValueError("Invalid ground position")

    objects = (*blocks, *pigs)
    entities = {entity.id: entity for entity in objects}

    if len(entities) != len(objects):
        raise ValueError("Duplicate entity IDs")

    supports = {entity.id: set() for entity in objects}

    supported_by = {entity.id: set() for entity in objects}

    indestructible = {
        block.id for block in blocks if block.material == Material.TERRAIN
    }

    grounded = set(indestructible)

    for entity in objects:
        if abs(entity.bbox.bottom - ground_y) <= config.vertical_tolerance:
            grounded.add(entity.id)

    for lower in blocks:
        for upper in objects:
            if lower.id == upper.id:
                continue

            if upper.id in indestructible:
                continue

            if not provides_support(
                lower.bbox,
                upper.bbox,
                config,
            ):
                continue

            supports[lower.id].add(upper.id)
            supported_by[upper.id].add(lower.id)

    return SupportGraph(
        entities=MappingProxyType(entities),
        supports=MappingProxyType(
            {key: frozenset(value) for key, value in supports.items()}
        ),
        supported_by=MappingProxyType(
            {key: frozenset(value) for key, value in supported_by.items()}
        ),
        grounded=frozenset(grounded),
        indestructible=frozenset(indestructible),
    )
