from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from yeet.physics.support_graph import SupportGraph


@dataclass(frozen=True, slots=True)
class StabilityConfig:
    horizontal_tolerance: float = 1.0

    def __post_init__(self):
        if not isfinite(self.horizontal_tolerance) or self.horizontal_tolerance < 0:
            raise ValueError("Invalid stability tolerance")


@dataclass(frozen=True, slots=True)
class SupportRegion:
    minimum: float
    maximum: float

    @property
    def width(self) -> float:
        return self.maximum - self.minimum

    def contains(
        self,
        position: float,
        tolerance: float = 0,
    ) -> bool:
        return self.minimum - tolerance <= position <= self.maximum + tolerance


@dataclass(frozen=True, slots=True)
class StabilityResult:
    entity_id: int
    center_of_mass: float
    support_region: SupportRegion | None
    stable: bool
    grounded: bool


@dataclass(frozen=True, slots=True)
class CollapseResult:
    removed: frozenset[int]
    stable: frozenset[int]
    fallen: frozenset[int]
    waves: tuple[frozenset[int], ...]

    @property
    def cascade_depth(self) -> int:
        return len(self.waves)


def support_region(
    graph: SupportGraph,
    entity_id: int,
    active: Iterable[int],
) -> SupportRegion | None:
    entity = graph.entities[entity_id]
    bbox = entity.bbox

    intervals = []

    for identifier in graph.supported_by[entity_id] & set(active):
        lower = graph.entities[identifier].bbox

        left = max(bbox.x, lower.x)
        right = min(bbox.right, lower.right)

        if right > left:
            intervals.append((left, right))

    if not intervals:
        return None

    return SupportRegion(
        minimum=min(left for left, _ in intervals),
        maximum=max(right for _, right in intervals),
    )


def evaluate_stability(
    graph: SupportGraph,
    entity_id: int,
    active: Iterable[int],
    config: StabilityConfig = StabilityConfig(),
) -> StabilityResult:
    entity = graph.entities[entity_id]
    center = entity.bbox.center.x
    grounded = entity_id in graph.grounded

    if grounded:
        region = SupportRegion(
            entity.bbox.x,
            entity.bbox.right,
        )
    else:
        region = support_region(
            graph,
            entity_id,
            active,
        )

    stable = region is not None and region.contains(
        center,
        config.horizontal_tolerance,
    )

    return StabilityResult(
        entity_id=entity_id,
        center_of_mass=center,
        support_region=region,
        stable=stable,
        grounded=grounded,
    )


def predict_collapse(
    graph: SupportGraph,
    removed: Iterable[int] = (),
    config: StabilityConfig = StabilityConfig(),
) -> CollapseResult:
    removed = frozenset(removed)

    if removed - graph.entities.keys():
        raise ValueError("Unknown entity ID")

    if removed & graph.indestructible:
        raise ValueError("Cannot remove terrain")

    active = set(graph.entities) - removed
    fallen = set()
    waves = []

    while active:
        unstable = frozenset(
            identifier
            for identifier in active
            if not evaluate_stability(
                graph,
                identifier,
                active,
                config,
            ).stable
        )

        if not unstable:
            break

        active.difference_update(unstable)
        fallen.update(unstable)
        waves.append(unstable)

    return CollapseResult(
        removed=removed,
        stable=frozenset(active),
        fallen=frozenset(fallen),
        waves=tuple(waves),
    )


def incremental_collapse(
    graph: SupportGraph,
    removed: Iterable[int],
    config: StabilityConfig = StabilityConfig(),
) -> frozenset[int]:
    removed = frozenset(removed)

    before = predict_collapse(
        graph,
        config=config,
    )

    after = predict_collapse(
        graph,
        removed,
        config,
    )

    return after.fallen - before.fallen - removed
