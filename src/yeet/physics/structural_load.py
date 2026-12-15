from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from yeet.physics.materials import estimate_mass
from yeet.physics.stability import SupportRegion
from yeet.physics.support_graph import SupportGraph
from yeet.world.entities import Block


@dataclass(frozen=True, slots=True)
class LoadConfig:
    reference_area: float = 100.0
    pig_density: float = 1.0
    horizontal_tolerance: float = 1.0

    def __post_init__(self):
        for value in (
            self.reference_area,
            self.pig_density,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid mass configuration")

        if not isfinite(self.horizontal_tolerance) or self.horizontal_tolerance < 0:
            raise ValueError("Invalid stability tolerance")


@dataclass(frozen=True, slots=True)
class AppliedLoad:
    mass: float
    position: float

    def __post_init__(self):
        if not isfinite(self.mass) or self.mass < 0:
            raise ValueError("Invalid load mass")

        if not isfinite(self.position):
            raise ValueError("Invalid load position")

    @property
    def moment(self) -> float:
        return self.mass * self.position


@dataclass(frozen=True, slots=True)
class EntityLoad:
    entity_id: int
    own_mass: float
    carried_mass: float
    total_mass: float
    center_of_mass: float
    support_region: SupportRegion | None
    reactions: Mapping[int, AppliedLoad]
    stable: bool


@dataclass(frozen=True, slots=True)
class LoadAnalysis:
    entities: Mapping[int, EntityLoad]

    @property
    def unstable(self) -> frozenset[int]:
        return frozenset(
            identifier
            for identifier, result in self.entities.items()
            if not result.stable
        )


def entity_mass(
    graph: SupportGraph,
    entity_id: int,
    config: LoadConfig = LoadConfig(),
) -> float:
    entity = graph.entities[entity_id]
    bbox = entity.bbox
    area = bbox.width * bbox.height

    if isinstance(entity, Block):
        return estimate_mass(
            entity.material,
            area,
            config.reference_area,
        )

    return config.pig_density * area / config.reference_area


def _support_contacts(
    graph: SupportGraph,
    entity_id: int,
    active: set[int],
) -> list[tuple[int, float, float]]:
    bbox = graph.entities[entity_id].bbox
    contacts = []

    for identifier in sorted(graph.supported_by[entity_id] & active):
        lower = graph.entities[identifier].bbox

        left = max(bbox.x, lower.x)
        right = min(bbox.right, lower.right)

        if right > left:
            contacts.append((identifier, left, right))

    return contacts


def _distribute_load(
    contacts: list[tuple[int, float, float]],
    mass: float,
    center: float,
) -> dict[int, AppliedLoad]:
    if not contacts:
        return {}

    for identifier, left, right in contacts:
        if left <= center <= right:
            return {
                identifier: AppliedLoad(
                    mass,
                    center,
                )
            }

    left_contacts = [
        (right, identifier) for identifier, _, right in contacts if right < center
    ]

    right_contacts = [
        (left, identifier) for identifier, left, _ in contacts if left > center
    ]

    if not left_contacts:
        position, identifier = min(right_contacts)

        return {identifier: AppliedLoad(mass, position)}

    if not right_contacts:
        position, identifier = max(left_contacts)

        return {identifier: AppliedLoad(mass, position)}

    left_position, left_id = max(left_contacts)
    right_position, right_id = min(right_contacts)

    span = right_position - left_position

    left_mass = mass * (right_position - center) / span

    right_mass = mass - left_mass

    return {
        left_id: AppliedLoad(
            left_mass,
            left_position,
        ),
        right_id: AppliedLoad(
            right_mass,
            right_position,
        ),
    }


def analyze_loads(
    graph: SupportGraph,
    removed: Iterable[int] = (),
    config: LoadConfig = LoadConfig(),
) -> LoadAnalysis:
    removed = frozenset(removed)

    if removed - graph.entities.keys():
        raise ValueError("Unknown entity ID")

    if removed & graph.indestructible:
        raise ValueError("Cannot remove terrain")

    active = set(graph.entities) - removed

    incoming: dict[int, list[AppliedLoad]] = {identifier: [] for identifier in active}

    ordered = sorted(
        active,
        key=lambda identifier: (
            graph.entities[identifier].bbox.center.y,
            identifier,
        ),
    )

    results = {}

    for identifier in ordered:
        entity = graph.entities[identifier]
        bbox = entity.bbox

        own_mass = entity_mass(
            graph,
            identifier,
            config,
        )

        carried_mass = sum(load.mass for load in incoming[identifier])

        total_mass = own_mass + carried_mass

        total_moment = own_mass * bbox.center.x + sum(
            load.moment for load in incoming[identifier]
        )

        center = total_moment / total_mass

        grounded = identifier in graph.grounded

        contacts = _support_contacts(
            graph,
            identifier,
            active,
        )

        if grounded:
            region = SupportRegion(
                bbox.x,
                bbox.right,
            )
        elif contacts:
            region = SupportRegion(
                min(left for _, left, _ in contacts),
                max(right for _, _, right in contacts),
            )
        else:
            region = None

        stable = identifier in graph.indestructible or (
            region is not None
            and region.contains(
                center,
                config.horizontal_tolerance,
            )
        )

        reactions = {}

        if stable and not grounded and region is not None:
            reaction_center = min(
                region.maximum,
                max(region.minimum, center),
            )

            reactions = _distribute_load(
                contacts,
                total_mass,
                reaction_center,
            )

            for support_id, load in reactions.items():
                incoming[support_id].append(load)

        results[identifier] = EntityLoad(
            entity_id=identifier,
            own_mass=own_mass,
            carried_mass=carried_mass,
            total_mass=total_mass,
            center_of_mass=center,
            support_region=region,
            reactions=MappingProxyType(reactions),
            stable=stable,
        )

    return LoadAnalysis(entities=MappingProxyType(results))
