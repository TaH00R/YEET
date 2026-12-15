from dataclasses import dataclass

from yeet.physics.stability import incremental_collapse
from yeet.physics.support_graph import SupportGraph
from yeet.world.entities import Block, Pig


@dataclass(frozen=True, slots=True)
class StructuralImpact:
    target_id: int
    unsupported_blocks: frozenset[int]
    unsupported_pigs: frozenset[int]

    @property
    def affected_count(self) -> int:
        return len(self.unsupported_blocks) + len(self.unsupported_pigs)

    @property
    def structural_value(self) -> int:
        return len(self.unsupported_blocks) + 10 * len(self.unsupported_pigs)


def analyze_removal(
    graph: SupportGraph,
    target_id: int,
) -> StructuralImpact:
    entity = graph.entities.get(target_id)

    if entity is None:
        raise ValueError("Unknown target ID")

    if not isinstance(entity, Block):
        raise TypeError("Target must be a block")

    unsupported = graph.unsupported_after_removal((target_id,))

    unsupported_blocks = frozenset(
        identifier
        for identifier in unsupported
        if isinstance(
            graph.entities[identifier],
            Block,
        )
    )

    unsupported_pigs = frozenset(
        identifier
        for identifier in unsupported
        if isinstance(
            graph.entities[identifier],
            Pig,
        )
    )

    return StructuralImpact(
        target_id=target_id,
        unsupported_blocks=unsupported_blocks,
        unsupported_pigs=unsupported_pigs,
    )


def rank_structural_targets(
    graph: SupportGraph,
) -> tuple[StructuralImpact, ...]:
    results = [
        analyze_removal(graph, identifier)
        for identifier, entity in graph.entities.items()
        if isinstance(entity, Block) and identifier not in graph.indestructible
    ]

    return tuple(
        sorted(
            results,
            key=lambda result: (
                -result.structural_value,
                -result.affected_count,
                result.target_id,
            ),
        )
    )


def analyze_stability_removal(
    graph: SupportGraph,
    target_id: int,
) -> StructuralImpact:
    entity = graph.entities.get(target_id)

    if entity is None:
        raise ValueError("Unknown target ID")

    if not isinstance(entity, Block):
        raise TypeError("Target must be a block")

    fallen = incremental_collapse(
        graph,
        (target_id,),
    )

    return StructuralImpact(
        target_id=target_id,
        unsupported_blocks=frozenset(
            identifier
            for identifier in fallen
            if isinstance(
                graph.entities[identifier],
                Block,
            )
        ),
        unsupported_pigs=frozenset(
            identifier
            for identifier in fallen
            if isinstance(
                graph.entities[identifier],
                Pig,
            )
        ),
    )


def rank_stability_targets(
    graph: SupportGraph,
) -> tuple[StructuralImpact, ...]:
    results = [
        analyze_stability_removal(
            graph,
            identifier,
        )
        for identifier, entity in graph.entities.items()
        if isinstance(entity, Block) and identifier not in graph.indestructible
    ]

    return tuple(
        sorted(
            results,
            key=lambda result: (
                -result.structural_value,
                -result.affected_count,
                result.target_id,
            ),
        )
    )
