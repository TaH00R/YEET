from collections.abc import Iterable

from yeet.physics.stability import CollapseResult
from yeet.physics.structural_load import (
    LoadConfig,
    analyze_loads,
)
from yeet.physics.support_graph import SupportGraph

DEFAULT_LOAD_CONFIG = LoadConfig()


def predict_loaded_collapse(
    graph: SupportGraph,
    removed: Iterable[int] = (),
    config: LoadConfig = DEFAULT_LOAD_CONFIG,
) -> CollapseResult:
    removed = frozenset(removed)

    if removed - graph.entities.keys():
        raise ValueError("Unknown entity ID")

    if removed & graph.indestructible:
        raise ValueError("Cannot remove terrain")

    fallen: set[int] = set()
    waves: list[frozenset[int]] = []

    while True:
        analysis = analyze_loads(
            graph,
            removed | fallen,
            config,
        )

        unstable = analysis.unstable

        if not unstable:
            break

        fallen.update(unstable)
        waves.append(unstable)

    return CollapseResult(
        removed=removed,
        stable=frozenset(set(graph.entities) - removed - fallen),
        fallen=frozenset(fallen),
        waves=tuple(waves),
    )


def incremental_loaded_collapse(
    graph: SupportGraph,
    removed: Iterable[int],
    config: LoadConfig = DEFAULT_LOAD_CONFIG,
) -> frozenset[int]:
    removed = frozenset(removed)

    baseline = predict_loaded_collapse(
        graph,
        config=config,
    )

    result = predict_loaded_collapse(
        graph,
        removed,
        config=config,
    )

    return result.fallen - baseline.fallen - removed
