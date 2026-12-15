from time import perf_counter_ns

from yeet.physics.structural_analysis import (
    rank_structural_targets,
)
from yeet.physics.support_graph import build_support_graph
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
)
from yeet.world.geometry import BoundingBox


def observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def main():
    for count in (10, 25, 50, 100, 250):
        ground_y = 10000

        blocks = [
            Block(
                observation(
                    index + 1,
                    0,
                    ground_y - (index + 1) * 20,
                    30,
                    20,
                ),
                Material.WOOD,
                ObjectShape.RECTANGLE,
            )
            for index in range(count)
        ]

        pig = Pig(
            observation(
                count + 1,
                5,
                ground_y - count * 20 - 20,
                20,
                20,
            )
        )

        start = perf_counter_ns()

        graph = build_support_graph(
            blocks,
            [pig],
            ground_y,
        )

        build_time = perf_counter_ns() - start

        start = perf_counter_ns()

        ranked = rank_structural_targets(graph)

        analysis_time = perf_counter_ns() - start

        edges = sum(len(value) for value in graph.supports.values())

        best = ranked[0]

        print(f"\n========== {count} BLOCKS ==========")
        print(f"Nodes: {len(graph.entities)}")
        print(f"Edges: {edges}")
        print(f"Grounded: {len(graph.grounded)}")
        print(f"Graph build: {build_time / 1e6:.3f} ms")
        print(f"Target ranking: {analysis_time / 1e6:.3f} ms")
        print(f"Best target: {best.target_id}")
        print(f"Structural value: {best.structural_value}")
        print(f"Affected blocks: {len(best.unsupported_blocks)}")
        print(f"Affected pigs: {len(best.unsupported_pigs)}")


if __name__ == "__main__":
    main()
