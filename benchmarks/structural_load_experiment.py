from time import perf_counter_ns

from yeet.physics.structural_load import analyze_loads
from yeet.physics.support_graph import build_support_graph
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
)
from yeet.world.geometry import BoundingBox


def make_block(
    identifier,
    x,
    y,
    width,
    height,
    material=Material.WOOD,
):
    bbox = BoundingBox(x, y, width, height)

    return Block(
        observation=EntityObservation(
            identifier,
            bbox.center,
            bbox,
            1.0,
        ),
        material=material,
        shape=ObjectShape.RECTANGLE,
    )


def main():
    for material in (
        Material.ICE,
        Material.WOOD,
        Material.STONE,
    ):
        print(f"\n========== {material.value.upper()} ==========")

        for x in (0, 20, 35, 50, 70):
            blocks = [
                make_block(1, 40, 100, 20, 100),
                make_block(2, 0, 80, 100, 20),
                make_block(
                    3,
                    x,
                    0,
                    30,
                    80,
                    material,
                ),
            ]

            graph = build_support_graph(
                blocks,
                [],
                ground_y=200,
            )

            start = perf_counter_ns()
            result = analyze_loads(graph)
            elapsed = perf_counter_ns() - start

            platform = result.entities[2]

            state = "STABLE" if platform.stable else "UNSTABLE"

            print(
                f"Load x: {x:3d} | "
                f"Mass: {platform.total_mass:6.2f} | "
                f"COM: {platform.center_of_mass:6.2f} | "
                f"{state:8s} | "
                f"{elapsed / 1000:.2f} us"
            )


if __name__ == "__main__":
    main()
