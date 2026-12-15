from time import perf_counter_ns

from yeet.physics.destruction import simulate_destruction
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
    blocks = [
        Block(
            observation(1, 0, 100, 60, 200),
            Material.WOOD,
            ObjectShape.RECTANGLE,
        ),
        Block(
            observation(2, 0, 80, 100, 20),
            Material.STONE,
            ObjectShape.RECTANGLE,
        ),
    ]

    pigs = [
        Pig(observation(3, 70, 280, 20, 20)),
    ]

    graph = build_support_graph(
        blocks,
        pigs,
        ground_y=300,
    )

    for speed in (100, 200, 400, 800, 1200, 2000):
        start = perf_counter_ns()

        result = simulate_destruction(
            graph,
            target_id=1,
            projectile_mass=10,
            impact_speed=speed,
            ground_y=300,
            gravity=233.456866,
        )

        elapsed = perf_counter_ns() - start

        print(f"\n========== {speed} PX/S ==========")
        print(f"Destroyed: {sorted(result.destroyed_blocks)}")
        print(f"Fallen blocks: {sorted(result.fallen_blocks)}")
        print(f"Fallen pigs: {sorted(result.fallen_pigs)}")
        print(f"Eliminated: {sorted(result.eliminated_pigs)}")
        print(f"Secondary impacts: {len(result.secondary_impacts)}")
        print(f"Chain reaction rounds: {result.rounds}")
        print(f"Reward: {result.reward:.0f}")
        print(f"Duration: {elapsed / 1000:.2f} us")


if __name__ == "__main__":
    main()
