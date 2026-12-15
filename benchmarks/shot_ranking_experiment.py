from statistics import median
from time import perf_counter_ns

from yeet.physics.support_graph import build_support_graph
from yeet.planning.candidate import ShotCandidate
from yeet.planning.ranking import rank_shots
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


def make_graph():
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
        Pig(observation(4, 200, 280, 20, 20)),
    ]

    return build_support_graph(
        blocks,
        pigs,
        ground_y=300,
    )


def make_candidates(count):
    targets = (1, 2, 3, 4, None)

    return [
        ShotCandidate(
            candidate_id=index,
            pullback_distance=60,
            pullback_angle=30 + index % 60,
            projectile_mass=10,
            impact_speed=100 + (index * 37) % 1900,
            flight_time=1 + (index % 20) / 10,
            target_id=targets[index % len(targets)],
        )
        for index in range(count)
    ]


def main():
    graph = make_graph()

    for count in (10, 50, 100, 250, 500, 1000):
        candidates = make_candidates(count)
        durations = []

        rank_shots(
            graph,
            candidates,
            300,
            233.456866,
        )

        for _ in range(20):
            start = perf_counter_ns()

            result = rank_shots(
                graph,
                candidates,
                300,
                233.456866,
            )

            durations.append((perf_counter_ns() - start) / 1e6)

        elapsed = median(durations)
        best = result.best

        print(f"\n========== {count} CANDIDATES ==========")
        print(f"Evaluated: {result.evaluated_count}")
        print(f"Productive: {result.productive_count}")
        print(f"Median latency: {elapsed:.3f} ms")
        print(f"Throughput: {count * 1000 / elapsed:,.0f} shots/s")

        if best is not None:
            print(f"Best ID: {best.candidate.candidate_id}")
            print(f"Target: {best.candidate.target_id}")
            print(f"Speed: {best.candidate.impact_speed:.2f}")
            print(f"Pigs eliminated: {best.eliminated_pigs}")
            print(f"Blocks destroyed: {best.destroyed_blocks}")
            print(f"Reward: {best.reward:.2f}")
            print(f"Utility: {best.utility:.2f}")


if __name__ == "__main__":
    main()
