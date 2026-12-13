import argparse
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.physics.collision import (
    CollisionBox,
    first_collision,
    overlaps,
    trajectory_bounds,
)
from yeet.physics.projectile import Projectile
from yeet.world.geometry import Point


def generate_obstacles(count, seed):
    random = Random(seed)

    obstacles = []

    for index in range(count):
        x = random.uniform(-3000, 5000)
        y = random.uniform(-3000, 3000)

        width = random.uniform(5, 60)
        height = random.uniform(5, 100)

        obstacles.append(
            CollisionBox(
                str(index),
                Point(x, y),
                Point(
                    x + width,
                    y + height,
                ),
            )
        )

    return tuple(obstacles)


def generate_projectiles(count, seed):
    random = Random(seed)

    return tuple(
        Projectile.from_angle(
            Point(0, 0),
            random.uniform(250, 540),
            random.uniform(15, 75),
            233.456866,
        )
        for _ in range(count)
    )


def benchmark(
    projectiles,
    obstacles,
    iterations,
    broad_phase,
):
    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        results = tuple(
            first_collision(
                projectile,
                obstacles,
                duration=5,
                radius=10,
                broad_phase=broad_phase,
            )
            for projectile in projectiles
        )

        elapsed = perf_counter_ns() - start

        timings.append(elapsed / len(projectiles) / 1000)

    return median(timings), results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--queries",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.queries <= 0 or args.iterations <= 0:
        parser.error("Counts must be positive")

    projectiles = generate_projectiles(
        args.queries,
        42,
    )

    print("========== COLLISION BENCHMARK ==========")
    print(f"Queries: {args.queries}")
    print(f"Iterations: {args.iterations}")

    for count in (10, 100, 1000, 10000):
        obstacles = generate_obstacles(
            count,
            123,
        )

        bounds = tuple(
            trajectory_bounds(
                projectile,
                5,
            ).expanded(10 + 1e-8)
            for projectile in projectiles
        )

        candidates = sum(
            overlaps(bound, obstacle) for bound in bounds for obstacle in obstacles
        )

        total = count * len(projectiles)

        reference_time, reference = benchmark(
            projectiles,
            obstacles,
            args.iterations,
            False,
        )

        optimized_time, optimized = benchmark(
            projectiles,
            obstacles,
            args.iterations,
            True,
        )

        mismatches = sum(
            first != second
            for first, second in zip(
                reference,
                optimized,
                strict=True,
            )
        )

        collisions = sum(result is not None for result in optimized)

        print(f"\n========== {count} OBSTACLES ==========")
        print(f"Reference: {reference_time:.3f} us/query")
        print(f"Optimized: {optimized_time:.3f} us/query")
        print(f"Speedup: {reference_time / optimized_time:.2f}x")
        print(f"Optimized throughput: {1e6 / optimized_time:.2f} queries/sec")
        print(f"Broad-phase rejection: {1 - candidates / total:.2%}")
        print(f"Queries with collisions: {collisions}")
        print(f"Correctness mismatches: {mismatches}")

        if mismatches:
            raise RuntimeError("Broad-phase correctness failure")


if __name__ == "__main__":
    main()
