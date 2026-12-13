import argparse
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.physics import (
    minimum_launch_speed,
    solve_ballistic,
)
from yeet.world.geometry import Point


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--targets", type=int, default=10000)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--speed", type=float, default=40)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.targets < 1 or args.iterations < 1:
        parser.error("Counts must be positive")

    rng = Random(args.seed)
    origin = Point(0, 0)

    targets = tuple(
        Point(
            rng.uniform(1, 200),
            rng.uniform(-30, 100),
        )
        for _ in range(args.targets)
    )

    reachable = 0
    unreachable = 0
    solution_count = 0
    maximum_error = 0.0
    maximum_speed_error = 0.0
    minimum_speed_mismatches = 0

    for target in targets:
        solutions = solve_ballistic(
            origin,
            target,
            args.speed,
            args.gravity,
        )

        minimum = minimum_launch_speed(
            origin,
            target,
            args.gravity,
        )

        if bool(solutions) != (args.speed >= minimum):
            minimum_speed_mismatches += 1

        if solutions:
            reachable += 1
        else:
            unreachable += 1

        solution_count += len(solutions)

        for solution in solutions:
            maximum_error = max(
                maximum_error,
                solution.miss_distance,
            )

            maximum_speed_error = max(
                maximum_speed_error,
                abs(solution.speed - args.speed),
            )

    timings = []

    for _ in range(args.iterations):
        start = perf_counter_ns()

        for target in targets:
            solve_ballistic(
                origin,
                target,
                args.speed,
                args.gravity,
            )

        timings.append(perf_counter_ns() - start)

    latency = median(timings)

    print("========== BALLISTICS EXPERIMENT ==========")
    print(f"Targets:              {args.targets}")
    print(f"Launch speed:         {args.speed}")
    print(f"Gravity:              {args.gravity}")
    print(f"Reachable targets:    {reachable}")
    print(f"Unreachable targets:  {unreachable}")
    print(f"Total solutions:      {solution_count}")
    print(f"Maximum miss:         {maximum_error:.12e}")
    print(f"Maximum speed error:  {maximum_speed_error:.12e}")
    print(f"Reachability errors:  {minimum_speed_mismatches}")

    print("\n========== PERFORMANCE ==========")
    print(f"Median batch:         {latency / 1e6:.4f} ms")
    print(f"Latency per target:   {latency / args.targets / 1000:.4f} us")
    print(f"Targets/s:            {args.targets * 1e9 / latency:.2f}")

    target = Point(60, 10)

    print("\n========== EXAMPLE SHOT ==========")
    print(f"Target: {target}")
    print(f"Minimum speed: {minimum_launch_speed(origin, target, args.gravity):.6f}")

    solutions = solve_ballistic(
        origin,
        target,
        args.speed,
        args.gravity,
    )

    for index, solution in enumerate(solutions, start=1):
        print(f"\nSOLUTION {index}")
        print(f"Angle:        {solution.angle:.6f}")
        print(f"Speed:        {solution.speed:.6f}")
        print(f"Flight time:  {solution.flight_time:.6f}")
        print(f"Impact speed: {solution.impact_speed:.6f}")
        print(f"Miss:         {solution.miss_distance:.12e}")


if __name__ == "__main__":
    main()
