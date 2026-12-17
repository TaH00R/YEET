from math import inf, isfinite
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.vision.assignment import solve_assignment


def greedy(costs):
    candidates = sorted(
        (cost, i, j)
        for i, row in enumerate(costs)
        for j, cost in enumerate(row)
        if isfinite(cost)
    )

    rows = set()
    columns = set()

    matches = 0
    total_cost = 0.0

    for cost, i, j in candidates:
        if i in rows or j in columns:
            continue

        rows.add(i)
        columns.add(j)

        matches += 1
        total_cost += cost

    return matches, total_cost


def experiment(
    size=50,
    density=0.1,
    iterations=50,
):
    rng = Random(42)

    greedy_timings = []
    optimal_timings = []

    greedy_matches = 0
    optimal_matches = 0

    equal_cardinality = 0
    greedy_cost = 0.0
    optimal_cost = 0.0

    for _ in range(iterations):
        costs = [
            [
                rng.uniform(0.0, 10.0) if rng.random() < density else inf
                for _ in range(size)
            ]
            for _ in range(size)
        ]

        start = perf_counter_ns()

        count, cost = greedy(costs)

        greedy_timings.append((perf_counter_ns() - start) / 1e6)

        start = perf_counter_ns()

        result = solve_assignment(costs)

        optimal_timings.append((perf_counter_ns() - start) / 1e6)

        optimal_count = len(result.pairs)

        greedy_matches += count
        optimal_matches += optimal_count

        assert optimal_count >= count

        if optimal_count == count:
            equal_cardinality += 1

            greedy_cost += cost
            optimal_cost += result.total_cost

            assert result.total_cost <= cost + 1e-8

    print(f"Matrix: {size}x{size}")
    print(f"Valid edge density: {density:.0%}")
    print(f"Greedy matches: {greedy_matches}")
    print(f"Optimal matches: {optimal_matches}")

    print(f"Additional matches: {optimal_matches - greedy_matches}")

    print(f"Equal-cardinality cases: {equal_cardinality}/{iterations}")

    if greedy_cost > 0:
        improvement = (1.0 - optimal_cost / greedy_cost) * 100.0

        print(f"Equal-cardinality cost reduction: {improvement:.2f}%")

    print(f"Greedy median: {median(greedy_timings):.4f} ms")

    print(f"Optimal median: {median(optimal_timings):.4f} ms")

    print()


def main():
    print("========== ASSIGNMENT SCALING ==========")

    for size in (5, 10, 25, 50, 100, 200):
        experiment(
            size=size,
            density=0.1,
            iterations=30,
        )

    print("========== EDGE DENSITY ==========")

    for density in (
        0.02,
        0.05,
        0.1,
        0.25,
        0.5,
        0.75,
        1.0,
    ):
        experiment(
            size=50,
            density=density,
        )


if __name__ == "__main__":
    main()
