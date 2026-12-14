from dataclasses import dataclass
from random import Random
from statistics import median
from time import perf_counter_ns

from yeet.physics.collision import CollisionBox
from yeet.physics.launch_model import LaunchModel, LaunchModelKind
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.physics.trajectory_search import SearchConfig, search_trajectories
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    target: Point
    obstacles: tuple[CollisionBox, ...]


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower

    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def generate_obstacles(count):
    rng = Random(42)
    obstacles = []

    for index in range(count):
        x = rng.uniform(80, 380)
        y = rng.uniform(-40, 40)
        width = rng.uniform(8, 25)
        height = rng.uniform(10, 40)

        obstacles.append(
            CollisionBox(
                f"block-{index}",
                Point(x, y),
                Point(x + width, y + height),
            )
        )

    return tuple(obstacles)


def benchmark(scenario, config, iterations=50):
    launch_model = LaunchModel(
        LaunchModelKind.LINEAR,
        10,
        10,
    )

    position_model = LaunchPositionModel(
        (0, 0, 0),
        (0, 0, 0),
        60,
    )

    def run():
        return search_trajectories(
            scenario.target,
            launch_model,
            position_model,
            200,
            obstacles=scenario.obstacles,
            radius=5,
            config=config,
        )

    for _ in range(5):
        run()

    timings = []
    evaluated = 0
    reachable = 0
    result = None

    for _ in range(iterations):
        start = perf_counter_ns()
        result = run()
        elapsed = perf_counter_ns() - start

        timings.append(elapsed / 1e6)
        evaluated += result.evaluated
        reachable += int(result.reachable)

    throughput = evaluated / (sum(timings) / 1000)

    print(f"Scenario: {scenario.name}")
    print(f"Obstacles: {len(scenario.obstacles)}")
    print(f"Median: {median(timings):.3f} ms")
    print(f"P95: {percentile(timings, 0.95):.3f} ms")
    print(f"P99: {percentile(timings, 0.99):.3f} ms")
    print(f"Evaluated: {result.evaluated}")
    print(f"Valid: {result.valid}")
    print(f"Blocked: {result.blocked}")
    print(f"Candidates: {len(result.candidates)}")
    print(f"Hits: {len(result.hits)}")
    print(f"Throughput: {throughput:,.0f} trajectories/s")
    print(f"Reachable: {reachable}/{iterations}")

    if result.valid:
        blocked_ratio = result.blocked / result.valid * 100
        print(f"Blocked ratio: {blocked_ratio:.2f}%")

    if result.best is not None:
        plan = result.best.plan

        print(f"Best miss: {plan.miss_distance:.6f}")
        print(f"Distance: {plan.distance:.6f}")
        print(f"Angle: {plan.angle:.6f}")
        print(f"Flight time: {plan.flight_time:.6f}s")

    print()


def main():
    scenarios = [
        Scenario(
            "Unobstructed",
            Point(400, 0),
            (),
        ),
        Scenario(
            "Single wall",
            Point(400, 0),
            (
                CollisionBox(
                    "wall",
                    Point(180, -100),
                    Point(220, 40),
                ),
            ),
        ),
        Scenario(
            "Impenetrable wall",
            Point(400, 0),
            (
                CollisionBox(
                    "wall",
                    Point(100, -10000),
                    Point(110, 10000),
                ),
            ),
        ),
        *(
            Scenario(
                f"{count} obstacles",
                Point(400, 0),
                generate_obstacles(count),
            )
            for count in (10, 25, 50, 100)
        ),
    ]

    configurations = {
        "FAST": SearchConfig(
            coarse_step=4,
            refinement_steps=(1, 0.2),
            beam_width=4,
            max_results=3,
        ),
        "BALANCED": SearchConfig(),
        "PRECISE": SearchConfig(
            coarse_step=1,
            refinement_steps=(0.25, 0.05, 0.01, 0.001),
            refinement_radius=4,
            beam_width=12,
            max_results=8,
        ),
    }

    for name, config in configurations.items():
        print(f"========== {name} ==========\n")

        for scenario in scenarios:
            benchmark(scenario, config)


if __name__ == "__main__":
    main()
