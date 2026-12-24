from statistics import median
from time import perf_counter

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_planner import rank_ability_launches
from yeet.planning.ability_search import AbilitySearchConfig
from yeet.planning.planner import plan_level
from yeet.world.abilities import BirdAbility
from yeet.world.entities import EntityObservation, Pig
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)


def make_pig(identifier, x, y):
    bbox = BoundingBox(x, y, 20, 20)

    return Pig(
        EntityObservation(
            identifier,
            bbox.center,
            bbox,
            1.0,
        )
    )


def main():
    launch = LaunchModel(
        LaunchModelKind.LINEAR,
        10.0,
        10.0,
    )

    position = LaunchPositionModel(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        60.0,
    )

    coordinates = SlingshotCoordinates(
        Point(0, 100),
        1.0,
    )

    gravity = 233.456866
    ground_y = 200.0

    pigs = tuple(make_pig(index + 1, x, 180) for index, x in enumerate((240, 320, 420)))

    graph = build_support_graph(
        (),
        pigs,
        ground_y=ground_y,
    )

    started = perf_counter()

    ordinary = plan_level(
        graph=graph,
        coordinates=coordinates,
        launch_model=launch,
        position_model=position,
        gravity=gravity,
        ground_y=ground_y,
        projectile_mass=10.0,
        radius=5.0,
        domain=ShotDomain(
            minimum_distance=30,
            maximum_distance=60,
            minimum_angle=-25,
            maximum_angle=45,
        ),
    )

    ordinary_ms = (perf_counter() - started) * 1000

    print("========== ABILITY PLANNING BENCHMARK ==========")
    print(f"Ordinary planning: {ordinary_ms:.3f} ms")
    print(f"Available launches: {ordinary.generated_candidates}")

    if not ordinary.ranking.evaluations:
        raise SystemExit("No launch candidates generated")

    config = AbilitySearchConfig(
        duration=3.0,
        coarse_samples=16,
        refinement_samples=9,
        refinement_rounds=2,
    )

    for ability in (
        BirdAbility.NONE,
        BirdAbility.ACCELERATE,
        BirdAbility.SPLIT,
        BirdAbility.EXPLODE,
        BirdAbility.EGG_DROP,
        BirdAbility.BOOMERANG,
        BirdAbility.INFLATE,
        BirdAbility.BUBBLE_LIFT,
    ):
        print(f"\n========== {ability.value.upper()} ==========")

        timings = []

        for _ in range(5):
            started = perf_counter()

            result = rank_ability_launches(
                ordinary.ranking,
                graph,
                coordinates,
                launch,
                position,
                ability,
                gravity=gravity,
                ground_y=ground_y,
                radius=5.0,
                max_launches=8,
                config=config,
            )

            timings.append((perf_counter() - started) * 1000)

        best = result.best

        print(f"Launches: {result.evaluated_launches}")
        print(f"Predictions: {result.evaluated_predictions}")
        print(f"Attempted: {result.attempted_predictions}")
        print(f"Median: {median(timings):.3f} ms")
        print(f"Maximum: {max(timings):.3f} ms")

        print(
            f"Throughput: "
            f"{result.attempted_predictions / (median(timings) / 1000):.2f}"
            " predictions/s"
        )

        print(f"Uses ability: {result.uses_ability}")
        print(f"Utility gain: {result.gain:.3f}")

        if best is not None:
            print(f"Distance: {best.candidate.pullback_distance:.3f}")
            print(f"Angle: {best.candidate.pullback_angle:.3f}")
            print(f"Activation: {best.activation_time}")
            print(f"Reward: {best.best.evaluation.reward:.3f}")
            print(f"Utility: {best.score:.3f}")

    print("\n========== COMPLETE ==========")
    print("Scene: synthetic benchmark")
    print("Execution policy: SHADOW ONLY")


if __name__ == "__main__":
    main()
