from statistics import median
from time import perf_counter

from yeet.physics.area_damage import AreaDamageConfig
from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_exploration import (
    AbilityExplorationConfig,
    expand_ability_launches,
)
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

    domain = ShotDomain(
        minimum_distance=30.0,
        maximum_distance=60.0,
        minimum_angle=-25.0,
        maximum_angle=45.0,
    )

    gravity = 233.456866
    ground_y = 200.0
    radius = 5.0
    mass = 10.0

    pigs = (
        make_pig(1, 240, 180),
        make_pig(2, 320, 180),
        make_pig(3, 420, 180),
    )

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
        projectile_mass=mass,
        radius=radius,
        domain=domain,
    )

    print("========== DAY 14 PLANNING BENCHMARK ==========")
    print(f"Ordinary planning: {(perf_counter() - started) * 1000:.3f} ms")
    print(f"Ordinary launches: {ordinary.generated_candidates}")

    config = AbilitySearchConfig(
        duration=3.0,
        area_damage_config=AreaDamageConfig(
            explosion_budget=20000.0,
            shockwave_budget=15000.0,
        ),
    )

    exploration_config = AbilityExplorationConfig()

    for ability in (
        BirdAbility.ACCELERATE,
        BirdAbility.SPLIT,
        BirdAbility.EXPLODE,
        BirdAbility.SHOCKWAVE,
        BirdAbility.EGG_DROP,
        BirdAbility.BOOMERANG,
        BirdAbility.INFLATE,
        BirdAbility.BUBBLE_LIFT,
    ):
        shortlist_timings = []
        exploration_timings = []
        total_timings = []

        for _ in range(5):
            start = perf_counter()

            shortlist = rank_ability_launches(
                ordinary.ranking,
                graph,
                coordinates,
                launch,
                position,
                ability,
                gravity=gravity,
                ground_y=ground_y,
                radius=radius,
                config=config,
            )

            middle = perf_counter()

            result = expand_ability_launches(
                shortlist,
                ordinary.ranking,
                graph,
                coordinates,
                launch,
                position,
                ability,
                gravity=gravity,
                ground_y=ground_y,
                projectile_mass=mass,
                radius=radius,
                domain=domain,
                config=config,
                exploration_config=exploration_config,
            )

            end = perf_counter()

            shortlist_timings.append((middle - start) * 1000)

            exploration_timings.append((end - middle) * 1000)

            total_timings.append((end - start) * 1000)

        print(f"\n========== {ability.value.upper()} ==========")

        print(f"Shortlisted launches: {shortlist.evaluated_launches}")
        print(f"Explored launches: {len(result.explored)}")
        print(f"Duplicates skipped: {result.duplicates}")

        print(f"Predictions: {result.combined.evaluated_predictions}")

        print(f"Shortlist median: {median(shortlist_timings):.3f} ms")
        print(f"Exploration median: {median(exploration_timings):.3f} ms")
        print(f"Total median: {median(total_timings):.3f} ms")
        print(f"Total maximum: {max(total_timings):.3f} ms")

        print(f"Best source: {result.best_source}")
        print(f"Ability exclusive: {result.ability_exclusive}")
        print(f"Gain over shortlist: {result.gain_over_shortlist}")

        best = result.best

        if best is not None:
            print(f"Uses ability: {best.search.uses_ability}")
            print(f"Activation: {best.activation_time}")
            print(f"Direct reward: {best.best.evaluation.reward:.3f}")
            print(f"Area score: {best.best.area_score:.3f}")
            print(f"Utility: {best.score:.3f}")

    print("\n========== COMPLETE ==========")
    print("Area budgets: EXPERIMENTAL")
    print("Execution policy: SHADOW ONLY")


if __name__ == "__main__":
    main()
