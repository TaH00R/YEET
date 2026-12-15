from statistics import median
from time import perf_counter_ns

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.physics.support_graph import build_support_graph
from yeet.planning.planner import plan_level
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
)
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)

GRAVITY = 233.456866
GROUND_Y = 500


def observation(identifier, x, y, width, height):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def make_level(count):
    blocks = []
    pigs = []

    for index in range(count):
        x = 300 + index * 140
        identifier = index * 3 + 1

        blocks.extend(
            (
                Block(
                    observation(
                        identifier,
                        x,
                        350,
                        40,
                        150,
                    ),
                    Material.WOOD,
                    ObjectShape.RECTANGLE,
                ),
                Block(
                    observation(
                        identifier + 1,
                        x,
                        330,
                        70,
                        20,
                    ),
                    Material.STONE,
                    ObjectShape.RECTANGLE,
                ),
            )
        )

        pigs.append(
            Pig(
                observation(
                    identifier + 2,
                    x + 45,
                    480,
                    20,
                    20,
                )
            )
        )

    return build_support_graph(
        blocks,
        pigs,
        ground_y=GROUND_Y,
    )


def main():
    launch_model = LaunchModel(
        LaunchModelKind.LINEAR,
        10.0,
        10.0,
    )

    position_model = LaunchPositionModel(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        60.0,
    )

    coordinates = SlingshotCoordinates(Point(0, 400))

    for count in (1, 3, 5, 10):
        graph = make_level(count)

        parameters = {
            "graph": graph,
            "coordinates": coordinates,
            "launch_model": launch_model,
            "position_model": position_model,
            "gravity": GRAVITY,
            "ground_y": GROUND_Y,
            "projectile_mass": 10,
            "radius": 5,
        }

        durations = []

        for _ in range(5):
            start = perf_counter_ns()

            result = plan_level(**parameters)

            durations.append((perf_counter_ns() - start) / 1e6)

        print(f"\n========== {count} STRUCTURES ==========")
        print(f"Entities: {len(graph.entities)}")
        print(f"Targets searched: {result.searched_targets}")
        print(f"Reachable targets: {result.reachable_targets}")
        print(f"Trajectories: {result.evaluated_trajectories}")
        print(f"Blocked: {result.blocked_trajectories}")
        print(f"Candidates: {result.generated_candidates}")
        print(f"Median latency: {median(durations):.3f} ms")

        best = result.best

        if best is None:
            print("No valid shot")
            continue

        shot = best.candidate

        print(f"Target: {shot.target_id}")
        print(f"Pullback distance: {shot.pullback_distance:.3f}")
        print(f"Pullback angle: {shot.pullback_angle:.3f}")
        print(f"Impact speed: {shot.impact_speed:.3f}")
        print(f"Flight time: {shot.flight_time:.3f}")
        print(f"Pigs eliminated: {best.eliminated_pigs}")
        print(f"Blocks destroyed: {best.destroyed_blocks}")
        print(f"Reward: {best.reward:.2f}")
        print(f"Utility: {best.utility:.2f}")
        print(f"Productive: {result.productive}")


if __name__ == "__main__":
    main()
