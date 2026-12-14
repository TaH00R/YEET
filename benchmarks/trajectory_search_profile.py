import cProfile
import pstats
from time import perf_counter

from trajectory_search_experiment import generate_obstacles

from yeet.physics.launch_model import LaunchModel, LaunchModelKind
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.physics.trajectory_search import SearchConfig, search_trajectories
from yeet.world.geometry import Point


def main():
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

    config = SearchConfig(
        coarse_step=4,
        refinement_steps=(1, 0.2),
        beam_width=4,
        max_results=3,
    )

    obstacles = generate_obstacles(50)

    def run():
        return search_trajectories(
            Point(400, 0),
            launch_model,
            position_model,
            200,
            obstacles=obstacles,
            radius=5,
            config=config,
        )

    for _ in range(5):
        run()

    profiler = cProfile.Profile()

    start = perf_counter()

    profiler.enable()

    for _ in range(20):
        result = run()

    profiler.disable()

    elapsed = perf_counter() - start

    print("========== PROFILE SUMMARY ==========")
    print(f"Duration: {elapsed:.3f}s")
    print(f"Evaluated per search: {result.evaluated}")
    print(f"Blocked per search: {result.blocked}")
    print(f"Best miss: {result.best.plan.miss_distance:.6f}")

    stats = pstats.Stats(profiler).strip_dirs()

    print("\n========== CUMULATIVE TIME ==========")
    stats.sort_stats("cumulative").print_stats(30)

    print("\n========== INTERNAL TIME ==========")
    stats.sort_stats("tottime").print_stats(30)

    print("\n========== COLLISION CALLERS ==========")
    stats.print_callers("collision")

    profiler.dump_stats("trajectory_search.prof")


if __name__ == "__main__":
    main()
