import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from yeet.physics.simulation_adapter import build_simulation_scene
from yeet.planning.candidate import ShotCandidate
from yeet.planning.dynamic_ranking import (
    DynamicRankingConfig,
    rerank_dynamic,
)
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
)
from yeet.world.geometry import BoundingBox, Point


class LaunchModel:
    def predict(self, pullback):
        return Point(
            pullback.x * 10,
            pullback.y * 10,
        )


class PositionModel:
    def predict(self, pullback):
        return Point(0, 0)


def observation(identifier, x, y, w, h):
    bbox = BoundingBox(x, y, w, h)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        1.0,
    )


def make_scene(pig_count, block_count):
    pigs = tuple(
        Pig(
            observation=observation(
                index + 1,
                295 + index * 25,
                95,
                10,
                10,
            ),
            variant=PigVariant.MEDIUM,
        )
        for index in range(pig_count)
    )

    blocks = tuple(
        Block(
            observation=observation(
                pig_count + index + 1,
                450 + index * 20,
                95,
                10,
                10,
            ),
            material=Material.WOOD,
            shape=ObjectShape.RECTANGLE,
        )
        for index in range(block_count)
    )

    state = SimpleNamespace(
        slingshot=SimpleNamespace(
            anchor=Point(100, 100),
        ),
        frame_size=SimpleNamespace(
            width=1000,
            height=500,
        ),
        pigs=pigs,
    )

    return build_simulation_scene(
        state,
        blocks,
        200,
    )


def make_candidates():
    return tuple(
        SimpleNamespace(
            candidate=ShotCandidate(
                candidate_id=index + 1,
                target_id=1,
                pullback_distance=50,
                pullback_angle=angle,
                projectile_mass=10,
                impact_speed=500,
                flight_time=0.4,
            ),
            utility=1000 + angle * 100,
        )
        for index, angle in enumerate((0, 5, 15, 30, 45))
    )


def main():
    reports = []

    for pig_count, block_count in (
        (1, 0),
        (3, 5),
        (5, 15),
        (5, 30),
    ):
        scene = make_scene(
            pig_count,
            block_count,
        )

        candidates = make_candidates()

        timings = []

        result = None

        for _ in range(3):
            started = perf_counter()

            result = rerank_dynamic(
                scene,
                candidates,
                LaunchModel(),
                PositionModel(),
                radius=5,
                gravity=0,
                config=DynamicRankingConfig(
                    shortlist_size=5,
                    dynamic_weight=0.7,
                ),
            )

            timings.append((perf_counter() - started) * 1000)

        print(f"\n========== {pig_count} PIGS | {block_count} BLOCKS ==========")

        analytical = max(
            candidates,
            key=lambda item: item.utility,
        )

        print(f"Analytical choice: {analytical.candidate.pullback_angle} degrees")

        print(f"Dynamic choice: {result.best.candidate.pullback_angle} degrees")

        print(f"Baseline removed: {sorted(result.baseline_removed)}")

        print(f"Baseline runtime: {result.baseline_runtime_ms:.3f}ms")

        print(f"Median total runtime: {median(timings):.3f}ms")

        for item in result.evaluations:
            print(
                f"Angle={item.candidate.pullback_angle:5.1f} | "
                f"Analytical={item.analytical.utility:8.1f} | "
                f"Dynamic={item.dynamic_utility:8.1f} | "
                f"Combined={item.combined_utility:8.1f} | "
                f"Pigs={len(item.eliminated_pigs)} | "
                f"Blocks={len(item.destroyed_blocks)} | "
                f"Runtime={item.runtime_ms:.3f}ms | "
                f"Reliable={item.reliable}"
            )

        assert result.best.eliminated_pigs

        reports.append(
            {
                "pig_count": pig_count,
                "block_count": block_count,
                "median_runtime_ms": median(timings),
                "ranking": result.to_dict(),
            }
        )

    output = Path("data/evaluation/dynamic_ranking.json")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(json.dumps(reports, indent=2))

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
