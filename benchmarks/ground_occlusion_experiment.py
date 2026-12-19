from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from yeet.vision.production import create_production_perception
from yeet.world.state import WorldPhase

SCENES = (
    ("before", 4, 2),
    ("after", 3, 1),
)


def evaluate(engine, name, expected_birds, expected_pigs):
    path = Path(f"data/debug/ground_occlusion/{name}.png")
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    entity_engine = engine.entity_engine

    entity_engine.terrain_segmenter.invalidate()
    entity_engine.recovery.invalidate()
    entity_engine.verifier.classifier.clear_cache()

    durations = []

    for index in range(5):
        start = perf_counter()

        state = engine.analyze(
            image,
            frame_id=index,
            timestamp=perf_counter(),
            phase=WorldPhase.PLAYING,
            standard_rules=True,
        )

        durations.append((perf_counter() - start) * 1000)

    result = engine.last_entity_result

    if result is None:
        raise RuntimeError("Refined perception unavailable")

    print(f"\n========== {name.upper()} ==========")

    print(f"Birds: {len(state.birds)} (expected {expected_birds})")

    print(f"Pigs: {len(state.pigs)} (expected {expected_pigs})")

    print(f"Cold: {durations[0]:.3f} ms")
    print(f"Warm median: {median(durations[1:]):.3f} ms")

    print("\n========== STAGE TIMINGS ==========")

    timings = result.timings

    for stage_name, value in (
        ("Conversion", timings.conversion_ms),
        ("Birds", timings.birds_ms),
        ("Pigs", timings.pigs_ms),
        ("Association", timings.association_ms),
        ("Recovery", timings.recovery_ms),
        ("Terrain", timings.terrain_ms),
        ("Verification", timings.verification_ms),
        ("Reconciliation", timings.reconciliation_ms),
        ("Total", timings.total_ms),
    ):
        print(f"{stage_name:20s}: {value:.3f} ms")

    print("\n========== VERIFIED ==========")

    for entity in result.verification.entities:
        print(
            entity.kind,
            entity.bbox,
            f"score={entity.score:.4f}",
            f"margin={entity.margin:.4f}",
            entity.context,
        )

    print("\n========== REJECTED ==========")

    for rejected in result.verification.rejected:
        print(
            rejected.candidate.kind,
            rejected.candidate.bbox,
            rejected.best_kind,
            rejected.best_score,
            rejected.reason,
        )

    print("\n========== REJECTION SUMMARY ==========")

    reasons = Counter(rejected.reason for rejected in result.verification.rejected)

    for reason, count in reasons.most_common():
        print(f"{reason}: {count}")

    passed = (
        len(state.birds) == expected_birds
        and len(state.pigs) == expected_pigs
        and state.loaded_bird is not None
    )

    print(f"Regression passed: {passed}")

    return passed


def main():
    engine = create_production_perception(
        templates=Path("data/templates"),
        sprites=Path("data/assets/game_sprites"),
        refined=True,
        include_blocks=True,
    )

    passed = sum(evaluate(engine, *scene) for scene in SCENES)

    print("\n========== FINAL SUMMARY ==========")
    print(f"Regressions: {passed}/{len(SCENES)}")


if __name__ == "__main__":
    main()
