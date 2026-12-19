import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from yeet.vision.production import (
    create_production_perception,
)
from yeet.world.entities import BirdStatus
from yeet.world.state import WorldPhase

EXPECTED = (
    (3, 1),
    (3, 1),
    (3, 1),
    (4, 8),
)


def measure(
    engine,
    image,
    iterations,
    *,
    changing=False,
):
    slingshot = engine.slingshot_detector.detect(image)

    samples = []
    signatures = []

    state = None

    for index in range(iterations):
        frame = image

        if changing:
            frame = image.copy()

            frame[0, 0, 0] = (int(frame[0, 0, 0]) + index + 1) % 256

        start = perf_counter()

        state = engine.analyze(
            frame,
            frame_id=index,
            timestamp=start,
            phase=WorldPhase.PLAYING,
            known_slingshot=slingshot,
            standard_rules=True,
        )

        samples.append((perf_counter() - start) * 1000)

        signatures.append(
            (
                tuple(
                    (
                        bird.species,
                        bird.bbox,
                        bird.status,
                    )
                    for bird in state.birds
                ),
                tuple(pig.bbox for pig in state.pigs),
            )
        )

    loaded = [bird for bird in state.birds if bird.status == BirdStatus.LOADED]

    return {
        "birds": len(state.birds),
        "pigs": len(state.pigs),
        "blocks": len(state.blocks),
        "loaded": len(loaded),
        "ready": state.ready_to_plan,
        "median": float(np.median(samples)),
        "p95": float(np.percentile(samples, 95)),
        "stable": all(signature == signatures[0] for signature in signatures),
    }


def print_result(
    label,
    result,
):
    print(
        f"{label:18s} "
        f"birds={result['birds']} "
        f"pigs={result['pigs']} "
        f"blocks={result['blocks']} "
        f"loaded={result['loaded']} "
        f"median={result['median']:.3f} ms "
        f"p95={result['p95']:.3f} ms"
    )

    print(f"  Ready: {result['ready']} | Stable: {result['stable']}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs=4,
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates"),
    )

    parser.add_argument(
        "--sprites",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--no-blocks",
        action="store_true",
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    legacy = create_production_perception(
        args.templates,
        args.sprites,
        refined=False,
        include_blocks=not args.no_blocks,
    )

    refined = create_production_perception(
        args.templates,
        args.sprites,
        refined=True,
        include_blocks=not args.no_blocks,
    )

    passed = 0

    print("========== PRODUCTION PERCEPTION ==========")

    for index, path in enumerate(args.images):
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Cannot read {path}")

        print(f"\n========== {path} ==========")

        entities = refined.entity_engine

        entities.terrain_segmenter.invalidate()
        entities.recovery.invalidate()
        entities.verifier.classifier.clear_cache()

        baseline = measure(
            legacy,
            image,
            args.iterations,
        )

        current = measure(
            refined,
            image,
            args.iterations,
        )

        changing = measure(
            refined,
            image,
            args.iterations,
            changing=True,
        )

        print_result(
            "Legacy",
            baseline,
        )

        print_result(
            "Refined",
            current,
        )

        print_result(
            "Changing",
            changing,
        )

        expected = EXPECTED[index]

        actual = (
            current["birds"],
            current["pigs"],
        )

        changing_counts = (
            changing["birds"],
            changing["pigs"],
        )

        valid = (
            actual == expected
            and changing_counts == expected
            and current["loaded"] == 1
            and changing["loaded"] == 1
            and current["stable"]
            and changing["stable"]
        )

        passed += int(valid)

        print(f"Expected: {expected}")

        print(f"Production regression: {valid}")

        print(f"Terrain cache: {entities.terrain_segmenter.cache_info()}")

        print(f"Recovery cache: {entities.recovery.cache_info()}")

        print(
            f"Recognition cache: "
            f"{entities.verifier.classifier.recognition_cache_info()}"
        )

    print("\n========== FINAL SUMMARY ==========")

    print(f"Production regressions: {passed}/{len(args.images)}")

    if passed != len(args.images):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
