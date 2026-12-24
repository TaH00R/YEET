import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from yeet.vision.detectors.cached_appearance import (
    CachedAppearanceClassifier,
)
from yeet.vision.detectors.cascaded_face_appearance import (
    CascadedFaceAppearanceClassifier,
)
from yeet.vision.detectors.pig_face_recovery import (
    PigFaceRecovery,
)
from yeet.vision.sprite_registry import SpriteRegistry


def run(args):
    records = json.loads(args.input.read_text())

    if not records:
        raise ValueError("No evaluation records found")

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)

    args.output.mkdir(parents=True, exist_ok=True)

    overlays = args.output / "overlays"
    overlays.mkdir()

    registry = SpriteRegistry(Path("data/assets/game_sprites"))

    cascade = CascadedFaceAppearanceClassifier(registry)

    classifier = CachedAppearanceClassifier(
        cascade,
        max_entries=512,
    )

    recovery = PigFaceRecovery(classifier)

    total_baseline = 0
    total_recovered = 0

    latencies = []
    results = []

    print("========== CASCADED FACIAL RECOVERY ==========")

    for index, record in enumerate(records, 1):
        source = Path(record["source"])

        image = cv2.imread(str(source))

        if image is None:
            raise FileNotFoundError(source)

        baseline = record["hybrid"]

        existing = tuple(tuple(entity["bbox"]) for entity in baseline)

        started = perf_counter()

        recovered = recovery.recover(
            image,
            existing=existing,
        )

        latency = (perf_counter() - started) * 1000

        latencies.append(latency)

        total_baseline += len(baseline)
        total_recovered += len(recovered)

        print(
            f"\n[{index:02d}] {source.parent.name} "
            f"baseline={len(baseline)} "
            f"recovered={len(recovered)} "
            f"combined={len(baseline) + len(recovered)} "
            f"latency={latency:.2f} ms"
        )

        canvas = image.copy()

        for entity in baseline:
            x, y, w, h = entity["bbox"]

            cv2.rectangle(
                canvas,
                (x, y),
                (x + w, y + h),
                (255, 170, 60),
                2,
            )

            cv2.putText(
                canvas,
                f"BASE {entity['kind']}",
                (x, max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 170, 60),
                1,
            )

        for entity in recovered:
            x, y, w, h = entity.bbox

            print(
                f"  bbox={entity.bbox} "
                f"score={entity.score:.4f} "
                f"margin={entity.margin:.4f} "
                f"sprite={entity.sprite_name}"
            )

            cv2.rectangle(
                canvas,
                (x, y),
                (x + w, y + h),
                (50, 230, 100),
                2,
            )

            cv2.putText(
                canvas,
                f"FACE {entity.score:.2f}",
                (x, max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (50, 230, 100),
                1,
            )

        additional = [
            {
                "kind": "pig",
                **asdict(entity),
                "context": "pig",
            }
            for entity in recovered
        ]

        results.append(
            {
                "source": str(source),
                "baseline": baseline,
                "additional": additional,
                "combined": [*baseline, *additional],
                "latency_ms": latency,
            }
        )

        destination = overlays / f"{index:03d}.png"

        if not cv2.imwrite(str(destination), canvas):
            raise OSError(destination)

    stats = cascade.stats()

    print("\n========== SUMMARY ==========")

    print(f"Frames: {len(records)}")
    print(f"Baseline entities: {total_baseline}")
    print(f"Recovered entities: {total_recovered}")
    print(f"Combined entities: {total_baseline + total_recovered}")
    print(f"Median latency: {median(latencies):.3f} ms")
    print(f"Maximum latency: {max(latencies):.3f} ms")

    print("\n========== CASCADE ==========")

    print(f"Fast matches: {stats.fast_matches}")
    print(f"Exhaustive fallbacks: {stats.exhaustive_fallbacks}")
    print(f"Fallback rate: {stats.fallback_rate:.2%}")
    print(f"Cache: {classifier.recognition_cache_info()}")

    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"Output: {args.output}")
    print("Independent accuracy: NOT VERIFIED")
    print("Execution policy: SHADOW ONLY")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    run(parser.parse_args())


if __name__ == "__main__":
    main()
