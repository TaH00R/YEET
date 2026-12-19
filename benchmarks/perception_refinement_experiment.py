import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from entity_perception_experiment import (
    evaluate_scene,
    print_summary,
)

from yeet.vision.adaptive_terrain import (
    AdaptiveTerrainSegmenter,
)
from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.detectors.bidirectional_birds import (
    BidirectionalBirdRecovery,
)
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    universal_profiles,
)
from yeet.vision.detectors.cached_appearance import (
    CachedAppearanceClassifier,
)
from yeet.vision.detectors.candidate_pigs import (
    CandidatePigDetector,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    ContextualBirdDetector,
)
from yeet.vision.detectors.contextual_verification import (
    ContextualVerificationPolicy,
)
from yeet.vision.detectors.entity_verification import (
    EntityVerifier,
)
from yeet.vision.detectors.hybrid_pigs import (
    HybridPigDetector,
)
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)
from yeet.vision.detectors.pigs import PigDetector
from yeet.vision.entity_perception import (
    EntityPerceptionEngine,
)
from yeet.vision.sprite_registry import SpriteRegistry
from yeet.vision.terrain_cache import (
    CachedTerrainSegmenter,
)

EXPECTED_COUNTS = (
    (3, 1),
    (3, 1),
    (3, 1),
    (4, 8),
)


def build_engine(
    registry,
    pig_templates,
    *,
    cached,
):
    classifier = OptimizedAppearanceClassifier(
        registry,
        shortlist_config=ShortlistConfig(
            species_limit=2,
            templates_per_species=2,
        ),
    )

    terrain = AdaptiveTerrainSegmenter()

    if cached:
        classifier = CachedAppearanceClassifier(classifier)

        terrain = CachedTerrainSegmenter(terrain)

    birds = ContextualBirdDetector(
        BirdDetector(
            BirdDetectorConfig(
                profiles=universal_profiles(),
            )
        ),
        BirdSearchConfig(
            min_slingshot_score=0.0,
        ),
    )

    pigs = CandidatePigDetector(
        baseline=PigDetector(),
        recovery=HybridPigDetector(pig_templates),
    )

    return EntityPerceptionEngine(
        bird_detector=birds,
        pig_detector=pigs,
        verifier=EntityVerifier(
            classifier,
            policy=ContextualVerificationPolicy(),
        ),
        recovery=BidirectionalBirdRecovery(),
        terrain_segmenter=terrain,
    )


def measure(
    engine,
    image,
    slingshot,
    iterations,
    *,
    changing,
):
    samples = []
    terrain_samples = []
    verification_samples = []
    reconciliation_samples = []

    expected = None
    stable = True

    for index in range(iterations):
        frame = image

        if changing:
            frame = image.copy()

            frame[0, 0, 0] = (int(frame[0, 0, 0]) + index + 1) % 256

        start = perf_counter_ns()

        result = engine.analyze(
            frame,
            slingshot,
        )

        elapsed = (perf_counter_ns() - start) / 1e6

        samples.append(elapsed)

        terrain_samples.append(result.timings.terrain_ms)

        verification_samples.append(result.timings.verification_ms)

        reconciliation_samples.append(result.timings.reconciliation_ms)

        if expected is None:
            expected = result.verification

        else:
            stable &= result.verification.entities == expected.entities

    return {
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "terrain_ms": float(np.median(terrain_samples)),
        "verification_ms": float(np.median(verification_samples)),
        "reconciliation_ms": float(np.median(reconciliation_samples)),
        "stable": stable,
        "birds": result.bird_count,
        "pigs": result.pig_count,
        "fragments": result.suppressed_fragments,
    }


def print_measurement(
    label,
    result,
):
    print(
        f"{label:25s} median={result['median_ms']:.3f} ms p95={result['p95_ms']:.3f} ms"
    )

    print(f"  Terrain: {result['terrain_ms']:.3f} ms")

    print(f"  Verification: {result['verification_ms']:.3f} ms")

    print(f"  Reconciliation: {result['reconciliation_ms']:.4f} ms")

    print(f"  Birds/pigs: {result['birds']}/{result['pigs']}")

    print(f"  Suppressed fragments: {result['fragments']}")

    print(f"  Stable entities: {result['stable']}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs=4,
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sprites",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    parser.add_argument(
        "--slingshot",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--pig-templates",
        type=Path,
        default=Path("data/templates/pigs"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/perception_refinement"),
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    registry = SpriteRegistry(args.sprites)

    template = cv2.imread(str(args.slingshot))

    if template is None:
        raise ValueError(f"Cannot read {args.slingshot}")

    slingshot_detector = AdaptiveSlingshotDetector(template)

    summaries = []
    comparisons = []

    print("========== PERCEPTION REFINEMENT ==========")

    for index, path in enumerate(args.images):
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Cannot read {path}")

        slingshot = slingshot_detector.detect(image)

        uncached = build_engine(
            registry,
            args.pig_templates,
            cached=False,
        )

        cached = build_engine(
            registry,
            args.pig_templates,
            cached=True,
        )

        summary = evaluate_scene(
            image_path=path,
            engine=cached,
            slingshot_detector=slingshot_detector,
            iterations=args.iterations,
            output=(args.output / f"{index + 1:02d}_{path.stem}"),
        )

        summaries.append(summary)

        print("\n========== CACHE COMPARISON ==========")

        uncached.analyze(
            image,
            slingshot,
        )

        cached.analyze(
            image,
            slingshot,
        )

        baseline = measure(
            uncached,
            image,
            slingshot,
            args.iterations,
            changing=False,
        )

        repeated = measure(
            cached,
            image,
            slingshot,
            args.iterations,
            changing=False,
        )

        changing = measure(
            cached,
            image,
            slingshot,
            args.iterations,
            changing=True,
        )

        print_measurement(
            "Uncached",
            baseline,
        )

        print_measurement(
            "Identical frames",
            repeated,
        )

        print_measurement(
            "Changing frames",
            changing,
        )

        speedup = baseline["median_ms"] / repeated["median_ms"]

        print(f"Identical-frame speedup: {speedup:.2f}x")

        expected = EXPECTED_COUNTS[index]

        actual = (
            summary["bird_count"],
            summary["pig_count"],
        )

        count_correct = actual == expected

        print(f"Expected counts: {expected}")

        print(f"Actual counts: {actual}")

        print(f"Count regression passed: {count_correct}")

        recognition_stats = cached.verifier.classifier.recognition_cache_info()

        terrain_stats = cached.terrain_segmenter.cache_info()

        print(f"Recognition cache hit rate: {recognition_stats.hit_rate:.2%}")

        print(f"Terrain cache hit rate: {terrain_stats.hit_rate:.2%}")

        comparisons.append(
            {
                "image": str(path),
                "expected": expected,
                "actual": actual,
                "count_correct": count_correct,
                "uncached": baseline,
                "identical_frames": repeated,
                "changing_frames": changing,
                "speedup": speedup,
                "recognition_cache_hit_rate": (recognition_stats.hit_rate),
                "terrain_cache_hit_rate": (terrain_stats.hit_rate),
            }
        )

    print_summary(summaries)

    passed = sum(item["count_correct"] for item in comparisons)

    print("\n========== ACCURACY REGRESSION ==========")

    print(f"Correct scene counts: {passed}/{len(comparisons)}")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (args.output / "refinement_summary.json").write_text(
        json.dumps(
            comparisons,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
