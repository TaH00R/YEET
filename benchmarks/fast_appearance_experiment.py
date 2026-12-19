import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from optimized_appearance_experiment import (
    build_observations,
)

from yeet.vision.detectors.fast_appearance import (
    FastAppearanceClassifier,
    FastAppearanceConfig,
)
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)
from yeet.vision.detectors.sprite_appearance import (
    SpriteAppearanceClassifier,
)
from yeet.vision.sprite_registry import (
    SPECIES,
    SpriteRegistry,
)


def negative_observations(
    samples,
    seed,
):
    rng = np.random.default_rng(seed)

    observations = []

    for index in range(samples):
        image = np.full(
            (120, 160, 3),
            (180, 200, 220),
            dtype=np.uint8,
        )

        x, y = 50, 40

        w = int(rng.integers(12, 65))
        h = int(rng.integers(12, 65))

        colour = tuple(
            int(value)
            for value in rng.integers(
                0,
                256,
                3,
            )
        )

        mode = index % 6

        if mode == 0:
            image[y : y + h, x : x + w] = colour

        elif mode == 1:
            cv2.ellipse(
                image,
                (x + w // 2, y + h // 2),
                (w // 2, h // 2),
                0,
                0,
                360,
                colour,
                -1,
            )

        elif mode == 2:
            for column in range(x, x + w, 3):
                cv2.line(
                    image,
                    (column, y + h),
                    (
                        column,
                        y + int(rng.integers(0, h)),
                    ),
                    (30, 160, 40),
                    2,
                )

        elif mode == 3:
            image[y : y + h, x : x + w] = rng.integers(
                0,
                256,
                (h, w, 3),
                dtype=np.uint8,
            )

        elif mode == 4:
            for _ in range(8):
                cx = int(rng.integers(x, x + w))
                cy = int(rng.integers(y, y + h))

                cv2.circle(
                    image,
                    (cx, cy),
                    int(rng.integers(3, 12)),
                    (235, 235, 235),
                    -1,
                )

        else:
            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (45, 100, 170),
                -1,
            )

            for row in range(y, y + h, 4):
                cv2.line(
                    image,
                    (x, row),
                    (x + w, row),
                    (35, 80, 140),
                    1,
                )

        observations.append(("unknown", image, (x, y, w, h)))

    return observations


def report_latency(samples):
    values = np.asarray(samples)

    print(f"Mean: {values.mean():.4f} ms")
    print(f"Median: {np.median(values):.4f} ms")
    print(f"P95: {np.percentile(values, 95):.4f} ms")
    print(f"P99: {np.percentile(values, 99):.4f} ms")

    return float(np.median(values))


def unwrap(result):
    return getattr(
        result,
        "appearance",
        result,
    )


def save_failure(
    output,
    index,
    expected,
    image,
    bbox,
    result,
):
    appearance = unwrap(result)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = f"{index:04d}_{expected}_{result.species}"

    annotated = image.copy()

    x, y, w, h = bbox

    cv2.rectangle(
        annotated,
        (x, y),
        (x + w, y + h),
        (0, 255, 255),
        1,
    )

    if appearance.best is not None:
        mx, my, mw, mh = appearance.best.bbox

        cv2.rectangle(
            annotated,
            (mx, my),
            (mx + mw, my + mh),
            (0, 0, 255),
            1,
        )

    cv2.imwrite(
        str(output / f"{stem}.png"),
        annotated,
    )

    matches = (
        ()
        if appearance.best is None
        else (
            appearance.best,
            *appearance.alternatives,
        )
    )

    payload = {
        "expected": expected,
        "predicted": result.species,
        "candidate_bbox": bbox,
        "accepted": appearance.accepted,
        "margin": appearance.margin,
        "matches": [
            {
                "species": match.species,
                "sprite": match.sprite_name,
                "bbox": match.bbox,
                "score": match.score,
            }
            for match in matches
        ],
    }

    (output / f"{stem}.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def evaluate(
    classifier,
    observations,
    output,
):
    confusion = Counter()

    latency = []
    comparisons = []
    coarse = []
    fine = []

    expanded = 0

    for index, observation in enumerate(observations):
        expected, image, bbox = observation

        start = perf_counter_ns()

        result = classifier.classify(
            image,
            bbox,
        )

        latency.append((perf_counter_ns() - start) / 1e6)

        comparisons.append(result.comparisons)

        if hasattr(result, "expanded"):
            expanded += int(result.expanded)

            coarse.append(result.coarse_comparisons)

            fine.append(result.fine_comparisons)

        predicted = result.species

        confusion[(expected, predicted)] += 1

        if expected != predicted:
            save_failure(
                output,
                index,
                expected,
                image,
                bbox,
                result,
            )

    total = len(observations)

    correct = sum(
        count
        for (expected, predicted), count in confusion.items()
        if expected == predicted
    )

    rejected = sum(
        count
        for (expected, predicted), count in confusion.items()
        if expected != "unknown" and predicted == "unknown"
    )

    misclassified = sum(
        count
        for (expected, predicted), count in confusion.items()
        if expected != "unknown" and predicted != "unknown" and expected != predicted
    )

    negative_total = sum(
        count for (expected, _), count in confusion.items() if expected == "unknown"
    )

    print(f"Observations: {total}")
    print(f"Accuracy: {correct / total:.2%}")
    print(f"Rejected positives: {rejected}")
    print(f"Incorrect species: {misclassified}")

    if negative_total:
        true_negatives = confusion[("unknown", "unknown")]

        print(f"Negative rejection: {true_negatives / negative_total:.2%}")

        print(f"False positives: {negative_total - true_negatives}")

    f1_values = []

    for species in SPECIES:
        support = sum(
            count for (expected, _), count in confusion.items() if expected == species
        )

        if not support:
            continue

        predicted_count = sum(
            count for (_, predicted), count in confusion.items() if predicted == species
        )

        hits = confusion[(species, species)]

        precision = hits / predicted_count if predicted_count else 0.0

        recall = hits / support

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        f1_values.append(f1)

        print(f"{species:8s} P={precision:.3f} R={recall:.3f} F1={f1:.3f}")

    if f1_values:
        print(f"Macro F1: {np.mean(f1_values):.4f}")

    print("\nLatency:")

    median = report_latency(latency)

    print(f"Mean comparisons: {np.mean(comparisons):.2f}")

    if coarse:
        print(f"Mean coarse comparisons: {np.mean(coarse):.2f}")

        print(f"Mean fine comparisons: {np.mean(fine):.2f}")

        print(f"Expansion rate: {expanded / total:.2%}")

    print("\nConfusions:")

    for (expected, predicted), count in sorted(confusion.items()):
        if expected != predicted:
            print(f"  {expected} -> {predicted}: {count}")

    return median


def repeated_benchmark(
    classifier,
    observation,
    iterations,
):
    _, image, bbox = observation

    classifier.clear_cache()

    start = perf_counter_ns()

    classifier.classify(
        image,
        bbox,
    )

    cold = (perf_counter_ns() - start) / 1e6

    samples = []

    for _ in range(iterations):
        start = perf_counter_ns()

        classifier.classify(
            image,
            bbox,
        )

        samples.append((perf_counter_ns() - start) / 1e6)

    print(f"Cold latency: {cold:.4f} ms")

    print("Warm latency:")

    report_latency(samples)

    cache = classifier.cache_info()

    accesses = cache.hits + cache.misses

    print(f"Cache entries: {cache.currsize}")

    if accesses:
        print(f"Cache hit rate: {cache.hits / accesses:.2%}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/fast_appearance"),
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--negatives",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--reference",
        action="store_true",
    )

    args = parser.parse_args()

    if args.samples <= 0 or args.negatives <= 0:
        parser.error("Sample counts must be positive")

    registry = SpriteRegistry(args.directory)

    reference = SpriteAppearanceClassifier(registry)

    clean = build_observations(
        reference,
        args.samples,
        args.seed,
        False,
    )

    disturbed = build_observations(
        reference,
        args.samples,
        args.seed,
        True,
    )

    negatives = negative_observations(
        args.negatives,
        args.seed + 1,
    )

    classifiers = [
        (
            "shortlist_2x2",
            OptimizedAppearanceClassifier(
                registry,
                shortlist_config=ShortlistConfig(
                    species_limit=2,
                    templates_per_species=2,
                ),
            ),
        ),
    ]

    for extent in (32, 48, 64):
        classifiers.append(
            (
                f"fast_{extent}",
                FastAppearanceClassifier(
                    registry,
                    FastAppearanceConfig(
                        coarse_extent=extent,
                    ),
                ),
            )
        )

    if args.reference:
        classifiers.insert(
            0,
            ("exhaustive", reference),
        )

    datasets = (
        ("clean", clean),
        ("combined", disturbed),
        ("negatives", negatives),
    )

    for name, classifier in classifiers:
        print(f"\n========== {name.upper()} ==========")

        for dataset_name, observations in datasets:
            classifier.clear_cache()

            print(f"\n--- {dataset_name.upper()} ---")

            evaluate(
                classifier,
                observations,
                args.output / name / dataset_name,
            )

        print("\n--- REPEATED OBSERVATION ---")

        repeated_benchmark(
            classifier,
            clean[0],
            100,
        )


if __name__ == "__main__":
    main()
