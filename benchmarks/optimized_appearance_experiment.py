import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sprite_appearance_experiment import generate_observation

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


def build_observations(
    reference,
    samples,
    seed,
    disturbed,
):
    rng = np.random.default_rng(seed)

    observations = []

    for species in SPECIES:
        templates = [
            sprite for sprite in reference.templates if sprite.species == species
        ]

        if not templates:
            continue

        for _ in range(samples):
            sprite = templates[int(rng.integers(len(templates)))]

            scale = float(rng.uniform(0.3, 0.9))

            brightness = float(rng.uniform(0.7, 1.2)) if disturbed else 1.0

            image, bbox = generate_observation(
                sprite,
                rng,
                scale,
                brightness,
                8.0 if disturbed else 0.0,
                4 if disturbed else 0,
            )

            observations.append((species, image, bbox))

    return observations


def latency_summary(samples):
    values = np.asarray(samples)

    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def evaluate_reference(
    reference,
    observations,
):
    results = []
    latency = []

    for expected, image, bbox in observations:
        start = perf_counter_ns()

        result = reference.classify(
            image,
            bbox,
        )

        latency.append((perf_counter_ns() - start) / 1e6)

        results.append(result)

    summary = latency_summary(latency)

    correct = sum(
        result.species == observation[0]
        for result, observation in zip(
            results,
            observations,
            strict=True,
        )
    )

    print("\nREFERENCE")
    print(f"Accuracy: {correct / len(results):.2%}")
    print(f"Mean: {summary['mean']:.4f} ms")
    print(f"Median: {summary['median']:.4f} ms")
    print(f"P95: {summary['p95']:.4f} ms")
    print(f"P99: {summary['p99']:.4f} ms")

    return results, summary


def evaluate_optimized(
    classifier,
    observations,
    reference_results,
    reference_summary,
):
    correct = 0
    rejected = 0
    incorrect = 0
    retained_species = 0
    retained_reference = 0
    equivalent = 0

    latency = []
    shortlist_latency = []
    comparisons = []
    template_counts = []

    failures = defaultdict(int)

    for observation, reference in zip(
        observations,
        reference_results,
        strict=True,
    ):
        expected, image, bbox = observation

        start = perf_counter_ns()

        shortlist = classifier.shortlist(
            image,
            bbox,
        )

        shortlisted = perf_counter_ns()

        result = classifier.reference.classify(
            image,
            bbox,
            template_indices=shortlist.indices,
        )

        finished = perf_counter_ns()

        shortlist_latency.append((shortlisted - start) / 1e6)

        latency.append((finished - start) / 1e6)

        comparisons.append(result.comparisons)
        template_counts.append(shortlist.count)

        if expected in shortlist.species:
            retained_species += 1

        if reference.best is not None and reference.best.sprite_name in {
            candidate.sprite_name for candidate in shortlist.candidates
        }:
            retained_reference += 1

        if result.species == reference.species:
            equivalent += 1

        if result.species == expected:
            correct += 1
        elif result.species == "unknown":
            rejected += 1
            failures[(expected, "unknown")] += 1
        else:
            incorrect += 1
            failures[(expected, result.species)] += 1

    total = len(observations)

    summary = latency_summary(latency)
    shortlist_summary = latency_summary(shortlist_latency)

    print(f"Accuracy: {correct / total:.2%}")
    print(f"Rejected: {rejected}")
    print(f"Misclassified: {incorrect}")
    print(f"Species retention: {retained_species / total:.2%}")
    print(f"Reference template retention: {retained_reference / total:.2%}")
    print(f"Reference agreement: {equivalent / total:.2%}")

    print(f"Mean: {summary['mean']:.4f} ms")
    print(f"Median: {summary['median']:.4f} ms")
    print(f"P95: {summary['p95']:.4f} ms")
    print(f"P99: {summary['p99']:.4f} ms")

    print(f"Median speedup: {reference_summary['median'] / summary['median']:.2f}x")

    print(f"Shortlist median: {shortlist_summary['median']:.4f} ms")

    print(f"Mean comparisons: {np.mean(comparisons):.2f}")

    print(f"Mean shortlisted templates: {np.mean(template_counts):.2f}")

    print(f"Descriptor memory: {classifier.descriptor_memory_bytes / 1024:.2f} KiB")

    print(f"Throughput: {1000 / summary['mean']:.2f} candidates/s")

    cache = classifier.cache_info()
    accesses = cache.hits + cache.misses

    if accesses:
        print(f"Cache hit rate: {cache.hits / accesses:.2%}")

    print("Failures:")

    for (expected, predicted), count in sorted(failures.items()):
        print(f"  {expected} -> {predicted}: {count}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("--samples must be positive")

    registry = SpriteRegistry(args.directory)

    reference = SpriteAppearanceClassifier(registry)

    budgets = (
        (2, 1),
        (3, 1),
        (4, 2),
        (6, 2),
    )

    for disturbed in (False, True):
        name = "COMBINED" if disturbed else "CLEAN"

        print(f"\n========== {name} ==========")

        observations = build_observations(
            reference,
            args.samples,
            args.seed,
            disturbed,
        )

        print(f"Observations: {len(observations)}")

        reference.clear_cache()

        results, summary = evaluate_reference(
            reference,
            observations,
        )

        for species_limit, template_limit in budgets:
            print(
                f"\n========== "
                f"{species_limit} SPECIES x "
                f"{template_limit} TEMPLATES "
                f"=========="
            )

            classifier = OptimizedAppearanceClassifier(
                registry,
                shortlist_config=ShortlistConfig(
                    species_limit=species_limit,
                    templates_per_species=template_limit,
                ),
            )

            evaluate_optimized(
                classifier,
                observations,
                results,
                summary,
            )


if __name__ == "__main__":
    main()
