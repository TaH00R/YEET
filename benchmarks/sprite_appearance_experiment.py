import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.sprite_appearance import (
    SpriteAppearanceClassifier,
)
from yeet.vision.sprite_registry import (
    SPECIES,
    SpriteRegistry,
)


def generate_observation(
    sprite,
    rng,
    scale,
    brightness,
    noise,
    jitter,
):
    width = max(8, round(sprite.width * scale))
    height = max(8, round(sprite.height * scale))

    frame_width = width + 100
    frame_height = height + 100

    colour = rng.integers(
        30,
        240,
        size=3,
        dtype=np.uint8,
    )

    frame = np.empty(
        (frame_height, frame_width, 3),
        dtype=np.uint8,
    )

    frame[:] = colour

    template = cv2.resize(
        sprite.image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )

    mask = cv2.resize(
        sprite.mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    template = np.clip(
        template.astype(np.float32) * brightness,
        0,
        255,
    ).astype(np.uint8)

    x = y = 50

    region = frame[
        y : y + height,
        x : x + width,
    ]

    region[mask > 0] = template[mask > 0]

    if noise > 0:
        perturbation = rng.normal(
            0,
            noise,
            frame.shape,
        )

        frame = np.clip(
            frame.astype(np.float32) + perturbation,
            0,
            255,
        ).astype(np.uint8)

    dx = int(rng.integers(-jitter, jitter + 1))
    dy = int(rng.integers(-jitter, jitter + 1))

    bbox = (
        x + dx,
        y + dy,
        width,
        height,
    )

    return frame, bbox


def report_latency(samples):
    values = np.asarray(samples)

    print(f"Mean:   {values.mean():.4f} ms")
    print(f"Median: {np.median(values):.4f} ms")
    print(f"P95:    {np.percentile(values, 95):.4f} ms")
    print(f"P99:    {np.percentile(values, 99):.4f} ms")


def evaluate(
    classifier,
    rng,
    samples,
    brightness_range,
    noise,
    jitter,
):
    confusion = defaultdict(int)

    latency = []
    comparisons = []

    correct = 0
    rejected = 0
    total = 0

    by_species = defaultdict(lambda: [0, 0, 0])

    for species in SPECIES:
        templates = tuple(
            sprite for sprite in classifier.templates if sprite.species == species
        )

        if not templates:
            continue

        for _ in range(samples):
            sprite = templates[int(rng.integers(len(templates)))]

            scale = float(rng.uniform(0.3, 0.9))

            brightness = float(rng.uniform(*brightness_range))

            image, bbox = generate_observation(
                sprite,
                rng,
                scale,
                brightness,
                noise,
                jitter,
            )

            start = perf_counter_ns()

            result = classifier.classify(
                image,
                bbox,
            )

            latency.append((perf_counter_ns() - start) / 1e6)

            comparisons.append(result.comparisons)

            predicted = result.species

            confusion[(species, predicted)] += 1

            total += 1
            by_species[species][0] += 1

            if predicted == species:
                correct += 1
                by_species[species][1] += 1

            if predicted == "unknown":
                rejected += 1
                by_species[species][2] += 1

    if not total:
        raise RuntimeError("No benchmark observations")

    print(f"Samples: {total}")
    print(f"Correct: {correct}")
    print(f"Rejected: {rejected}")
    print(f"Misclassified: {total - correct - rejected}")
    print(f"Accuracy: {correct / total:.2%}")
    print(f"Coverage: {(total - rejected) / total:.2%}")

    if total > rejected:
        print(f"Accepted accuracy: {correct / (total - rejected):.2%}")

    print("\nSpecies metrics:")

    f1_values = []

    for species in SPECIES:
        count, hits, abstentions = by_species[species]

        if not count:
            continue

        predicted_count = sum(
            value for (_, predicted), value in confusion.items() if predicted == species
        )

        precision = hits / predicted_count if predicted_count else 0.0

        recall = hits / count

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        f1_values.append(f1)

        print(
            f"  {species:8s} "
            f"P={precision:.3f} "
            f"R={recall:.3f} "
            f"F1={f1:.3f} "
            f"Rejected={abstentions}"
        )

    print(f"\nMacro F1: {np.mean(f1_values):.4f}")

    print("\nConfusions:")

    for (expected, predicted), count in sorted(confusion.items()):
        if expected != predicted:
            print(f"  {expected} -> {predicted}: {count}")

    print("\nLatency:")

    report_latency(latency)

    print(f"Mean template comparisons: {np.mean(comparisons):.2f}")

    print(f"Throughput: {1000 / np.mean(latency):.2f} candidates/s")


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
        default=20,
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

    classifier = SpriteAppearanceClassifier(registry)

    rng = np.random.default_rng(args.seed)

    print("========== APPEARANCE CLASSIFIER ==========")
    print(f"Registered sprites: {registry.count}")
    print(f"Recognition templates: {len(classifier.templates)}")
    print(f"Missing species: {registry.missing_species}")

    experiments = (
        ("CLEAN", (1.0, 1.0), 0.0, 0),
        ("LIGHTING", (0.75, 1.15), 0.0, 0),
        ("NOISE", (0.9, 1.1), 5.0, 0),
        ("LOCALIZATION ERROR", (0.9, 1.1), 3.0, 3),
        ("COMBINED", (0.7, 1.2), 8.0, 4),
    )

    for name, brightness, noise, jitter in experiments:
        print(f"\n========== {name} ==========")

        evaluate(
            classifier,
            rng,
            args.samples,
            brightness,
            noise,
            jitter,
        )

    print("\n========== CACHE ==========")

    info = classifier.cache_info()

    total = info.hits + info.misses

    print(f"Hits: {info.hits}")
    print(f"Misses: {info.misses}")
    print(f"Entries: {info.currsize}")
    print(f"Capacity: {info.maxsize}")

    if total:
        print(f"Hit rate: {info.hits / total:.2%}")


if __name__ == "__main__":
    main()
