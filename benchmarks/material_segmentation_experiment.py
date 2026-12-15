import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.materials import MaterialDetector
from yeet.world.entities import Material

MATERIALS = (
    Material.WOOD,
    Material.STONE,
    Material.ICE,
)

COLORS = {
    Material.WOOD: (0, 165, 255),
    Material.STONE: (180, 180, 180),
    Material.ICE: (255, 255, 0),
}

LABELS = (
    "wood",
    "stone",
    "ice",
    "terrain",
    "background",
    "unknown",
)


def evaluate_samples(detector, path):
    samples = json.loads(path.read_text())

    hsv = np.asarray(
        [sample["hsv"] for sample in samples],
        dtype=np.uint8,
    ).reshape(-1, 1, 3)

    result = detector.segment_hsv(hsv)

    confusion = Counter()

    for i, sample in enumerate(samples):
        actual = sample["material"]
        predicted = result.classify(0, i).value

        confusion[actual, predicted] += 1

    print("\n========== CALIBRATION ==========")
    print(f"Samples: {len(samples)}")

    print(f"{'Actual':<12}" + "".join(f"{label:>12}" for label in LABELS))

    for actual in LABELS:
        print(
            f"{actual:<12}"
            + "".join(f"{confusion[actual, predicted]:>12}" for predicted in LABELS)
        )

    correct = 0

    for (actual, predicted), count in confusion.items():
        expected = actual if actual in ("wood", "stone", "ice") else "unknown"

        if expected == predicted:
            correct += count

    print(f"\nCalibration accuracy: {100 * correct / len(samples):.4f}%")

    for material in MATERIALS:
        name = material.value

        tp = confusion[name, name]

        actual_count = sum(
            count for (actual, _), count in confusion.items() if actual == name
        )

        predicted_count = sum(
            count for (_, predicted), count in confusion.items() if predicted == name
        )

        precision = tp / max(1, predicted_count)
        recall = tp / max(1, actual_count)

        f1 = 2 * precision * recall / max(1e-12, precision + recall)

        print(
            f"{name.upper():8s} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f}"
        )


def evaluate_image(
    detector,
    path,
    output,
    iterations,
):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    for _ in range(5):
        detector.segment(image)

    durations = []

    for _ in range(iterations):
        start = perf_counter_ns()
        result = detector.segment(image)
        durations.append((perf_counter_ns() - start) / 1e6)

    overlay = image.copy()
    material_map = np.zeros_like(image)

    directory = output / path.stem
    directory.mkdir(parents=True, exist_ok=True)

    print(f"\n========== {path.stem.upper()} ==========")

    for material in MATERIALS:
        mask = result.mask(material)

        material_map[mask != 0] = COLORS[material]
        overlay[mask != 0] = COLORS[material]

        cv2.imwrite(
            str(directory / f"{material.value}_mask.png"),
            mask,
        )

        print(
            f"{material.value:8s} | "
            f"Pixels: {result.pixel_count(material):8d} | "
            f"Coverage: {result.coverage(material):.4%}"
        )

    blended = cv2.addWeighted(
        image,
        0.55,
        overlay,
        0.45,
        0,
    )

    cv2.imwrite(
        str(directory / "overlay.png"),
        blended,
    )

    cv2.imwrite(
        str(directory / "material_map.png"),
        material_map,
    )

    cv2.imwrite(
        str(directory / "combined_mask.png"),
        result.combined,
    )

    values = np.asarray(durations)

    median = float(np.median(values))

    print(f"Median: {median:.3f} ms")
    print(f"Mean: {values.mean():.3f} ms")
    print(f"P95: {np.percentile(values, 95):.3f} ms")
    print(f"P99: {np.percentile(values, 99):.3f} ms")
    print(f"FPS: {1000 / median:.2f}")

    return median


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("data/calibration/material_samples.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/materials"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    detector = MaterialDetector()

    evaluate_samples(detector, args.samples)

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    medians = [
        evaluate_image(
            detector,
            path,
            args.output,
            args.iterations,
        )
        for path in paths
    ]

    print("\n========== SUMMARY ==========")
    print(f"Levels: {len(paths)}")
    print(f"Median level latency: {np.median(medians):.3f} ms")
    print(f"Worst level latency: {max(medians):.3f} ms")

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
