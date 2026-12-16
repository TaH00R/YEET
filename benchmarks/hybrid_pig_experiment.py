import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from yeet.vision.detectors.hybrid_pigs import HybridPigDetector
from yeet.vision.detectors.pigs import PigDetector


def measure(detector, image, iterations):
    timings = []

    result = detector.detect(image)

    for _ in range(iterations):
        started = perf_counter()

        result = detector.detect(image)

        timings.append((perf_counter() - started) * 1000)

    return result, median(timings)


def annotate(image, detections, output):
    frame = image.copy()

    for index, detection in enumerate(detections, 1):
        x, y, w, h = detection.bbox

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            f"P{index}:{detection.score:.2f}",
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
        )

    cv2.imwrite(str(output), frame)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates/pigs"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/hybrid_pigs"),
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline = PigDetector()

    hybrid = HybridPigDetector(args.templates)

    for index, path in enumerate(args.images, 1):
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot load {path}")

        original, original_ms = measure(
            baseline,
            image,
            args.iterations,
        )

        improved, improved_ms = measure(
            hybrid,
            image,
            args.iterations,
        )

        print(f"\n========== IMAGE {index} ==========")
        print(f"Path: {path}")

        print(f"Baseline: {original.count} pigs | {original_ms:.3f} ms")

        print(f"Hybrid:   {improved.count} pigs | {improved_ms:.3f} ms")

        for item in improved.detections:
            print(
                f"  Center: {item.center} | Box: {item.bbox} | Score: {item.score:.4f}"
            )

        annotate(
            image,
            original.detections,
            args.output / f"{index:03d}_baseline.png",
        )

        annotate(
            image,
            improved.detections,
            args.output / f"{index:03d}_hybrid.png",
        )

    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
