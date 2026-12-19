import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
    bbox_iou,
    universal_profiles,
)
from yeet.vision.detectors.pigs import PigDetector

COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "blue": (255, 180, 0),
    "black": (80, 80, 80),
    "white": (255, 255, 255),
    "green": (0, 180, 0),
    "terence": (30, 30, 150),
    "orange": (0, 140, 255),
    "pink": (200, 80, 255),
    "pig": (0, 255, 0),
}


def benchmark(detector, hsv, iterations):
    for _ in range(5):
        detector.detect_hsv(hsv)

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()
        detector.detect_hsv(hsv)
        timings.append((perf_counter_ns() - start) / 1e6)

    median = float(np.median(timings))

    return {
        "median": median,
        "mean": float(np.mean(timings)),
        "p95": float(np.percentile(timings, 95)),
        "p99": float(np.percentile(timings, 99)),
        "fps": 1000 / median,
    }


def print_performance(name, metrics):
    print(f"\n{name}")
    print(f"Median: {metrics['median']:.4f} ms")
    print(f"Mean: {metrics['mean']:.4f} ms")
    print(f"P95: {metrics['p95']:.4f} ms")
    print(f"P99: {metrics['p99']:.4f} ms")
    print(f"Throughput: {metrics['fps']:.2f} frames/s")


def annotate(image, detections):
    output = image.copy()

    for index, detection in enumerate(detections, start=1):
        x, y, width, height = detection.bbox
        cx, cy = detection.center
        color = COLORS.get(detection.kind, (255, 255, 255))

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            color,
            2,
        )

        cv2.circle(
            output,
            (round(cx), round(cy)),
            3,
            color,
            -1,
        )

        label = f"{index}: {detection.kind} {detection.score:.2f}"

        origin = (x, max(15, y - 7))

        cv2.putText(
            output,
            label,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            label,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    return output


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def compare_scene(path, output, iterations):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Failed to load {path}")

    hsv = bgr_to_hsv_opencv(image)

    baseline_detector = BirdDetector()

    universal_detector = BirdDetector(
        BirdDetectorConfig(
            profiles=universal_profiles(),
        )
    )

    pig_detector = PigDetector()

    baseline = baseline_detector.detect_hsv(hsv)
    universal = universal_detector.detect_hsv(hsv)
    pigs = pig_detector.detect_hsv(hsv)

    baseline_counts = Counter(detection.kind for detection in baseline.detections)

    universal_counts = Counter(detection.kind for detection in universal.detections)

    retained = sum(
        any(
            candidate.kind == detection.kind
            and bbox_iou(candidate.bbox, detection.bbox) >= 0.5
            for candidate in universal.detections
        )
        for detection in baseline.detections
    )

    additional = [
        detection
        for detection in universal.detections
        if not any(
            bbox_iou(detection.bbox, previous.bbox) >= 0.5
            for previous in baseline.detections
        )
    ]

    pig_conflicts = [
        detection
        for detection in universal.detections
        if any(bbox_iou(detection.bbox, pig.bbox) >= 0.3 for pig in pigs.detections)
    ]

    print(f"\n{'=' * 60}")
    print(f"SCENE: {path}")
    print(f"{'=' * 60}")

    print(f"Resolution: {image.shape[1]}x{image.shape[0]}")
    print(f"Baseline birds: {baseline.count}")
    print(f"Universal birds: {universal.count}")
    print(f"Detected pigs: {pigs.count}")
    print(f"Baseline distribution: {dict(baseline_counts)}")
    print(f"Universal distribution: {dict(universal_counts)}")
    print(f"Baseline retained: {retained}/{baseline.count}")
    print(f"Additional candidates: {len(additional)}")
    print(f"Pig conflicts: {len(pig_conflicts)}")
    print(f"Baseline components: {baseline.total_components}")
    print(f"Universal components: {universal.total_components}")
    print(f"Geometry candidates: {universal.geometry_candidates}")

    print("\n========== UNIVERSAL DETECTIONS ==========")

    for index, detection in enumerate(
        universal.detections,
        start=1,
    ):
        cx, cy = detection.center

        print(
            f"{index:3d} | "
            f"{detection.kind:8s} | "
            f"center=({cx:.1f}, {cy:.1f}) | "
            f"bbox={detection.bbox} | "
            f"area={detection.area} | "
            f"score={detection.score:.4f}"
        )

    print("\n========== PIG CONFLICTS ==========")

    for detection in pig_conflicts:
        print(f"{detection.kind} | bbox={detection.bbox} | score={detection.score:.4f}")

    baseline_metrics = benchmark(
        baseline_detector,
        hsv,
        iterations,
    )

    universal_metrics = benchmark(
        universal_detector,
        hsv,
        iterations,
    )

    print("\n========== PERFORMANCE ==========")

    print_performance("Baseline", baseline_metrics)
    print_performance("Universal", universal_metrics)

    slowdown = universal_metrics["median"] / baseline_metrics["median"]

    print(f"\nUniversal slowdown: {slowdown:.2f}x")

    output.mkdir(parents=True, exist_ok=True)

    save_image(
        output / "original.png",
        image,
    )

    save_image(
        output / "baseline.png",
        annotate(
            image,
            baseline.detections + pigs.detections,
        ),
    )

    save_image(
        output / "universal.png",
        annotate(
            image,
            universal.detections + pigs.detections,
        ),
    )

    save_image(
        output / "additional.png",
        annotate(image, additional),
    )

    save_image(
        output / "conflicts.png",
        annotate(
            image,
            tuple(pig_conflicts) + pigs.detections,
        ),
    )

    for kind, mask in universal.cleaned_masks.items():
        save_image(
            output / f"{kind.value}_mask.png",
            mask,
        )

    print(f"\nResults saved to {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/universal"),
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be positive")

    for index, path in enumerate(args.images, start=1):
        compare_scene(
            path,
            args.output / f"{index:02d}_{path.stem}",
            args.iterations,
        )


if __name__ == "__main__":
    main()
