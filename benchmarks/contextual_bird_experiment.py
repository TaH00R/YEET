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
from yeet.vision.detectors.contextual_birds import (
    ContextualBirdDetector,
)
from yeet.vision.detectors.slingshot import (
    SlingshotConfig,
    SlingshotDetector,
)


def load_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Unable to load {path}")

    return image


def summarize(samples):
    values = np.asarray(samples, dtype=np.float64)

    median = float(np.median(values))

    return {
        "median": median,
        "mean": float(np.mean(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "fps": 1000.0 / median,
    }


def measure_pair(full, contextual, hsv, sling, iterations):
    for _ in range(5):
        full.detect_hsv(hsv)
        contextual.detect_hsv(hsv, sling)

    full_times = []
    contextual_times = []

    operations = (
        (lambda: full.detect_hsv(hsv), full_times),
        (
            lambda: contextual.detect_hsv(hsv, sling),
            contextual_times,
        ),
    )

    for index in range(iterations):
        ordered = operations if index % 2 == 0 else operations[::-1]

        for operation, timings in ordered:
            start = perf_counter_ns()
            operation()
            elapsed = perf_counter_ns() - start

            timings.append(elapsed / 1e6)

    return summarize(full_times), summarize(contextual_times)


def print_metrics(name, metrics):
    print(f"\n{name}")
    print(f"Median: {metrics['median']:.4f} ms")
    print(f"Mean: {metrics['mean']:.4f} ms")
    print(f"P95: {metrics['p95']:.4f} ms")
    print(f"P99: {metrics['p99']:.4f} ms")
    print(f"Throughput: {metrics['fps']:.2f} frames/s")


def annotate(image, result):
    output = image.copy()
    region = result.region

    cv2.rectangle(
        output,
        (region.x0, region.y0),
        (region.x1 - 1, region.y1 - 1),
        (255, 255, 0),
        2,
    )

    for detection in result.detections:
        x, y, width, height = detection.bbox

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            output,
            f"{detection.kind} {detection.score:.2f}",
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            f"{detection.kind} {detection.score:.2f}",
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return output


def run_scene(
    path,
    output,
    slingshot_detector,
    baseline_detector,
    full_detector,
    contextual_detector,
    iterations,
):
    image = load_image(path)
    hsv = bgr_to_hsv_opencv(image)

    start = perf_counter_ns()
    slingshot = slingshot_detector.detect(image)
    localization_ms = (perf_counter_ns() - start) / 1e6

    baseline = baseline_detector.detect_hsv(hsv)
    full = full_detector.detect_hsv(hsv)
    contextual = contextual_detector.detect_hsv(
        hsv,
        slingshot,
    )

    retained = sum(
        any(
            candidate.kind == detection.kind
            and bbox_iou(candidate.bbox, detection.bbox) >= 0.5
            for candidate in contextual.detections
        )
        for detection in baseline.detections
    )

    print(f"\n{'=' * 60}")
    print(f"SCENE: {path}")
    print(f"{'=' * 60}")

    print(f"Slingshot: {slingshot}")
    print(f"Localization: {localization_ms:.4f} ms")
    print(f"Fallback: {contextual.used_fallback}")
    print(f"Search region: {contextual.region.bbox}")
    print(f"Frame pixels: {contextual.frame_area:,}")
    print(f"Processed pixels: {contextual.processed_pixels:,}")
    print(f"Pixel reduction: {contextual.pixel_reduction:.2%}")

    print("\n========== CANDIDATES ==========")

    print(f"Red-only baseline: {baseline.count}")
    print(f"Full universal: {full.count}")
    print(f"Contextual universal: {contextual.count}")
    print(f"Baseline retained: {retained}/{baseline.count}")
    print(f"Candidate reduction: {full.count - contextual.count}")
    print(f"Full components: {full.total_components}")

    print(f"Contextual components: {contextual.local_result.total_components}")

    print(f"Species: {dict(Counter(d.kind for d in contextual.detections))}")

    for detection in contextual.detections:
        print(
            f"{detection.kind:8s} | "
            f"center={detection.center} | "
            f"bbox={detection.bbox} | "
            f"score={detection.score:.4f}"
        )

    full_metrics, contextual_metrics = measure_pair(
        full_detector,
        contextual_detector,
        hsv,
        slingshot,
        iterations,
    )

    print("\n========== PERFORMANCE ==========")

    print_metrics("Full universal", full_metrics)
    print_metrics("Contextual universal", contextual_metrics)

    speedup = full_metrics["median"] / contextual_metrics["median"]

    print(f"\nSpeedup: {speedup:.2f}x")

    output.mkdir(parents=True, exist_ok=True)

    destination = output / "contextual.png"

    if not cv2.imwrite(
        str(destination),
        annotate(image, contextual),
    ):
        raise RuntimeError(f"Unable to save {destination}")

    print(f"Results saved to {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/contextual_birds"),
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be positive")

    slingshot_detector = SlingshotDetector(
        load_image(args.template),
        SlingshotConfig(
            search_roi=(0.10, 0.25, 0.50, 0.95),
        ),
    )

    baseline_detector = BirdDetector()

    full_detector = BirdDetector(
        BirdDetectorConfig(
            profiles=universal_profiles(),
        )
    )

    contextual_detector = ContextualBirdDetector(
        full_detector,
    )

    print("========== BENCHMARK CONFIGURATION ==========")
    print(f"OpenCV: {cv2.__version__}")
    print(f"OpenCV threads: {cv2.getNumThreads()}")
    print(f"Iterations: {args.iterations}")
    print("Timing scope: detection with precomputed HSV")
    print("Execution order: alternating")

    for index, path in enumerate(args.images, start=1):
        run_scene(
            path,
            args.output / f"{index:02d}_{path.stem}",
            slingshot_detector,
            baseline_detector,
            full_detector,
            contextual_detector,
            args.iterations,
        )


if __name__ == "__main__":
    main()
