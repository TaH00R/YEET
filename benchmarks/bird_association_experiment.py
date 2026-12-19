import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.bird_association import (
    BirdComponentAssociator,
)
from yeet.vision.detectors.birds import (
    BirdDetector,
    BirdDetectorConfig,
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


def measure(operation, iterations):
    for _ in range(10):
        operation()

    samples = np.empty(iterations, dtype=np.float64)

    for index in range(iterations):
        start = perf_counter_ns()
        operation()
        samples[index] = (perf_counter_ns() - start) / 1000

    return (
        float(np.median(samples)),
        float(np.percentile(samples, 95)),
        float(np.percentile(samples, 99)),
    )


def translate(detection, dx, dy):
    component = detection.features.component

    component = replace(
        component,
        x=component.x + dx,
        y=component.y + dy,
        center_x=component.center_x + dx,
        center_y=component.center_y + dy,
    )

    return replace(
        detection,
        features=replace(
            detection.features,
            component=component,
        ),
    )


def annotate(image, result):
    output = image.copy()

    for association in result.fragments:
        x, y, width, height = association.fragment.bbox

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 0, 255),
            2,
        )

        cv2.line(
            output,
            tuple(map(round, association.fragment.center)),
            tuple(map(round, association.parent.center)),
            (0, 165, 255),
            1,
        )

    for detection in result.detections:
        x, y, width, height = detection.bbox

        cv2.rectangle(
            output,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            1,
        )

        cv2.putText(
            output,
            detection.kind,
            (x, max(12, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return output


def run_scene(
    path,
    output,
    detector,
    slingshot_detector,
    associator,
    iterations,
):
    image = load_image(path)
    hsv = bgr_to_hsv_opencv(image)

    slingshot = slingshot_detector.detect(image)
    contextual = detector.detect_hsv(hsv, slingshot)

    candidates = contextual.detections
    result = associator.associate(candidates)

    print(f"\n========== {path} ==========")
    print(f"Fallback: {contextual.used_fallback}")
    print(f"Input candidates: {result.input_count}")
    print(f"Retained candidates: {result.count}")
    print(f"Associated fragments: {result.removed_count}")
    print(f"Candidate reduction: {result.reduction:.2%}")
    print(f"Pair comparisons: {result.comparisons}")

    print(f"Before: {dict(Counter(d.kind for d in candidates))}")

    print(f"After: {dict(Counter(d.kind for d in result.detections))}")

    print("\n========== FRAGMENTS ==========")

    for association in result.fragments:
        print(
            f"{association.fragment.kind} "
            f"{association.fragment.bbox} -> "
            f"{association.parent.kind} "
            f"{association.parent.bbox} | "
            f"containment={association.containment:.3f} | "
            f"area_ratio={association.area_ratio:.3f} | "
            f"distance={association.normalized_distance:.3f}"
        )

    median, p95, p99 = measure(
        lambda: associator.associate(candidates),
        iterations,
    )

    print("\n========== ASSOCIATION PERFORMANCE ==========")
    print(f"Median: {median:.3f} us")
    print(f"P95: {p95:.3f} us")
    print(f"P99: {p99:.3f} us")

    print(
        "Accounting invariant: "
        f"{result.count + result.removed_count == len(candidates)}"
    )

    output.mkdir(parents=True, exist_ok=True)

    destination = output / "associated.png"

    if not cv2.imwrite(
        str(destination),
        annotate(image, result),
    ):
        raise RuntimeError(f"Unable to save {destination}")

    print(f"Saved: {destination}")

    return candidates


def run_scaling(associator, candidates, iterations):
    print("\n========== ASSOCIATION SCALING ==========")

    if not candidates:
        print("No candidates available")
        return

    for count in (10, 25, 50, 100, 250, 500):
        scene = tuple(
            translate(
                candidates[index % len(candidates)],
                index * 200,
                0,
            )
            for index in range(count)
        )

        result = associator.associate(scene)

        median, p95, p99 = measure(
            lambda scene=scene: associator.associate(scene),
            iterations,
        )

        print(
            f"Candidates: {count:4d} | "
            f"Comparisons: {result.comparisons:7d} | "
            f"Retained: {result.count:4d} | "
            f"Median: {median:10.3f} us | "
            f"P95: {p95:10.3f} us | "
            f"P99: {p99:10.3f} us"
        )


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
        default=1000,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/bird_association"),
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be positive")

    detector = ContextualBirdDetector(
        BirdDetector(
            BirdDetectorConfig(
                profiles=universal_profiles(),
            )
        )
    )

    slingshot_detector = SlingshotDetector(
        load_image(args.template),
        SlingshotConfig(
            search_roi=(0.10, 0.25, 0.50, 0.95),
        ),
    )

    associator = BirdComponentAssociator()
    scaling_candidates = ()

    print("========== BENCHMARK CONFIGURATION ==========")
    print(f"OpenCV: {cv2.__version__}")
    print(f"Iterations: {args.iterations}")
    print("Timing scope: component association only")

    for index, path in enumerate(args.images, start=1):
        candidates = run_scene(
            path,
            args.output / f"{index:02d}_{path.stem}",
            detector,
            slingshot_detector,
            associator,
            args.iterations,
        )

        if not scaling_candidates and candidates:
            scaling_candidates = candidates

    run_scaling(
        associator,
        scaling_candidates,
        min(args.iterations, 100),
    )


if __name__ == "__main__":
    main()
