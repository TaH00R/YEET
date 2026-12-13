import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.detectors.birds import BirdDetector
from yeet.vision.detectors.pigs import PigDetector


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def benchmark(name, operation, iterations=100):
    for _ in range(10):
        operation()

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        operation()

        timings.append((perf_counter_ns() - start) / 1e6)

    median = float(np.median(timings))

    print(f"\n{name}")
    print(f"Median: {median:.4f} ms")
    print(f"Mean: {np.mean(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")
    print(f"P99: {np.percentile(timings, 99):.4f} ms")
    print(f"Throughput: {1000 / median:.2f} frames/s")


def detect_all(image, bird_detector, pig_detector):
    hsv = bgr_to_hsv_opencv(image)

    birds = bird_detector.detect_hsv(hsv)
    pigs = pig_detector.detect_hsv(hsv)

    return birds, pigs


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/combined"),
    )

    args = parser.parse_args()

    image = cv2.imread(str(args.image))

    if image is None:
        raise RuntimeError(f"Failed to load {args.image}")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    bird_detector = BirdDetector()
    pig_detector = PigDetector()

    birds, pigs = detect_all(
        image,
        bird_detector,
        pig_detector,
    )

    print("========== COMBINED DETECTION ==========")
    print(f"Bird components: {birds.total_components}")
    print(f"Bird candidates: {birds.geometry_candidates}")
    print(f"Detected birds: {birds.count}")
    print(f"Detected pigs: {pigs.count}")

    counts = Counter(detection.kind for detection in birds.detections)

    for kind, count in sorted(counts.items()):
        print(f"{kind}: {count}")

    visualization = image.copy()
    records = []

    detections = birds.detections + pigs.detections

    for index, detection in enumerate(
        detections,
        start=1,
    ):
        x, y, width, height = detection.bbox
        center_x, center_y = detection.center

        color = (0, 255, 0) if detection.kind == "pig" else (0, 0, 255)

        cv2.rectangle(
            visualization,
            (x, y),
            (x + width - 1, y + height - 1),
            color,
            2,
        )

        cv2.circle(
            visualization,
            (round(center_x), round(center_y)),
            3,
            color,
            -1,
        )

        cv2.putText(
            visualization,
            f"{detection.kind} {index}",
            (x, max(15, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

        records.append(
            {
                "id": index,
                "type": detection.kind,
                "center": list(detection.center),
                "bbox": list(detection.bbox),
                "area": detection.area,
                "score": detection.score,
                "circularity": (detection.features.circularity),
                "solidity": detection.features.solidity,
                "fill_ratio": detection.features.fill_ratio,
            }
        )

        print(
            f"\n{detection.kind.upper()} {index}"
            f"\nCenter: ({center_x:.2f}, {center_y:.2f})"
            f"\nBBox: {detection.bbox}"
            f"\nArea: {detection.area}"
            f"\nScore: {detection.score:.4f}"
        )

    save_image(
        args.output / "annotated.png",
        visualization,
    )

    for kind, mask in birds.cleaned_masks.items():
        save_image(
            args.output / f"{kind.value}_cleaned.png",
            mask,
        )

    save_image(
        args.output / "pig_cleaned.png",
        pigs.cleaned_mask,
    )

    (args.output / "detections.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )

    print("\n========== PERFORMANCE ==========")

    benchmark(
        "Bird detection",
        lambda: bird_detector.detect(image),
    )

    benchmark(
        "Pig detection",
        lambda: pig_detector.detect(image),
    )

    benchmark(
        "Combined detection (shared HSV)",
        lambda: detect_all(
            image,
            bird_detector,
            pig_detector,
        ),
    )

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
