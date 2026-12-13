import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.pigs import PigDetector


def save_image(
    path: Path,
    image: np.ndarray,
) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/pigs"),
    )

    args = parser.parse_args()

    image = cv2.imread(str(args.image))

    if image is None:
        raise RuntimeError(f"Failed to load {args.image}")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    detector = PigDetector()

    result = detector.detect(image)

    print("========== PIG DETECTION ==========")
    print(f"Image: {args.image}")
    print(f"Components: {result.total_components}")
    print(f"Geometry candidates: {result.geometry_candidates}")
    print(f"Detected pigs: {result.count}")

    visualization = image.copy()

    records = []

    for index, detection in enumerate(
        result.detections,
        start=1,
    ):
        x, y, width, height = detection.bbox

        center_x, center_y = detection.center

        features = detection.features

        records.append(
            {
                "id": index,
                "type": detection.kind,
                "center": [
                    center_x,
                    center_y,
                ],
                "bbox": list(detection.bbox),
                "area": detection.area,
                "circularity": features.circularity,
                "solidity": features.solidity,
                "fill_ratio": features.fill_ratio,
                "score": detection.score,
            }
        )

        cv2.rectangle(
            visualization,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            2,
        )

        cv2.circle(
            visualization,
            (
                round(center_x),
                round(center_y),
            ),
            3,
            (0, 0, 255),
            -1,
        )

        cv2.putText(
            visualization,
            f"Pig {index} | {detection.score:.3f}",
            (x, max(15, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        print(
            f"\nPig {index}\n"
            f"Center: ({center_x:.2f}, "
            f"{center_y:.2f})\n"
            f"Bounding box: {detection.bbox}\n"
            f"Area: {detection.area}\n"
            f"Score: {detection.score:.4f}"
        )

    save_image(
        args.output / "annotated.png",
        visualization,
    )

    save_image(
        args.output / "raw_mask.png",
        result.raw_mask,
    )

    save_image(
        args.output / "cleaned_mask.png",
        result.cleaned_mask,
    )

    (args.output / "detections.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )

    for _ in range(10):
        detector.detect(image)

    timings = []

    for _ in range(100):
        start = perf_counter_ns()

        detector.detect(image)

        timings.append((perf_counter_ns() - start) / 1e6)

    median = float(np.median(timings))

    print("\n========== PERFORMANCE ==========")
    print(f"Median: {median:.4f} ms")
    print(f"Mean: {np.mean(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")
    print(f"P99: {np.percentile(timings, 99):.4f} ms")
    print(f"Min: {np.min(timings):.4f} ms")
    print(f"Max: {np.max(timings):.4f} ms")
    print(f"Throughput: {1000 / median:.2f} frames/s")

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
