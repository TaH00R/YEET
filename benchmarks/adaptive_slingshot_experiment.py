import argparse
import json
from collections import Counter
from math import hypot
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotConfig,
    AdaptiveSlingshotDetector,
)


def benchmark(detector, image, iterations):
    for _ in range(5):
        detector.detect(image)

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        detector.detect(image)

        timings.append((perf_counter_ns() - start) / 1e6)

    return {
        "median": float(np.median(timings)),
        "mean": float(np.mean(timings)),
        "p95": float(np.percentile(timings, 95)),
        "p99": float(np.percentile(timings, 99)),
    }


def annotate(image, result, expected):
    output = image.copy()

    gx, gy = map(round, expected)

    cv2.drawMarker(
        output,
        (gx, gy),
        (0, 255, 0),
        cv2.MARKER_CROSS,
        20,
        2,
    )

    if result is None:
        cv2.putText(
            output,
            "REJECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

        return output

    x, y, width, height = result.bbox
    ax, ay = map(round, result.anchor)

    cv2.rectangle(
        output,
        (x, y),
        (x + width - 1, y + height - 1),
        (255, 180, 0),
        2,
    )

    cv2.drawMarker(
        output,
        (ax, ay),
        (255, 0, 255),
        cv2.MARKER_CROSS,
        15,
        2,
    )

    cv2.line(
        output,
        (gx, gy),
        (ax, ay),
        (0, 0, 255),
        2,
    )

    cv2.putText(
        output,
        f"{result.method}: {result.score:.3f}",
        (x, max(15, y - 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 180, 0),
        1,
        cv2.LINE_AA,
    )

    return output


def summarize(records):
    total = len(records)

    errors = [record["error"] for record in records if record["error"] is not None]

    methods = Counter(record["method"] for record in records)

    summary = {
        "images": total,
        "accepted": len(errors),
        "rejected": total - len(errors),
        "rejection_rate": ((total - len(errors)) / total),
        "methods": dict(methods),
        "mean_error": (float(np.mean(errors)) if errors else None),
        "rmse": (float(np.sqrt(np.mean(np.square(errors)))) if errors else None),
        "max_error": (float(max(errors)) if errors else None),
    }

    for tolerance in (5, 10, 20):
        summary[f"pck_{tolerance}"] = (
            sum(error <= tolerance for error in errors) / total
        )

    latencies = [
        record["latency"]["median"]
        for record in records
        if record["latency"] is not None
    ]

    summary["median_level_latency"] = float(np.median(latencies)) if latencies else None

    summary["mean_level_latency"] = float(np.mean(latencies)) if latencies else None

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/evaluation/annotations/slingshots.json"),
    )

    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/adaptive_slingshot"),
    )

    parser.add_argument(
        "--silhouette-threshold",
        type=float,
        default=0.60,
    )

    parser.add_argument(
        "--masked-threshold",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        default=0.03,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--no-global-fallback",
        action="store_true",
    )

    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    template = cv2.imread(str(args.template))

    if template is None:
        raise RuntimeError("Missing template")

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))

    if not annotations:
        raise RuntimeError("No annotations")

    config = AdaptiveSlingshotConfig(
        silhouette_threshold=(args.silhouette_threshold),
        masked_threshold=args.masked_threshold,
        ambiguity_margin=args.ambiguity_margin,
        global_fallback=(not args.no_global_fallback),
    )

    detector = AdaptiveSlingshotDetector(
        template,
        config,
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    for item in annotations:
        path = args.images / item["image"]

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Failed to load {path}")

        height, width = image.shape[:2]

        if (width, height) != (
            item["width"],
            item["height"],
        ):
            raise RuntimeError(f"Annotation dimensions mismatch: {path}")

        expected = tuple(item["anchor"])

        result = detector.detect(image)

        print(f"\n========== {path.stem} ==========")

        record = {
            "image": path.name,
            "expected": expected,
            "predicted": None,
            "bbox": None,
            "error": None,
            "score": None,
            "scale": None,
            "method": "rejected",
            "latency": None,
        }

        if result is None:
            print("REJECTED")

        else:
            error = hypot(
                result.anchor[0] - expected[0],
                result.anchor[1] - expected[1],
            )

            record.update(
                predicted=result.anchor,
                bbox=result.bbox,
                error=error,
                score=result.score,
                scale=result.scale,
                method=result.method,
            )

            print(f"Method: {result.method}")
            print(f"Expected: {expected}")
            print(f"Predicted: {result.anchor}")
            print(f"Score: {result.score:.4f}")
            print(f"Scale: {result.scale:.2f}")
            print(f"Error: {error:.4f} px")

        if not args.skip_benchmark:
            latency = benchmark(
                detector,
                image,
                args.iterations,
            )

            record["latency"] = latency

            for key, value in latency.items():
                print(f"{key.upper()}: {value:.4f} ms")

        output = annotate(
            image,
            result,
            expected,
        )

        destination = args.output / f"{path.stem}_annotated.png"

        if not cv2.imwrite(
            str(destination),
            output,
        ):
            raise RuntimeError(f"Failed to save {destination}")

        records.append(record)

    summary = summarize(records)

    print("\n========== SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    (args.output / "results.json").write_text(
        json.dumps(
            {
                "config": {
                    "silhouette_threshold": (config.silhouette_threshold),
                    "masked_threshold": (config.masked_threshold),
                    "ambiguity_margin": (config.ambiguity_margin),
                    "global_fallback": (config.global_fallback),
                },
                "summary": summary,
                "records": records,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
