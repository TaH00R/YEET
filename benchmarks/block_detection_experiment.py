import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.blocks import (
    BlockDetector,
    BlockShape,
)
from yeet.vision.detectors.material_filter import MaterialFilter
from yeet.vision.detectors.materials import MaterialDetector
from yeet.world.entities import Material

COLORS = {
    Material.WOOD: (0, 165, 255),
    Material.STONE: (190, 190, 190),
    Material.ICE: (255, 255, 0),
}


def draw_candidate(
    image,
    candidate,
    color,
    index,
):
    polygon = np.rint(np.asarray(candidate.polygon)).astype(np.int32)

    if len(polygon) >= 3:
        cv2.polylines(
            image,
            [polygon],
            True,
            color,
            2,
            cv2.LINE_AA,
        )

    x, y = (round(value) for value in candidate.center)

    cv2.circle(
        image,
        (x, y),
        3,
        color,
        -1,
    )

    cv2.putText(
        image,
        str(index),
        (x + 4, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        color,
        1,
        cv2.LINE_AA,
    )


def statistics(values):
    values = np.asarray(values)

    return {
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def evaluate_level(
    path,
    material_detector,
    material_filter,
    block_detector,
    output,
    iterations,
):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    raw = material_detector.segment(image)
    filtered = material_filter.apply(raw)

    for _ in range(5):
        block_detector.detect(filtered)

    detection_times = []
    pipeline_times = []

    for _ in range(iterations):
        start = perf_counter_ns()

        result = block_detector.detect(filtered)

        detection_times.append((perf_counter_ns() - start) / 1e6)

        start = perf_counter_ns()

        block_detector.detect(material_filter.apply(material_detector.segment(image)))

        pipeline_times.append((perf_counter_ns() - start) / 1e6)

    primitives = image.copy()
    composites = image.copy()
    combined = image.copy()

    for index, candidate in enumerate(
        result.candidates,
        start=1,
    ):
        if candidate.is_primitive:
            color = COLORS[candidate.material]

            draw_candidate(
                primitives,
                candidate,
                color,
                index,
            )

        elif candidate.shape == BlockShape.COMPOSITE:
            color = (0, 0, 255)

            draw_candidate(
                composites,
                candidate,
                color,
                index,
            )

        else:
            color = (255, 0, 255)

            draw_candidate(
                composites,
                candidate,
                color,
                index,
            )

        draw_candidate(
            combined,
            candidate,
            color,
            index,
        )

    directory = output / path.stem
    directory.mkdir(parents=True, exist_ok=True)

    for name, frame in (
        ("primitives", primitives),
        ("composites", composites),
        ("combined", combined),
    ):
        cv2.imwrite(
            str(directory / f"{name}.png"),
            frame,
        )

    detection_stats = statistics(detection_times)
    pipeline_stats = statistics(pipeline_times)

    report = {
        "level": path.stem,
        "candidates": [asdict(candidate) for candidate in result.candidates],
        "primitive_count": len(result.primitives),
        "composite_count": len(result.composites),
        "unknown_count": len(result.unknown),
        "detection_ms": detection_stats,
        "pipeline_ms": pipeline_stats,
    }

    (directory / "detections.json").write_text(json.dumps(report, indent=2))

    print(f"\n========== {path.stem.upper()} ==========")

    for material in COLORS:
        candidates = result.by_material(material)

        primitive_count = sum(candidate.is_primitive for candidate in candidates)

        composite_count = sum(
            candidate.shape == BlockShape.COMPOSITE for candidate in candidates
        )

        unknown_count = len(candidates) - primitive_count - composite_count

        print(
            f"{material.value.upper():8s} | "
            f"Candidates: {len(candidates):3d} | "
            f"Primitives: {primitive_count:3d} | "
            f"Composite: {composite_count:3d} | "
            f"Unknown: {unknown_count:3d}"
        )

    print(f"Total candidates: {len(result.candidates)}")

    print(f"Detection median: {detection_stats['median']:.3f} ms")

    print(f"Detection P95: {detection_stats['p95']:.3f} ms")

    print(f"Pipeline median: {pipeline_stats['median']:.3f} ms")

    print(f"Pipeline P95: {pipeline_stats['p95']:.3f} ms")

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/blocks"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=12,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    if args.threads <= 0:
        parser.error("Threads must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No level screenshots found")

    original_threads = cv2.getNumThreads()
    cv2.setNumThreads(args.threads)

    material_detector = MaterialDetector()
    material_filter = MaterialFilter()
    block_detector = BlockDetector()

    try:
        results = [
            evaluate_level(
                path,
                material_detector,
                material_filter,
                block_detector,
                args.output,
                args.iterations,
            )
            for path in paths
        ]
    finally:
        cv2.setNumThreads(original_threads)

    detection_medians = [report["detection_ms"]["median"] for report in results]

    pipeline_medians = [report["pipeline_ms"]["median"] for report in results]

    print("\n========== SUMMARY ==========")

    print(f"Levels: {len(results)}")

    print(f"Primitives: {sum(r['primitive_count'] for r in results)}")

    print(f"Composites: {sum(r['composite_count'] for r in results)}")

    print(f"Unknown: {sum(r['unknown_count'] for r in results)}")

    print(f"Median detection latency: {np.median(detection_medians):.3f} ms")

    print(f"Median pipeline latency: {np.median(pipeline_medians):.3f} ms")

    print(f"Worst pipeline median: {max(pipeline_medians):.3f} ms")

    (args.output / "summary.json").write_text(json.dumps(results, indent=2))

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
