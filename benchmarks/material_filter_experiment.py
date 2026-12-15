import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.material_filter import MaterialFilter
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


def component_count(mask):
    count, _ = cv2.connectedComponents(
        mask,
        connectivity=8,
    )

    return count - 1


def create_overlay(image, segmentation):
    overlay = image.copy()

    for material in MATERIALS:
        overlay[segmentation.mask(material) != 0] = COLORS[material]

    return cv2.addWeighted(
        image,
        0.55,
        overlay,
        0.45,
        0,
    )


def evaluate_level(
    path,
    detector,
    material_filter,
    output,
    iterations,
):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    raw = detector.segment(image)

    for _ in range(5):
        material_filter.apply(raw)

    filter_times = []
    pipeline_times = []

    for _ in range(iterations):
        start = perf_counter_ns()

        filtered = material_filter.apply(raw)

        filter_times.append((perf_counter_ns() - start) / 1e6)

        start = perf_counter_ns()

        material_filter.apply(detector.segment(image))

        pipeline_times.append((perf_counter_ns() - start) / 1e6)

    directory = output / path.stem
    directory.mkdir(parents=True, exist_ok=True)

    print(f"\n========== {path.stem.upper()} ==========")

    for material in MATERIALS:
        before = raw.mask(material)
        after = filtered.mask(material)

        before_count = cv2.countNonZero(before)
        after_count = cv2.countNonZero(after)

        reduction = (
            100 * (before_count - after_count) / before_count if before_count else 0.0
        )

        before_components = component_count(before)
        after_components = component_count(after)

        print(
            f"{material.value.upper():8s} | "
            f"Pixels: {before_count:8d} -> {after_count:8d} | "
            f"Reduction: {reduction:7.2f}% | "
            f"Components: {before_components:5d} "
            f"-> {after_components:5d}"
        )

        cv2.imwrite(
            str(directory / f"{material.value}_mask.png"),
            after,
        )

    raw_overlay = create_overlay(image, raw)
    filtered_overlay = create_overlay(image, filtered)

    cv2.imwrite(
        str(directory / "before.png"),
        raw_overlay,
    )

    cv2.imwrite(
        str(directory / "after.png"),
        filtered_overlay,
    )

    cv2.imwrite(
        str(directory / "combined_mask.png"),
        filtered.combined,
    )

    filter_times = np.asarray(filter_times)
    pipeline_times = np.asarray(pipeline_times)

    filter_median = float(np.median(filter_times))
    pipeline_median = float(np.median(pipeline_times))

    print(f"Filter median: {filter_median:.3f} ms")

    print(f"Filter P95: {np.percentile(filter_times, 95):.3f} ms")

    print(f"Pipeline median: {pipeline_median:.3f} ms")

    print(f"Pipeline P95: {np.percentile(pipeline_times, 95):.3f} ms")

    return filter_median, pipeline_median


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
        default=Path("data/evaluation/material_filter"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No level screenshots found")

    detector = MaterialDetector()
    material_filter = MaterialFilter()

    results = [
        evaluate_level(
            path,
            detector,
            material_filter,
            args.output,
            args.iterations,
        )
        for path in paths
    ]

    values = np.asarray(results)

    print("\n========== SUMMARY ==========")
    print(f"Levels: {len(paths)}")

    print(f"Median filter latency: {np.median(values[:, 0]):.3f} ms")

    print(f"Median pipeline latency: {np.median(values[:, 1]):.3f} ms")

    print(f"Worst pipeline median: {np.max(values[:, 1]):.3f} ms")

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
