import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.block_decomposition import (
    BlockDecomposer,
    DecompositionConfig,
)
from yeet.vision.detectors.blocks import (
    BlockDetector,
    BlockShape,
)
from yeet.world.entities import Material

COLORS = {
    Material.WOOD: (0, 165, 255),
    Material.STONE: (190, 190, 190),
    Material.ICE: (255, 255, 0),
}


def extract_component(mask, bbox):
    x, y, width, height = bbox

    roi = mask[y : y + height, x : x + width]

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        roi,
        connectivity=8,
    )

    if count <= 1:
        return np.zeros_like(roi)

    index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    return (labels == index).astype(np.uint8) * 255


def evaluate_level(
    image_path,
    mask_directory,
    output,
    detector,
    decomposer,
    iterations,
):
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read {image_path}")

    annotated = image.copy()
    reconstruction = np.zeros_like(image)
    residual_map = np.zeros_like(image)

    report = {
        "level": image_path.stem,
        "materials": {},
    }

    workloads = []

    for material in COLORS:
        path = mask_directory / image_path.stem / f"{material.value}_mask.png"

        mask = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise RuntimeError(f"Cannot read {path}")

        candidates = detector.detect_mask(
            mask,
            material,
        )

        composites = [
            candidate
            for candidate in candidates
            if candidate.shape == BlockShape.COMPOSITE
        ]

        workloads.extend(
            (
                material,
                candidate,
                extract_component(mask, candidate.bbox),
            )
            for candidate in composites
        )

        report["materials"][material.value] = {
            "composites": len(composites),
            "rectangles": 0,
            "original_pixels": 0,
            "explained_pixels": 0,
            "regions": [],
        }

    def run():
        results = []

        for material, candidate, component in workloads:
            result = decomposer.decompose(
                component,
                offset=candidate.bbox[:2],
            )

            results.append((material, candidate, result))

        return results

    durations = []

    for _ in range(iterations):
        start = perf_counter_ns()

        results = run()

        durations.append((perf_counter_ns() - start) / 1e6)

    for material, candidate, result in results:
        stats = report["materials"][material.value]

        stats["rectangles"] += len(result.rectangles)

        stats["original_pixels"] += result.original_pixels

        stats["explained_pixels"] += result.explained_pixels

        color = COLORS[material]

        for region in result.rectangles:
            x, y, width, height = region.bbox

            cv2.rectangle(
                annotated,
                (x, y),
                (x + width - 1, y + height - 1),
                color,
                2,
            )

            reconstruction[
                y : y + height,
                x : x + width,
            ] = color

            stats["regions"].append(asdict(region))

        x, y, width, height = candidate.bbox

        roi = residual_map[
            y : y + height,
            x : x + width,
        ]

        roi[result.residual != 0] = (0, 0, 255)

    print(f"\n========== {image_path.stem.upper()} ==========")

    total_original = 0
    total_explained = 0
    total_rectangles = 0

    for material, stats in report["materials"].items():
        original = stats["original_pixels"]
        explained = stats["explained_pixels"]

        coverage = explained / max(1, original)

        stats["coverage"] = coverage

        total_original += original
        total_explained += explained
        total_rectangles += stats["rectangles"]

        print(
            f"{material.upper():8s} | "
            f"Composites: {stats['composites']:3d} | "
            f"Rectangles: {stats['rectangles']:3d} | "
            f"Coverage: {coverage:7.2%}"
        )

    coverage = total_explained / max(1, total_original)

    report["rectangles"] = total_rectangles
    report["coverage"] = coverage
    report["original_pixels"] = total_original
    report["explained_pixels"] = total_explained

    report["median_ms"] = float(np.median(durations))

    report["p95_ms"] = float(np.percentile(durations, 95))

    directory = output / image_path.stem
    directory.mkdir(parents=True, exist_ok=True)

    for name, frame in (
        ("annotated", annotated),
        ("reconstruction", reconstruction),
        ("residual", residual_map),
    ):
        cv2.imwrite(
            str(directory / f"{name}.png"),
            frame,
        )

    (directory / "report.json").write_text(json.dumps(report, indent=2))

    print(f"Rectangles: {total_rectangles}")
    print(f"Coverage: {coverage:.2%}")
    print(f"Median: {report['median_ms']:.3f} ms")
    print(f"P95: {report['p95_ms']:.3f} ms")

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--masks",
        type=Path,
        default=Path("data/evaluation/material_filter"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/decomposition"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--min-side",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--min-area",
        type=int,
        default=60,
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No level screenshots found")

    detector = BlockDetector()

    decomposer = BlockDecomposer(
        DecompositionConfig(
            min_area=args.min_area,
            min_side=args.min_side,
        )
    )

    reports = [
        evaluate_level(
            path,
            args.masks,
            args.output,
            detector,
            decomposer,
            args.iterations,
        )
        for path in paths
    ]

    original = sum(report["original_pixels"] for report in reports)

    explained = sum(report["explained_pixels"] for report in reports)

    print("\n========== SUMMARY ==========")

    print(f"Levels: {len(reports)}")

    print(f"Extracted rectangles: {sum(r['rectangles'] for r in reports)}")

    print(f"Weighted coverage: {explained / max(1, original):.2%}")

    print(
        f"Median level latency: {np.median([r['median_ms'] for r in reports]):.3f} ms"
    )

    (args.output / "summary.json").write_text(json.dumps(reports, indent=2))

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
