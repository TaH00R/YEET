import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.block_decomposition import RectangleRegion
from yeet.vision.detectors.block_seams import (
    BlockSeamDetector,
    SeamConfig,
    to_grayscale,
)

COLORS = {
    "wood": (0, 165, 255),
    "stone": (190, 190, 190),
    "ice": (255, 255, 0),
}


def draw_region(image, region, color):
    cv2.rectangle(
        image,
        (region.x, region.y),
        (
            region.x + region.width - 1,
            region.y + region.height - 1,
        ),
        color,
        1,
        cv2.LINE_AA,
    )


def draw_seam(image, split):
    region = split.parent
    seam = split.seam

    if seam.axis == "vertical":
        x = region.x + seam.position

        start = (x, region.y)

        end = (
            x,
            region.y + region.height - 1,
        )
    else:
        y = region.y + seam.position

        start = (region.x, y)

        end = (
            region.x + region.width - 1,
            y,
        )

    cv2.line(
        image,
        start,
        end,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def evaluate_level(
    path,
    report_path,
    output,
    detector,
    iterations,
):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    gray = to_grayscale(image)

    previous = json.loads(report_path.read_text())

    proposals = [
        (material, RectangleRegion(**region))
        for material, stats in previous["materials"].items()
        for region in stats["regions"]
    ]

    def run():
        return [
            (material, detector.refine(gray, region)) for material, region in proposals
        ]

    for _ in range(3):
        run()

    durations = []

    for _ in range(iterations):
        start = perf_counter_ns()

        results = run()

        durations.append((perf_counter_ns() - start) / 1e6)

    before = image.copy()
    after = image.copy()
    seam_map = image.copy()

    reconstruction_before = np.zeros_like(image)
    reconstruction_after = np.zeros_like(image)

    report = {
        "level": path.stem,
        "before": len(proposals),
        "after": 0,
        "splits": 0,
        "materials": {},
    }

    for material, result in results:
        color = COLORS[material]

        draw_region(
            before,
            result.original,
            color,
        )

        original = result.original

        reconstruction_before[
            original.y : original.y + original.height,
            original.x : original.x + original.width,
        ] = color

        stats = report["materials"].setdefault(
            material,
            {
                "before": 0,
                "after": 0,
                "splits": 0,
                "regions": [],
                "seams": [],
            },
        )

        stats["before"] += 1
        stats["after"] += len(result.rectangles)
        stats["splits"] += result.split_count

        report["after"] += len(result.rectangles)
        report["splits"] += result.split_count

        if result.area != original.area:
            raise RuntimeError("Rectangle area mismatch")

        for rectangle in result.rectangles:
            draw_region(after, rectangle, color)

            reconstruction_after[
                rectangle.y : rectangle.y + rectangle.height,
                rectangle.x : rectangle.x + rectangle.width,
            ] = color

            stats["regions"].append(asdict(rectangle))

        for split in result.splits:
            draw_seam(seam_map, split)

            stats["seams"].append(asdict(split))

    equivalent = np.array_equal(
        reconstruction_before,
        reconstruction_after,
    )

    if not equivalent:
        raise RuntimeError("Reconstruction mismatch")

    report["area_conserved"] = equivalent

    report["median_ms"] = float(np.median(durations))

    report["p95_ms"] = float(np.percentile(durations, 95))

    directory = output / path.stem

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, frame in (
        ("before", before),
        ("after", after),
        ("seams", seam_map),
        ("reconstruction", reconstruction_after),
    ):
        cv2.imwrite(
            str(directory / f"{name}.png"),
            frame,
        )

    (directory / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\n========== {path.stem.upper()} ==========")

    for material, stats in report["materials"].items():
        print(
            f"{material.upper():8s} | "
            f"Before: {stats['before']:3d} | "
            f"After: {stats['after']:3d} | "
            f"Splits: {stats['splits']:3d}"
        )

    print(f"Original proposals: {report['before']}")
    print(f"Refined proposals: {report['after']}")
    print(f"Detected seams: {report['splits']}")
    print(f"Area conserved: {equivalent}")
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
        "--decomposition",
        type=Path,
        default=Path("data/evaluation/decomposition"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/seams"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--contrast",
        type=float,
        default=12.0,
    )

    parser.add_argument(
        "--continuity",
        type=float,
        default=0.70,
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    detector = BlockSeamDetector(
        SeamConfig(
            min_contrast=args.contrast,
            min_continuity=args.continuity,
        )
    )

    reports = [
        evaluate_level(
            path,
            args.decomposition / path.stem / "report.json",
            args.output,
            detector,
            args.iterations,
        )
        for path in paths
    ]

    before = sum(report["before"] for report in reports)

    after = sum(report["after"] for report in reports)

    splits = sum(report["splits"] for report in reports)

    medians = [report["median_ms"] for report in reports]

    print("\n========== SUMMARY ==========")
    print(f"Levels: {len(reports)}")
    print(f"Original proposals: {before}")
    print(f"Refined proposals: {after}")
    print(f"Total seams: {splits}")
    print(f"Proposal increase: {after - before}")

    print(f"Median level latency: {np.median(medians):.3f} ms")

    print(f"Worst level latency: {max(medians):.3f} ms")

    print(f"Area conserved: {all(r['area_conserved'] for r in reports)}")

    (args.output / "summary.json").write_text(json.dumps(reports, indent=2))

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
