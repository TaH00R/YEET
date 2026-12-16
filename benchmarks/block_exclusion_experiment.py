import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.block_decomposition import RectangleRegion
from yeet.vision.detectors.block_exclusion import (
    BlockExclusionFilter,
    ExclusionKind,
    ExclusionMap,
    ExclusionPolygon,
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
        2,
    )


def evaluate_level(
    path,
    annotations,
    seams,
    output,
    detector,
    iterations,
):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    report_path = seams / path.stem / "report.json"

    report = json.loads(report_path.read_text())

    proposals = [
        (material, RectangleRegion(**region))
        for material, stats in report["materials"].items()
        for region in stats["regions"]
    ]

    polygons = tuple(
        ExclusionPolygon(
            kind=ExclusionKind(item["kind"]),
            points=tuple(tuple(point) for point in item["points"]),
        )
        for item in annotations.get(path.stem, [])
    )

    start = perf_counter_ns()

    exclusions = ExclusionMap(
        image.shape[:2],
        polygons,
    )

    construction_ms = (perf_counter_ns() - start) / 1e6

    regions = tuple(region for _, region in proposals)

    durations = []

    for _ in range(iterations):
        start = perf_counter_ns()

        result = detector.apply(
            regions,
            exclusions,
        )

        durations.append((perf_counter_ns() - start) / 1e6)

    accepted = image.copy()
    rejected = image.copy()
    combined = image.copy()

    overlay = image.copy()
    overlay[exclusions.combined != 0] = (0, 0, 255)

    exclusion_overlay = cv2.addWeighted(
        image,
        0.65,
        overlay,
        0.35,
        0,
    )

    counts = Counter()

    accepted_regions = []
    rejected_regions = []

    for proposal, decision in zip(
        proposals,
        result.decisions,
        strict=True,
    ):
        material, region = proposal

        if decision.accepted:
            color = COLORS[material]

            draw_region(accepted, region, color)
            draw_region(combined, region, color)

            accepted_regions.append(
                {
                    "material": material,
                    "bbox": region.bbox,
                }
            )

        else:
            counts[decision.reason.value] += 1

            draw_region(
                rejected,
                region,
                (0, 0, 255),
            )

            draw_region(
                combined,
                region,
                (0, 0, 255),
            )

            rejected_regions.append(
                {
                    "material": material,
                    "bbox": region.bbox,
                    "reason": decision.reason.value,
                    "overlap": decision.overlap,
                }
            )

    directory = output / path.stem

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, frame in (
        ("accepted", accepted),
        ("rejected", rejected),
        ("combined", combined),
        ("exclusions", exclusion_overlay),
        ("exclusion_mask", exclusions.combined),
    ):
        cv2.imwrite(
            str(directory / f"{name}.png"),
            frame,
        )

    result_report = {
        "level": path.stem,
        "polygons": len(polygons),
        "before": len(proposals),
        "accepted": len(result.accepted),
        "rejected": len(result.rejected),
        "reasons": dict(counts),
        "construction_ms": construction_ms,
        "median_ms": float(np.median(durations)),
        "p95_ms": float(np.percentile(durations, 95)),
        "accepted_regions": accepted_regions,
        "rejected_regions": rejected_regions,
    }

    (directory / "report.json").write_text(json.dumps(result_report, indent=2))

    print(f"\n========== {path.stem.upper()} ==========")
    print(f"Polygons: {len(polygons)}")
    print(f"Before: {len(proposals)}")
    print(f"Accepted: {len(result.accepted)}")
    print(f"Rejected: {len(result.rejected)}")

    for reason, count in sorted(counts.items()):
        print(f"{reason.upper():12s}: {count}")

    print(f"Map construction: {construction_ms:.3f} ms")
    print(f"Filter median: {result_report['median_ms']:.3f} ms")
    print(f"Filter P95: {result_report['p95_ms']:.3f} ms")

    return result_report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/calibration/exclusions.json"),
    )

    parser.add_argument(
        "--seams",
        type=Path,
        default=Path("data/evaluation/seams"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/exclusions"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    annotations = json.loads(args.annotations.read_text())

    detector = BlockExclusionFilter()

    reports = [
        evaluate_level(
            path,
            annotations,
            args.seams,
            args.output,
            detector,
            args.iterations,
        )
        for path in paths
    ]

    before = sum(report["before"] for report in reports)

    accepted = sum(report["accepted"] for report in reports)

    rejected = sum(report["rejected"] for report in reports)

    reasons = Counter()

    for report in reports:
        reasons.update(report["reasons"])

    print("\n========== SUMMARY ==========")
    print(f"Levels: {len(reports)}")
    print(f"Original proposals: {before}")
    print(f"Accepted proposals: {accepted}")
    print(f"Rejected proposals: {rejected}")

    print(f"Rejection rate: {rejected / max(1, before):.2%}")

    for reason, count in sorted(reasons.items()):
        print(f"{reason.upper():12s}: {count}")

    print(
        f"Median construction: "
        f"{np.median([r['construction_ms'] for r in reports]):.3f} ms"
    )

    print(f"Median filtering: {np.median([r['median_ms'] for r in reports]):.3f} ms")

    (args.output / "summary.json").write_text(json.dumps(reports, indent=2))

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
