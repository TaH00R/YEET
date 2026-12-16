import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.block_pipeline import BlockPipeline
from yeet.world.entities import Material

COLORS = {
    Material.WOOD: (0, 165, 255),
    Material.STONE: (190, 190, 190),
    Material.ICE: (255, 255, 0),
}


def evaluate_level(
    path,
    pipeline,
    output,
    iterations,
):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    for _ in range(5):
        pipeline.detect(image)

    durations = []

    for _ in range(iterations):
        start = perf_counter_ns()

        result = pipeline.detect(image)

        durations.append((perf_counter_ns() - start) / 1e6)

    annotated = image.copy()

    counts = Counter(block.material for block in result.blocks)

    records = []

    for block in result.blocks:
        x, y, width, height = block.bbox.as_tuple()

        color = COLORS[block.material]

        cv2.rectangle(
            annotated,
            (x, y),
            (x + width - 1, y + height - 1),
            color,
            1,
            cv2.LINE_AA,
        )

        center = (
            round(block.center.x),
            round(block.center.y),
        )

        cv2.circle(
            annotated,
            center,
            2,
            color,
            -1,
        )

        records.append(
            {
                "id": block.id,
                "material": block.material.value,
                "shape": block.shape.value,
                "bbox": block.bbox.as_tuple(),
                "center": center,
                "rotation": block.rotation,
                "score": block.score,
            }
        )

    values = np.asarray(durations)

    report = {
        "level": path.stem,
        "blocks": records,
        "block_count": len(result.blocks),
        "candidate_count": result.candidate_count,
        "primitive_count": result.primitive_count,
        "composite_count": result.composite_count,
        "decomposed_count": result.decomposed_count,
        "seam_count": result.seam_count,
        "rejected_count": result.rejected_count,
        "median_ms": float(np.median(values)),
        "mean_ms": float(values.mean()),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }

    directory = output / path.stem

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    cv2.imwrite(
        str(directory / "annotated.png"),
        annotated,
    )

    (directory / "report.json").write_text(json.dumps(report, indent=2))

    print(f"\n========== {path.stem.upper()} ==========")

    for material in COLORS:
        print(f"{material.value.upper():8s}: {counts[material]}")

    print(f"Blocks: {len(result.blocks)}")
    print(f"Candidates: {result.candidate_count}")
    print(f"Primitives: {result.primitive_count}")
    print(f"Composites: {result.composite_count}")
    print(f"Decomposed: {result.decomposed_count}")
    print(f"Seams: {result.seam_count}")
    print(f"Rejected: {result.rejected_count}")
    print(f"Median: {report['median_ms']:.3f} ms")
    print(f"P95: {report['p95_ms']:.3f} ms")
    print(f"P99: {report['p99_ms']:.3f} ms")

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
        default=Path("data/evaluation/block_pipeline"),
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

    if args.iterations < 1:
        parser.error("Iterations must be positive")

    if args.threads < 1:
        parser.error("Threads must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    original_threads = cv2.getNumThreads()

    cv2.setNumThreads(args.threads)

    pipeline = BlockPipeline()

    start = perf_counter_ns()

    pipeline.warmup()

    warmup_ms = (perf_counter_ns() - start) / 1e6

    print(f"Warmup: {warmup_ms:.3f} ms")

    try:
        reports = [
            evaluate_level(
                path,
                pipeline,
                args.output,
                args.iterations,
            )
            for path in paths
        ]
    finally:
        cv2.setNumThreads(original_threads)

    medians = [report["median_ms"] for report in reports]

    print("\n========== SUMMARY ==========")
    print(f"Levels: {len(reports)}")

    print(f"Total blocks: {sum(r['block_count'] for r in reports)}")

    print(f"Rejected proposals: {sum(r['rejected_count'] for r in reports)}")

    median = float(np.median(medians))

    print(f"Median latency: {median:.3f} ms")
    print(f"Worst latency: {max(medians):.3f} ms")
    print(f"Equivalent FPS: {1000 / median:.2f}")

    (args.output / "summary.json").write_text(json.dumps(reports, indent=2))

    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
