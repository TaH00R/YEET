import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.material_filter import (
    MaterialFilter,
    MaterialFilterConfig,
)
from yeet.vision.detectors.materials import MaterialDetector

ALGORITHMS = {
    "DEFAULT": cv2.CCL_DEFAULT,
    "SAUF": cv2.CCL_WU,
    "BBDT": cv2.CCL_GRANA,
    "SPAGHETTI": cv2.CCL_SPAGHETTI,
}


def verify(expected, actual):
    return all(
        np.array_equal(
            getattr(expected, name),
            getattr(actual, name),
        )
        for name in ("wood", "stone", "ice")
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("Iterations must be positive")

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    detector = MaterialDetector()

    images = []

    for path in paths:
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        images.append(image)

    raw = [detector.segment(image) for image in images]

    reference = MaterialFilter(
        MaterialFilterConfig(
            algorithm=cv2.CCL_DEFAULT,
            crop=False,
        )
    )

    expected = [reference.apply(segmentation) for segmentation in raw]

    results = []

    original_threads = cv2.getNumThreads()

    thread_counts = sorted({1, 2, 4, original_threads})

    try:
        for threads in thread_counts:
            cv2.setNumThreads(threads)

            for name, algorithm in ALGORITHMS.items():
                for crop in (False, True):
                    material_filter = MaterialFilter(
                        MaterialFilterConfig(
                            algorithm=algorithm,
                            crop=crop,
                        )
                    )

                    durations = []
                    correct = True

                    for i, segmentation in enumerate(raw):
                        actual = material_filter.apply(segmentation)

                        correct &= verify(
                            expected[i],
                            actual,
                        )

                        for _ in range(3):
                            material_filter.apply(segmentation)

                        for _ in range(args.iterations):
                            start = perf_counter_ns()

                            material_filter.apply(segmentation)

                            durations.append((perf_counter_ns() - start) / 1e6)

                    values = np.asarray(durations)

                    median = float(np.median(values))
                    p95 = float(np.percentile(values, 95))

                    results.append(
                        (
                            median,
                            p95,
                            name,
                            threads,
                            crop,
                            correct,
                        )
                    )

                    print(
                        f"{name:10s} | "
                        f"Threads: {threads:2d} | "
                        f"Crop: {crop!s:5s} | "
                        f"Median: {median:8.3f} ms | "
                        f"P95: {p95:8.3f} ms | "
                        f"Correct: {correct}",
                        flush=True,
                    )
    finally:
        cv2.setNumThreads(original_threads)

    print("\n========== RANKING ==========")

    valid = sorted(result for result in results if result[-1])

    if not valid:
        raise RuntimeError("No equivalent configurations")

    for rank, result in enumerate(valid[:10], start=1):
        median, p95, name, threads, crop, _ = result

        print(
            f"{rank:2d}. {name:10s} | "
            f"Threads: {threads:2d} | "
            f"Crop: {crop!s:5s} | "
            f"Median: {median:.3f} ms | "
            f"P95: {p95:.3f} ms"
        )

    median, p95, name, threads, crop, _ = valid[0]

    print("\n========== BEST CONFIGURATION ==========")
    print(f"Algorithm: {name}")
    print(f"Threads: {threads}")
    print(f"Cropping: {crop}")
    print(f"Median: {median:.3f} ms")
    print(f"P95: {p95:.3f} ms")
    print(f"FPS: {1000 / median:.2f}")


if __name__ == "__main__":
    main()
