import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.morphology import (
    KernelShape,
    MorphOperation,
    clean_mask,
    make_kernel,
    morphology,
    morphology_numpy,
)


def benchmark(
    operation,
    mask,
    kernel,
    implementation,
    iterations=20,
):
    for _ in range(3):
        implementation(mask, kernel, operation)

    timings = np.empty(
        iterations,
        dtype=np.float64,
    )

    for i in range(iterations):
        start = perf_counter_ns()

        implementation(mask, kernel, operation)

        timings[i] = (perf_counter_ns() - start) / 1e6

    return float(np.median(timings))


def run_benchmarks():
    rng = np.random.default_rng(42)

    for width, height in [
        (640, 480),
        (1280, 720),
        (1920, 1080),
    ]:
        mask = (rng.random((height, width)) > 0.4).astype(np.uint8) * 255

        print(f"\n========== {width}x{height} ==========")

        for size in [3, 5]:
            kernel = make_kernel(
                size,
                KernelShape.ELLIPSE,
            )

            for operation in MorphOperation:
                custom = benchmark(
                    operation,
                    mask,
                    kernel,
                    morphology_numpy,
                    iterations=5,
                )

                native = benchmark(
                    operation,
                    mask,
                    kernel,
                    morphology,
                    iterations=50,
                )

                print(
                    f"{operation.value:8} "
                    f"kernel={size}x{size} | "
                    f"NumPy: {custom:9.4f} ms | "
                    f"OpenCV: {native:8.4f} ms | "
                    f"Speedup: {custom / native:.2f}x"
                )


def analyze_masks(
    directory: Path,
    output: Path,
):
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name in ["green", "red", "yellow", "blue"]:
        path = directory / f"{name}_mask.png"

        mask = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            raise RuntimeError(f"Failed to load {path}")

        original_count = cv2.countNonZero(mask)

        print(f"\n========== {name.upper()} ==========")
        print(f"Original pixels: {original_count}")

        for size in [3, 5, 7]:
            kernel = make_kernel(size)

            for operation in [
                MorphOperation.OPEN,
                MorphOperation.CLOSE,
            ]:
                result = morphology(
                    mask,
                    kernel,
                    operation,
                )

                count = cv2.countNonZero(result)

                destination = output / (f"{name}_{operation.value}_{size}.png")

                if not cv2.imwrite(
                    str(destination),
                    result,
                ):
                    raise RuntimeError(f"Failed to save {destination}")

                retained = count / original_count * 100 if original_count else 0.0

                print(
                    f"{operation.value:8} "
                    f"kernel={size} | "
                    f"Pixels: {count:7} | "
                    f"Retention: {retained:.2f}%"
                )

        cleaned = clean_mask(
            mask,
            opening_size=5,
            closing_size=3,
        )

        destination = output / f"{name}_cleaned.png"

        if not cv2.imwrite(
            str(destination),
            cleaned,
        ):
            raise RuntimeError(f"Failed to save {destination}")

    print(f"\nResults saved to {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--masks",
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/morphology"),
    )

    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.skip_benchmark:
        run_benchmarks()

    if args.masks is not None:
        analyze_masks(
            args.masks,
            args.output,
        )


if __name__ == "__main__":
    main()
