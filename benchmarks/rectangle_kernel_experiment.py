import argparse
from functools import partial
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from yeet.vision.detectors.block_decomposition import (
    BlockDecomposer,
    DecompositionConfig,
    largest_rectangle,
    largest_rectangle_reference,
)

MODULE = "yeet.vision.detectors.block_decomposition"


def make_structure(height, width, seed):
    rng = np.random.default_rng(seed)

    mask = np.zeros((height, width), dtype=np.uint8)

    thickness = max(4, min(height, width) // 30)

    for y in range(
        thickness,
        height - thickness,
        thickness * 5,
    ):
        mask[
            y : y + thickness,
            thickness : width - thickness,
        ] = 255

    for x in range(
        thickness,
        width - thickness,
        thickness * 6,
    ):
        mask[
            thickness : height - thickness,
            x : x + thickness,
        ] = 255

    noise = rng.random(mask.shape) < 0.025
    mask[noise] = 0

    return mask


def benchmark(function, iterations):
    durations = []

    for _ in range(iterations):
        start = perf_counter_ns()

        function()

        durations.append((perf_counter_ns() - start) / 1e6)

    values = np.asarray(durations)

    return (
        float(np.median(values)),
        float(np.percentile(values, 95)),
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--decomposition-iterations",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.iterations < 1 or args.decomposition_iterations < 1:
        parser.error("Iterations must be positive")

    config = DecompositionConfig()
    decomposer = BlockDecomposer(config)

    sizes = (
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 256),
        (320, 480),
    )

    warmup = make_structure(32, 32, 42)

    start = perf_counter_ns()

    largest_rectangle(warmup, config)

    initialization = (perf_counter_ns() - start) / 1e6

    print("========== INITIALIZATION ==========")
    print(f"First call: {initialization:.3f} ms")

    search_speedups = []
    decomposition_speedups = []

    for height, width in sizes:
        mask = make_structure(height, width, 42)

        expected = largest_rectangle_reference(mask, config)

        actual = largest_rectangle(mask, config)

        if expected != actual:
            raise RuntimeError("Rectangle mismatch")

        reference_median, reference_p95 = benchmark(
            partial(largest_rectangle_reference, mask, config),
            args.iterations,
        )

        compiled_median, compiled_p95 = benchmark(
            partial(largest_rectangle, mask, config),
            args.iterations,
        )

        speedup = reference_median / max(compiled_median, 1e-9)

        search_speedups.append(speedup)

        print(f"\n========== {width}x{height} ==========")
        print(f"Foreground: {np.count_nonzero(mask)}")
        print(f"Rectangle: {actual}")
        print(f"Reference median: {reference_median:.4f} ms")
        print(f"Reference P95: {reference_p95:.4f} ms")
        print(f"Compiled median: {compiled_median:.4f} ms")
        print(f"Compiled P95: {compiled_p95:.4f} ms")
        print(f"Search speedup: {speedup:.2f}x")

        with patch(
            f"{MODULE}.largest_rectangle",
            largest_rectangle_reference,
        ):
            expected_result = decomposer.decompose(mask)

            reference_total, _ = benchmark(
                partial(decomposer.decompose, mask),
                args.decomposition_iterations,
            )

        actual_result = decomposer.decompose(mask)

        compiled_total, compiled_total_p95 = benchmark(
            partial(decomposer.decompose, mask),
            args.decomposition_iterations,
        )

        equivalent = (
            expected_result.rectangles == actual_result.rectangles
            and expected_result.original_pixels == actual_result.original_pixels
            and expected_result.remaining_pixels == actual_result.remaining_pixels
            and expected_result.explained_pixels == actual_result.explained_pixels
            and np.array_equal(
                expected_result.residual,
                actual_result.residual,
            )
        )

        if not equivalent:
            raise RuntimeError("Decomposition mismatch")

        total_speedup = reference_total / max(compiled_total, 1e-9)

        decomposition_speedups.append(total_speedup)

        print(f"Rectangles: {len(actual_result.rectangles)}")
        print(f"Coverage: {actual_result.coverage:.2%}")
        print(f"Reference decomposition: {reference_total:.4f} ms")
        print(f"Compiled decomposition: {compiled_total:.4f} ms")
        print(f"Compiled decomposition P95: {compiled_total_p95:.4f} ms")
        print(f"Decomposition speedup: {total_speedup:.2f}x")
        print(f"Equivalent: {equivalent}")

    print("\n========== SUMMARY ==========")
    print(f"Median search speedup: {np.median(search_speedups):.2f}x")
    print(f"Median decomposition speedup: {np.median(decomposition_speedups):.2f}x")


if __name__ == "__main__":
    main()
