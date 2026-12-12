from collections.abc import Callable
from time import perf_counter_ns

import numpy as np

from yeet.vision.colors import (
    bgr_to_hsv,
    bgr_to_hsv_opencv,
    hsv_to_opencv,
)


def custom_conversion(image: np.ndarray) -> np.ndarray:
    return hsv_to_opencv(bgr_to_hsv(image))


def benchmark(
    name: str,
    operation: Callable,
    image: np.ndarray,
    iterations: int = 30,
) -> float:
    for _ in range(5):
        operation(image)

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        operation(image)

        elapsed = perf_counter_ns() - start

        timings.append(elapsed / 1e6)

    timings = np.array(timings)

    median = float(np.median(timings))
    pixels = image.shape[0] * image.shape[1]

    print(f"\n{name}")
    print(f"Median: {median:.4f} ms")
    print(f"Mean: {np.mean(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")
    print(f"Min: {np.min(timings):.4f} ms")
    print(f"Throughput: {pixels / median / 1000:.2f} MP/s")

    return median


def main() -> None:
    rng = np.random.default_rng(42)

    resolutions = [
        (640, 480),
        (1280, 720),
        (1920, 1080),
    ]

    print("========== COLOR SPACE BENCHMARK ==========")

    for width, height in resolutions:
        image = rng.integers(
            0,
            256,
            size=(height, width, 3),
            dtype=np.uint8,
        )

        print(f"\n========== {width}x{height} ==========")

        custom = benchmark(
            "Custom NumPy HSV",
            custom_conversion,
            image,
        )

        opencv = benchmark(
            "OpenCV HSV",
            bgr_to_hsv_opencv,
            image,
        )

        print(f"\nOpenCV speedup: {custom / opencv:.2f}x")


if __name__ == "__main__":
    main()
