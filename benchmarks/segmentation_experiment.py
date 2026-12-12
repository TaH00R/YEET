import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.segmentation import (
    HSVRange,
    apply_mask,
    foreground_ratio,
    segment_color,
    threshold_hsv,
    threshold_hsv_numpy,
)

GREEN = HSVRange(
    hue_min=35,
    hue_max=85,
    saturation_min=80,
    value_min=70,
)

RED = HSVRange(
    hue_min=170,
    hue_max=10,
    saturation_min=100,
    value_min=70,
)

YELLOW = HSVRange(
    hue_min=20,
    hue_max=35,
    saturation_min=100,
    value_min=100,
)

BLUE = HSVRange(
    hue_min=90,
    hue_max=125,
    saturation_min=100,
    value_min=70,
)


def benchmark(
    name: str,
    operation: Callable,
    iterations: int = 100,
) -> float:
    for _ in range(10):
        operation()

    timings = np.empty(iterations, dtype=np.float64)

    for i in range(iterations):
        start = perf_counter_ns()

        operation()

        timings[i] = (perf_counter_ns() - start) / 1e6

    median = float(np.median(timings))

    print(f"\n{name}")
    print(f"Median: {median:.4f} ms")
    print(f"Mean: {np.mean(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")

    return median


def run_benchmarks() -> None:
    rng = np.random.default_rng(42)

    for width, height in [
        (640, 480),
        (1280, 720),
        (1920, 1080),
    ]:
        print(f"\n========== {width}x{height} ==========")

        image = rng.integers(
            0,
            256,
            size=(height, width, 3),
            dtype=np.uint8,
        )

        hsv = bgr_to_hsv_opencv(image)

        custom = benchmark(
            "NumPy threshold",
            lambda hsv=hsv: threshold_hsv_numpy(hsv, GREEN),
        )

        native = benchmark(
            "OpenCV threshold",
            lambda hsv=hsv: threshold_hsv(hsv, GREEN),
        )

        benchmark(
            "OpenCV circular threshold",
            lambda hsv=hsv: threshold_hsv(hsv, RED),
        )

        benchmark(
            "Complete BGR segmentation",
            lambda image=image: segment_color(image, GREEN),
        )

        print(f"\nOpenCV speedup: {custom / native:.2f}x")


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def analyze_image(
    path: Path,
    output: Path,
) -> None:
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Failed to load {path}")

    output.mkdir(parents=True, exist_ok=True)

    hsv = bgr_to_hsv_opencv(image)

    save_image(output / "original.png", image)

    for name, bounds in [
        ("green", GREEN),
        ("red", RED),
        ("yellow", YELLOW),
        ("blue", BLUE),
    ]:
        mask = threshold_hsv(hsv, bounds)
        segmented = apply_mask(image, mask)

        save_image(
            output / f"{name}_mask.png",
            mask,
        )

        save_image(
            output / f"{name}_segmented.png",
            segmented,
        )

        print(f"{name}: {foreground_ratio(mask) * 100:.2f}% foreground")

    print(f"\nResults saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/segmentation"),
    )

    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.skip_benchmark:
        run_benchmarks()

    if args.image is not None:
        analyze_image(args.image, args.output)


if __name__ == "__main__":
    main()
