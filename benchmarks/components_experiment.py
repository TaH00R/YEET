import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.components import (
    connected_components,
    connected_components_bfs,
)


def benchmark(implementation, mask, iterations):
    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        implementation(mask)

        elapsed = perf_counter_ns() - start

        timings.append(elapsed / 1e6)

    return float(np.median(timings))


def run_benchmarks():
    rng = np.random.default_rng(42)

    for width, height in [
        (160, 120),
        (320, 240),
        (640, 480),
    ]:
        mask = (rng.random((height, width)) > 0.8).astype(np.uint8) * 255

        print(f"\n========== {width}x{height} ==========")

        custom = benchmark(
            connected_components_bfs,
            mask,
            3,
        )

        native = benchmark(
            connected_components,
            mask,
            20,
        )

        print(f"BFS: {custom:.4f} ms")
        print(f"OpenCV: {native:.4f} ms")
        print(f"Speedup: {custom / native:.2f}x")


def analyze_mask(mask_path, image_path, output):
    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE,
    )

    image = cv2.imread(str(image_path))

    if mask is None:
        raise RuntimeError(f"Failed to load {mask_path}")

    if image is None:
        raise RuntimeError(f"Failed to load {image_path}")

    if mask.shape != image.shape[:2]:
        raise ValueError("Image and mask dimensions differ")

    result = connected_components(mask)

    print(f"\n========== {mask_path.stem} ==========")
    print(f"Total components: {result.count}")

    ordered = sorted(
        result.components,
        key=lambda component: component.area,
        reverse=True,
    )

    for component in ordered[:20]:
        print(
            f"ID={component.label:4} | "
            f"Area={component.area:7} | "
            f"BBox={component.bbox} | "
            f"Center=({component.center_x:.1f}, "
            f"{component.center_y:.1f}) | "
            f"Aspect={component.aspect_ratio:.3f} | "
            f"Fill={component.fill_ratio:.3f}"
        )

    visualization = image.copy()

    for component in result.components:
        if component.area < 20:
            continue

        x, y, width, height = component.bbox

        cv2.rectangle(
            visualization,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            2,
        )

        center = (
            round(component.center_x),
            round(component.center_y),
        )

        cv2.circle(
            visualization,
            center,
            3,
            (0, 0, 255),
            -1,
        )

        cv2.putText(
            visualization,
            f"{component.label}: {component.area}",
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(output), visualization):
        raise RuntimeError(f"Failed to save {output}")

    print(f"\nVisualization saved to {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--mask", type=Path)
    parser.add_argument("--image", type=Path)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/components/result.png"),
    )

    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
    )

    args = parser.parse_args()

    if (args.mask is None) != (args.image is None):
        parser.error("--mask and --image must be supplied together")

    if not args.skip_benchmark:
        run_benchmarks()

    if args.mask is not None:
        analyze_mask(
            args.mask,
            args.image,
            args.output,
        )


if __name__ == "__main__":
    main()
