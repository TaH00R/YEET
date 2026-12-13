import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.components import connected_components
from yeet.vision.features import extract_all_features


def analyze(path: Path) -> None:
    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if mask is None:
        raise RuntimeError(f"Failed to load {path}")

    result = connected_components(mask)

    features = extract_all_features(result)

    ordered = sorted(
        features,
        key=lambda feature: feature.area,
        reverse=True,
    )

    print(f"\n========== {path.stem.upper()} ==========")

    for feature in ordered:
        print(
            f"ID={feature.component.label:3} | "
            f"Pixels={feature.area:6} | "
            f"Contour={feature.contour_area:9.2f} | "
            f"Perimeter={feature.perimeter:8.2f} | "
            f"Aspect={feature.aspect_ratio:7.3f} | "
            f"Fill={feature.fill_ratio:.3f} | "
            f"Circularity={feature.circularity:.3f} | "
            f"Solidity={feature.solidity:.3f}"
        )

    timings = {
        "components": [],
        "features": [],
        "total": [],
    }

    for _ in range(100):
        start = perf_counter_ns()

        components = connected_components(mask)

        middle = perf_counter_ns()

        extract_all_features(components)

        end = perf_counter_ns()

        timings["components"].append((middle - start) / 1e6)

        timings["features"].append((end - middle) / 1e6)

        timings["total"].append((end - start) / 1e6)

    print("\n========== LATENCY ==========")

    for name, values in timings.items():
        print(
            f"{name:12} | "
            f"Median={np.median(values):.4f} ms | "
            f"P95={np.percentile(values, 95):.4f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--masks",
        type=Path,
        default=Path("data/morphology"),
    )

    args = parser.parse_args()

    for color in ["green", "red"]:
        analyze(args.masks / f"{color}_cleaned.png")


if __name__ == "__main__":
    main()
