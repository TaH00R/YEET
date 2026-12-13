import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.detectors.birds import BirdDetector
from yeet.vision.detectors.slingshot import (
    SlingshotConfig,
    SlingshotDetector,
    find_loaded_bird,
)


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def extract_template(image, crop, destination):
    x, y, width, height = crop

    if not (
        x >= 0
        and y >= 0
        and width > 0
        and height > 0
        and x + width <= image.shape[1]
        and y + height <= image.shape[0]
    ):
        raise ValueError("Invalid template crop")

    template = image[
        y : y + height,
        x : x + width,
    ].copy()

    save_image(destination, template)

    print(f"Template saved to {destination}")

    return template


def benchmark(name, operation, iterations=30):
    for _ in range(5):
        operation()

    timings = []

    for _ in range(iterations):
        start = perf_counter_ns()

        operation()

        timings.append((perf_counter_ns() - start) / 1e6)

    median = float(np.median(timings))

    print(f"\n{name}")
    print(f"Median: {median:.4f} ms")
    print(f"Mean: {np.mean(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")
    print(f"P99: {np.percentile(timings, 99):.4f} ms")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
    )

    parser.add_argument(
        "--anchor",
        nargs=2,
        type=float,
        default=(0.5, -0.15),
    )

    parser.add_argument(
        "--roi",
        nargs=4,
        type=float,
    )

    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=(0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3),
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=0.75,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/slingshot"),
    )

    args = parser.parse_args()

    image = cv2.imread(str(args.image))

    if image is None:
        raise RuntimeError(f"Failed to load {args.image}")

    if args.crop is not None:
        template = extract_template(
            image,
            args.crop,
            args.template,
        )
    else:
        template = cv2.imread(str(args.template))

    if template is None:
        raise RuntimeError(f"Failed to load {args.template}")

    config = SlingshotConfig(
        scales=tuple(args.scales),
        min_score=args.min_score,
        anchor_x=args.anchor[0],
        anchor_y=args.anchor[1],
        search_roi=(tuple(args.roi) if args.roi is not None else None),
    )

    detector = SlingshotDetector(template, config)
    bird_detector = BirdDetector()

    slingshot = detector.detect(image)
    birds = bird_detector.detect(image)

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    visualization = image.copy()

    print("\n========== SLINGSHOT DETECTION ==========")

    records = {
        "slingshot": None,
        "loaded_bird": None,
        "detected_birds": birds.count,
    }

    if slingshot is None:
        print("Slingshot not detected")
    else:
        x, y, width, height = slingshot.bbox
        ax, ay = slingshot.anchor

        print(f"Bounding box: {slingshot.bbox}")
        print(f"Anchor: ({ax:.2f}, {ay:.2f})")
        print(f"Matching score: {slingshot.score:.4f}")
        print(f"Scale: {slingshot.scale:.2f}")

        records["slingshot"] = {
            "template_bbox": list(slingshot.bbox),
            "anchor": list(slingshot.anchor),
            "score": slingshot.score,
            "scale": slingshot.scale,
        }

        cv2.rectangle(
            visualization,
            (x, y),
            (x + width - 1, y + height - 1),
            (255, 180, 0),
            2,
        )

        cv2.drawMarker(
            visualization,
            (round(ax), round(ay)),
            (255, 0, 255),
            cv2.MARKER_CROSS,
            15,
            2,
        )

        loaded = find_loaded_bird(
            slingshot,
            birds.detections,
        )

        if loaded is not None:
            print(f"Loaded bird: {loaded.kind}")
            print(f"Bird center: {loaded.center}")

            records["loaded_bird"] = {
                "type": loaded.kind,
                "center": list(loaded.center),
                "bbox": list(loaded.bbox),
                "score": loaded.score,
            }
        else:
            print("No recognized loaded bird")

    for bird in birds.detections:
        x, y, width, height = bird.bbox

        cv2.rectangle(
            visualization,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 0, 255),
            2,
        )

    save_image(
        args.output / "annotated.png",
        visualization,
    )

    (args.output / "detections.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )

    print("\n========== PERFORMANCE ==========")

    benchmark(
        "Multiscale template matching",
        lambda: detector.detect(image),
    )

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
