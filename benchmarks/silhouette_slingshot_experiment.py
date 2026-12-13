import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.morphology import clean_mask
from yeet.vision.segmentation import HSVRange, threshold_hsv

ROI = (0.20, 0.30, 0.36, 0.85)
SCALES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

WOOD = HSVRange(
    hue_min=5,
    hue_max=35,
    saturation_min=65,
    value_min=25,
)


def wood_mask(image):
    hsv = bgr_to_hsv_opencv(image)

    return clean_mask(
        threshold_hsv(hsv, WOOD),
        opening_size=1,
        closing_size=3,
    )


def prepare_templates(template):
    mask = wood_mask(template)

    height, width = mask.shape
    templates = []

    for scale in SCALES:
        size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )

        resized = cv2.resize(
            mask,
            size,
            interpolation=cv2.INTER_NEAREST,
        )

        binary = (resized > 0).astype(np.float32)

        if 0 < binary.sum() < binary.size:
            templates.append((scale, binary))

    return mask, tuple(templates)


def detect(image, templates):
    height, width = image.shape[:2]

    x0 = round(width * ROI[0])
    y0 = round(height * ROI[1])
    x1 = round(width * ROI[2])
    y1 = round(height * ROI[3])

    region = image[y0:y1, x0:x1]

    mask = wood_mask(region)

    binary = (mask > 0).astype(np.float32)

    best = None

    for scale, template in templates:
        th, tw = template.shape

        if th > binary.shape[0] or tw > binary.shape[1]:
            continue

        intersection = cv2.matchTemplate(
            binary,
            template,
            cv2.TM_CCORR,
        )

        foreground = cv2.matchTemplate(
            binary,
            np.ones_like(template),
            cv2.TM_CCORR,
        )

        template_area = float(template.sum())

        intersection = np.clip(
            intersection,
            0,
            template_area,
        )

        union = np.maximum(
            foreground + template_area - intersection,
            1.0,
        )

        response = np.clip(
            intersection / union,
            0,
            1,
        )

        _, score, _, location = cv2.minMaxLoc(response)

        if best is not None and score <= best["score"]:
            continue

        x = location[0] + x0
        y = location[1] + y0

        best = {
            "bbox": (x, y, tw, th),
            "anchor": (
                x + tw * 0.5,
                y - th * 0.15,
            ),
            "score": float(score),
            "scale": scale,
        }

    return best, mask


def annotate(image, result):
    output = image.copy()

    if result is None:
        return output

    x, y, width, height = result["bbox"]
    ax, ay = result["anchor"]

    cv2.rectangle(
        output,
        (x, y),
        (x + width - 1, y + height - 1),
        (255, 180, 0),
        2,
    )

    cv2.drawMarker(
        output,
        (round(ax), round(ay)),
        (255, 0, 255),
        cv2.MARKER_CROSS,
        15,
        2,
    )

    cv2.putText(
        output,
        f"IoU: {result['score']:.3f}",
        (x, max(15, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 180, 0),
        1,
        cv2.LINE_AA,
    )

    return output


def benchmark(image, templates):
    for _ in range(5):
        detect(image, templates)

    timings = []

    for _ in range(30):
        start = perf_counter_ns()

        detect(image, templates)

        timings.append((perf_counter_ns() - start) / 1e6)

    print(f"Median: {np.median(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")
    print(f"P99: {np.percentile(timings, 99):.4f} ms")


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/templates/slingshot.png"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detections/silhouette_slingshot"),
    )

    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
    )

    args = parser.parse_args()

    template = cv2.imread(str(args.template))

    if template is None:
        raise RuntimeError("Failed to load template")

    args.output.mkdir(parents=True, exist_ok=True)

    mask, templates = prepare_templates(template)

    if not templates:
        raise RuntimeError("No valid templates")

    save_image(args.output / "template_mask.png", mask)

    for path in args.images:
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Failed to load {path}")

        result, region_mask = detect(image, templates)

        print(f"\n========== {path.stem} ==========")
        print(result)

        save_image(
            args.output / f"{path.stem}_annotated.png",
            annotate(image, result),
        )

        save_image(
            args.output / f"{path.stem}_mask.png",
            region_mask,
        )

        if not args.skip_benchmark:
            benchmark(image, templates)

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
