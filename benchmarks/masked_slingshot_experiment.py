import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.morphology import clean_mask
from yeet.vision.segmentation import HSVRange, threshold_hsv

SCALES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
ROI = (0.20, 0.30, 0.36, 0.85)

WOOD = HSVRange(
    hue_min=5,
    hue_max=35,
    saturation_min=65,
    value_min=25,
)


def create_mask(template):
    hsv = bgr_to_hsv_opencv(template)

    mask = threshold_hsv(hsv, WOOD)

    mask = clean_mask(
        mask,
        opening_size=1,
        closing_size=3,
    )

    if cv2.countNonZero(mask) == 0:
        raise ValueError("Empty template mask")

    return mask


def prepare_templates(template, mask):
    height, width = template.shape[:2]

    templates = []

    for scale in SCALES:
        size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )

        resized = cv2.resize(
            template,
            size,
            interpolation=(cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
        )

        resized_mask = cv2.resize(
            mask,
            size,
            interpolation=cv2.INTER_NEAREST,
        )

        if cv2.countNonZero(resized_mask) == 0:
            continue

        templates.append((scale, resized, resized_mask))

    return tuple(templates)


def detect(image, templates, masked):
    height, width = image.shape[:2]

    x0 = round(ROI[0] * width)
    y0 = round(ROI[1] * height)
    x1 = round(ROI[2] * width)
    y1 = round(ROI[3] * height)

    region = image[y0:y1, x0:x1]

    best = None

    for scale, template, mask in templates:
        th, tw = template.shape[:2]

        if th > region.shape[0] or tw > region.shape[1]:
            continue

        if masked:
            response = cv2.matchTemplate(
                region,
                template,
                cv2.TM_CCOEFF_NORMED,
                mask=mask,
            )
        else:
            response = cv2.matchTemplate(
                region,
                template,
                cv2.TM_CCOEFF_NORMED,
            )

        response[~np.isfinite(response)] = -np.inf

        _, score, _, location = cv2.minMaxLoc(response)

        if not np.isfinite(score):
            continue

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

    return best


def benchmark(image, templates, masked):
    for _ in range(5):
        detect(image, templates, masked)

    timings = []

    for _ in range(30):
        start = perf_counter_ns()

        detect(image, templates, masked)

        timings.append((perf_counter_ns() - start) / 1e6)

    print(f"Median: {np.median(timings):.4f} ms")
    print(f"P95: {np.percentile(timings, 95):.4f} ms")
    print(f"P99: {np.percentile(timings, 99):.4f} ms")


def annotate(image, detection, name):
    output = image.copy()

    if detection is None:
        return output

    x, y, width, height = detection["bbox"]
    ax, ay = detection["anchor"]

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
        f"{name}: {detection['score']:.3f}",
        (x, max(15, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 180, 0),
        1,
        cv2.LINE_AA,
    )

    return output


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
        default=Path("data/detections/masked_slingshot"),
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

    mask = create_mask(template)

    save_image(
        args.output / "template_mask.png",
        mask,
    )

    save_image(
        args.output / "masked_template.png",
        cv2.bitwise_and(template, template, mask=mask),
    )

    coverage = cv2.countNonZero(mask) / mask.size

    print(f"Template coverage: {coverage:.2%}")

    gray_template = cv2.cvtColor(
        template,
        cv2.COLOR_BGR2GRAY,
    )

    templates = prepare_templates(gray_template, mask)

    for path in args.images:
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Failed to load {path}")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        print(f"\n========== {path.stem} ==========")

        for name, masked in (
            ("unmasked", False),
            ("masked", True),
        ):
            result = detect(gray, templates, masked)

            print(f"\n{name.upper()}")
            print(result)

            save_image(
                args.output / f"{path.stem}_{name}.png",
                annotate(image, result, name),
            )

            if not args.skip_benchmark:
                benchmark(gray, templates, masked)

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
