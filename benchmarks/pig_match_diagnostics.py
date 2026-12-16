import argparse
from pathlib import Path

import cv2
import numpy as np

from yeet.vision.detectors.pig_templates import (
    PigTemplateDetector,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--center", nargs=2, type=int, required=True)
    parser.add_argument("--radius", type=int, default=25)

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/templates/pigs"),
    )

    args = parser.parse_args()

    image = cv2.imread(str(args.image))

    if image is None:
        raise RuntimeError("Cannot load image")

    detector = PigTemplateDetector(args.templates)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    reconstructed = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR,
    )

    gray = cv2.cvtColor(
        reconstructed,
        cv2.COLOR_BGR2GRAY,
    )

    green = cv2.inRange(
        hsv,
        (30, 65, 70),
        (90, 255, 255),
    )

    cx, cy = args.center

    results = []

    for index, template in enumerate(detector.templates):
        h, w = template.gray.shape

        x0 = max(0, cx - args.radius - w // 2)
        y0 = max(0, cy - args.radius - h // 2)

        x1 = min(gray.shape[1], cx + args.radius + w)
        y1 = min(gray.shape[0], cy + args.radius + h)

        region = gray[y0:y1, x0:x1]

        if region.shape[0] < h or region.shape[1] < w:
            continue

        response = cv2.matchTemplate(
            region,
            template.gray,
            cv2.TM_CCOEFF_NORMED,
            mask=template.mask,
        )

        response[~np.isfinite(response)] = -1

        _, masked, _, location = cv2.minMaxLoc(response)

        x = x0 + location[0]
        y = y0 + location[1]

        patch = gray[y : y + h, x : x + w]

        unmasked = float(
            cv2.matchTemplate(
                patch,
                template.gray,
                cv2.TM_CCOEFF_NORMED,
            )[0, 0]
        )

        active = template.mask > 0

        foreground = float(
            np.count_nonzero(green[y : y + h, x : x + w][active]) / active.sum()
        )

        results.append(
            (
                float(masked),
                unmasked,
                foreground,
                index,
                (x, y, w, h),
            )
        )

    results.sort(reverse=True)

    print("========== LOCAL PIG MATCHES ==========")

    for masked, unmasked, green_fraction, index, bbox in results[:10]:
        print(
            f"Template={index:02d} | "
            f"Masked={masked:.4f} | "
            f"Unmasked={unmasked:.4f} | "
            f"Green={green_fraction:.4f} | "
            f"Box={bbox}"
        )

    if results:
        _, _, _, _, bbox = results[0]

        x, y, w, h = bbox

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2,
        )

        output = Path("data/evaluation/pig_match_diagnostic.png")

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(str(output), image)

        print(f"Preview: {output}")


if __name__ == "__main__":
    main()
