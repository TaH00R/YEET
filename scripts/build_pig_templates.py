import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--box",
        nargs=4,
        type=int,
        action="append",
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/templates/pigs"),
    )

    args = parser.parse_args()

    image = cv2.imread(str(args.image))

    if image is None:
        raise RuntimeError("Cannot load reference image")

    height, width = image.shape[:2]

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, (x, y, w, h) in enumerate(args.box, 1):
        if x < 0 or y < 0 or w < 8 or h < 8 or x + w > width or y + h > height:
            raise ValueError("Invalid template bounding box")

        template = image[
            y : y + h,
            x : x + w,
        ].copy()

        mask = np.zeros(
            (h, w),
            dtype=np.uint8,
        )

        cv2.ellipse(
            mask,
            (w // 2, h // 2),
            (
                max(1, round(w * 0.42)),
                max(1, round(h * 0.42)),
            ),
            0,
            0,
            360,
            255,
            -1,
        )

        name = f"pig_{index:03d}"

        template_path = args.output / f"{name}.png"
        mask_path = args.output / f"{name}_mask.png"

        if not cv2.imwrite(str(template_path), template):
            raise RuntimeError("Cannot save template")

        if not cv2.imwrite(str(mask_path), mask):
            raise RuntimeError("Cannot save mask")

        preview = cv2.resize(
            template,
            None,
            fx=10,
            fy=10,
            interpolation=cv2.INTER_NEAREST,
        )

        cv2.imwrite(
            str(args.output / f"{name}_preview.jpg"),
            preview,
        )

        print(f"{name}: {w}x{h} | {template_path}")


if __name__ == "__main__":
    main()
