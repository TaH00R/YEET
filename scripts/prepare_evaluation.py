import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/evaluation/screenshots"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        default=(67, 13, 1840, 1053),
    )

    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    x, y, width, height = args.crop

    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError("Invalid crop dimensions")

    paths = sorted(args.input.glob("*.png"))

    if not paths:
        raise RuntimeError("No screenshots found")

    processed = 0
    skipped = 0

    for path in paths:
        image = cv2.imread(str(path))

        if image is None:
            print(f"FAILED: {path.name}")
            skipped += 1
            continue

        h, w = image.shape[:2]

        if (w, h) == (width, height):
            cropped = image

        elif x + width <= w and y + height <= h:
            cropped = image[
                y : y + height,
                x : x + width,
            ].copy()

        else:
            print(f"SKIPPED: {path.name} | {w}x{h} | crop exceeds image")
            skipped += 1
            continue

        destination = args.output / path.name

        if not cv2.imwrite(str(destination), cropped):
            raise RuntimeError(f"Failed to save {destination}")

        ch, cw = cropped.shape[:2]

        print(f"{path.name:20} {w}x{h} -> {cw}x{ch}")

        processed += 1

    print("\n========== DATASET ==========")
    print(f"Total: {len(paths)}")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
