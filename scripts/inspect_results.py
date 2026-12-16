from pathlib import Path

import cv2
import numpy as np

OUTPUT = Path("data/evaluation/result_recognition")

SOURCES = {
    "reference_victory": Path("data/references/states/victory.png"),
    "reference_defeat": Path("data/references/states/defeat.png"),
    "recovery_001": Path("data/gameplay/recovery_shot_001/result.png"),
    "recovery_002": Path("data/gameplay/recovery_shot_002/result.png"),
}

REGIONS = {
    "panel": (0.32, 0.0, 0.68, 1.0),
    "stars": (0.30, 0.20, 0.70, 0.56),
    "score": (0.38, 0.54, 0.62, 0.68),
    "best": (0.38, 0.62, 0.62, 0.76),
}


def crop(image, region):
    height, width = image.shape[:2]

    x0, y0, x1, y1 = region

    return image[
        round(y0 * height) : round(y1 * height),
        round(x0 * width) : round(x1 * width),
    ].copy()


def gold_mask(image):
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    return cv2.inRange(
        hsv,
        np.array([10, 65, 120], dtype=np.uint8),
        np.array([40, 255, 255], dtype=np.uint8),
    )


def inspect(name, source):
    image = cv2.imread(str(source))

    if image is None:
        print(f"Unavailable: {source}")
        return

    directory = OUTPUT / name

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"\n========== {name.upper()} ==========")

    height, width = image.shape[:2]

    print(f"Resolution: {width}x{height}")

    for region_name, region in REGIONS.items():
        extracted = crop(image, region)

        cv2.imwrite(
            str(directory / f"{region_name}.png"),
            extracted,
        )

        print(f"{region_name:12s}: {extracted.shape[1]}x{extracted.shape[0]}")

    stars = crop(image, REGIONS["stars"])

    mask = gold_mask(stars)

    cv2.imwrite(
        str(directory / "gold_mask.png"),
        mask,
    )

    overlay = stars.copy()

    overlay[mask > 0] = (0, 255, 255)

    overlay = cv2.addWeighted(
        stars,
        0.55,
        overlay,
        0.45,
        0,
    )

    cv2.imwrite(
        str(directory / "gold_overlay.png"),
        overlay,
    )

    for index, section in enumerate(
        np.array_split(mask, 3, axis=1),
        start=1,
    ):
        pixels = np.count_nonzero(section)

        coverage = pixels / section.size

        print(f"Star region {index}: {pixels:7d} pixels | Coverage: {coverage:.4%}")


def main():
    for name, source in SOURCES.items():
        inspect(name, source)

    print(f"\nResults: {OUTPUT}")


if __name__ == "__main__":
    main()
