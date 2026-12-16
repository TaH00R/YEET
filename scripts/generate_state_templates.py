from pathlib import Path

import cv2

REFERENCES = Path("data/references/states")
OUTPUT = Path("data/templates")

REGIONS = {
    "victory": (0.385, 0.145, 0.615, 0.215),
    "defeat": (0.400, 0.215, 0.600, 0.280),
    "transition": (0.915, 0.845, 0.995, 0.990),
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name, region in REGIONS.items():
        source = REFERENCES / f"{name}.png"

        image = cv2.imread(str(source))

        if image is None:
            raise RuntimeError(f"Cannot read {source}")

        height, width = image.shape[:2]

        x0, y0, x1, y1 = region

        template = image[
            round(y0 * height) : round(y1 * height),
            round(x0 * width) : round(x1 * width),
        ]

        output = OUTPUT / f"{name}.png"

        if template.size == 0:
            raise RuntimeError(f"Empty template: {name}")

        if not cv2.imwrite(str(output), template):
            raise RuntimeError(f"Cannot save {output}")

        print(f"{name:12s} | {template.shape[1]}x{template.shape[0]} | {output}")


if __name__ == "__main__":
    main()
