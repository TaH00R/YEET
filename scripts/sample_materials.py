import argparse
import json
from pathlib import Path

import cv2
import numpy as np


MATERIALS = {
    ord("1"): "wood",
    ord("2"): "stone",
    ord("3"): "ice",
    ord("4"): "terrain",
    ord("5"): "background",
}

COLORS = {
    "wood": (0, 165, 255),
    "stone": (180, 180, 180),
    "ice": (255, 255, 0),
    "terrain": (40, 100, 150),
    "background": (255, 0, 255),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/calibration/material_samples.json"),
    )
    args = parser.parse_args()

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No level screenshots found")

    samples = []
    index = 0
    material = "wood"

    if args.output.exists():
        samples = json.loads(args.output.read_text())

    image = None
    hsv = None

    window = "YEET Material Calibration"

    def save():
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.output.write_text(
            json.dumps(samples, indent=2)
        )

    def render():
        nonlocal image, hsv

        image = cv2.imread(str(paths[index]))

        if image is None:
            raise RuntimeError(f"Cannot read {paths[index]}")

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        display = image.copy()

        for sample in samples:
            if sample["level"] != paths[index].stem:
                continue

            cv2.circle(
                display,
                (sample["x"], sample["y"]),
                5,
                COLORS[sample["material"]],
                2,
            )

        label = (
            f"{paths[index].stem} | "
            f"{material.upper()} | "
            f"Samples: {len(samples)}"
        )

        cv2.rectangle(
            display, (0, 0), (850, 45), (0, 0, 0), -1
        )

        cv2.putText(
            display,
            label,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            COLORS[material],
            2,
        )

        cv2.imshow(window, display)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        height, width = image.shape[:2]

        if not (0 <= x < width and 0 <= y < height):
            return

        patch = hsv[
            max(0, y - 2):min(height, y + 3),
            max(0, x - 2):min(width, x + 3),
        ]

        sample = {
            "level": paths[index].stem,
            "material": material,
            "x": x,
            "y": y,
            "hsv": hsv[y, x].tolist(),
            "rgb": image[y, x, ::-1].tolist(),
            "patch_hsv": patch.reshape(-1, 3).tolist(),
        }

        samples.append(sample)

        print(
            f"{material:12s} "
            f"({x:4d}, {y:4d}) "
            f"HSV={sample['hsv']} "
            f"RGB={sample['rgb']}"
        )

        save()
        render()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    cv2.setMouseCallback(window, on_mouse)

    render()

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key in MATERIALS:
            material = MATERIALS[key]

        elif key == ord("n"):
            index = (index + 1) % len(paths)

        elif key == ord("p"):
            index = (index - 1) % len(paths)

        elif key == ord("u") and samples:
            samples.pop()
            save()

        elif key in (ord("q"), 27):
            break

        render()

    save()
    cv2.destroyAllWindows()

    print("\n========== MATERIAL STATISTICS ==========")

    for name in MATERIALS.values():
        selected = [
            sample["hsv"]
            for sample in samples
            if sample["material"] == name
        ]

        if not selected:
            continue

        values = np.asarray(selected)

        print(f"\n{name.upper()}")
        print(f"Samples: {len(values)}")
        print(f"Minimum: {values.min(axis=0)}")
        print(f"Maximum: {values.max(axis=0)}")
        print(f"Mean: {values.mean(axis=0).round(2)}")
        print(f"Median: {np.median(values, axis=0)}")
        print(f"Q05: {np.percentile(values, 5, axis=0)}")
        print(f"Q95: {np.percentile(values, 95, axis=0)}")

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()