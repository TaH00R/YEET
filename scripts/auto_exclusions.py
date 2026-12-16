import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def rectangle(x, y, width, height, kind):
    return {
        "kind": kind,
        "points": [
            [x, y],
            [x + width - 1, y],
            [x + width - 1, y + height - 1],
            [x, y + height - 1],
        ],
    }


def detect_sky(mask):
    height, width = mask.shape

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    sky = np.zeros_like(mask)

    for index in range(1, count):
        _x, y, w, _h, area = stats[index]

        if area > mask.size * 0.10 and w > width * 0.65 and y < height * 0.10:
            sky[labels == index] = 255

    return sky


def detect_background_proposals(sky, proposals):
    height, width = sky.shape

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (31, 15),
    )

    expanded = cv2.dilate(sky, kernel)
    polygons = []

    for region in proposals.get("ice", {}).get("regions", []):
        x = region["x"]
        y = region["y"]
        w = region["width"]
        h = region["height"]

        if y + h > height * 0.65:
            continue

        if x < 0 or y < 0 or x + w > width:
            continue

        patch = expanded[y : y + h, x : x + w]

        if patch.size == 0:
            continue

        overlap = np.count_nonzero(patch) / patch.size
        aspect = w / max(h, 1)

        if overlap >= 0.80 and aspect >= 3:
            polygons.append(rectangle(x, y, w, h, "background"))

    return polygons


def detect_ground(wood):
    height, width = wood.shape

    horizontal_coverage = np.count_nonzero(wood, axis=1) / width

    rows = np.flatnonzero(
        (horizontal_coverage >= 0.35) & (np.arange(height) >= height * 0.70)
    )

    if len(rows) == 0:
        return []

    top = int(rows[0])

    return [
        rectangle(
            0,
            top,
            width,
            height - top,
            "terrain",
        )
    ]


def detect_slingshot(image, template):
    height, width = image.shape[:2]

    x0 = round(width * 0.15)
    x1 = round(width * 0.40)
    y0 = round(height * 0.30)
    y1 = round(height * 0.85)

    roi = image[y0:y1, x0:x1]

    best_score = -1.0
    best_bbox = None

    for scale in np.linspace(0.60, 1.60, 21):
        w = round(template.shape[1] * scale)
        h = round(template.shape[0] * scale)

        if w < 5 or h < 5:
            continue

        if w > roi.shape[1] or h > roi.shape[0]:
            continue

        resized = cv2.resize(
            template,
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        response = cv2.matchTemplate(
            roi,
            resized,
            cv2.TM_CCOEFF_NORMED,
        )

        _, score, _, location = cv2.minMaxLoc(response)

        if score > best_score:
            best_score = score
            best_bbox = (
                x0 + location[0],
                y0 + location[1],
                w,
                h,
            )

    if best_bbox is None or best_score < 0.80:
        return [], best_score

    return [rectangle(*best_bbox, "slingshot")], best_score


def detect_hud(height, width):
    return [
        rectangle(
            0,
            0,
            round(width * 0.17),
            round(height * 0.15),
            "hud",
        ),
        rectangle(
            round(width * 0.87),
            0,
            width - round(width * 0.87),
            round(height * 0.25),
            "hud",
        ),
        rectangle(
            0,
            round(height * 0.85),
            round(width * 0.09),
            height - round(height * 0.85),
            "hud",
        ),
    ]


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    return image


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
        default=Path("data/calibration/exclusions_auto.json"),
    )

    args = parser.parse_args()

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    template = read_image(Path("data/templates/slingshot.png"))

    annotations = {}

    for path in paths:
        image = read_image(path)
        height, width = image.shape[:2]

        raw_directory = Path("data/evaluation/materials") / path.stem

        filtered_directory = Path("data/evaluation/material_filter") / path.stem

        seam_path = Path("data/evaluation/seams") / path.stem / "report.json"

        ice = read_image(
            raw_directory / "ice_mask.png",
            cv2.IMREAD_GRAYSCALE,
        )

        wood = read_image(
            filtered_directory / "wood_mask.png",
            cv2.IMREAD_GRAYSCALE,
        )

        if ice.shape != (height, width):
            raise ValueError("Ice mask shape mismatch")

        if wood.shape != (height, width):
            raise ValueError("Wood mask shape mismatch")

        proposals = json.loads(seam_path.read_text())
        sky = detect_sky(ice)

        background = detect_background_proposals(
            sky,
            proposals["materials"],
        )

        ground = detect_ground(wood)

        slingshot, score = detect_slingshot(
            image,
            template,
        )

        hud = detect_hud(height, width)

        polygons = background + ground + slingshot + hud

        annotations[path.stem] = polygons

        print(f"\n========== {path.stem.upper()} ==========")
        print(f"Background exclusions: {len(background)}")
        print(f"Ground exclusions: {len(ground)}")
        print(f"Slingshot score: {score:.4f}")
        print(f"Slingshot excluded: {bool(slingshot)}")
        print(f"Total polygons: {len(polygons)}")

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(json.dumps(annotations, indent=2))

    print("\n========== SUMMARY ==========")
    print(f"Levels: {len(annotations)}")
    print(f"Polygons: {sum(len(items) for items in annotations.values())}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
