from pathlib import Path

import cv2
import numpy as np

from diagnose_pig_variants import REFERENCES

from yeet.vision.sprite_registry import SpriteRegistry
from yeet.vision.detectors.sprite_appearance import (
    SpriteAppearanceClassifier,
)

ROOT = Path("data/detection/independent_v1/images")

NEGATIVES = {
    "level04_initial": [
        (1415, 791, 57, 56),
        (975, 824, 29, 28),
        (658, 609, 44, 48),
    ],
    "level05_initial": [
        (1124, 780, 67, 71),
        (811, 795, 53, 57),
        (1307, 626, 48, 45),
    ],
    "level06_initial": [
        (457, 766, 31, 33),
    ],
}


def extract_face_region(image, bbox):
    x, y, w, h = bbox

    patch = image[y:y + h, x:x + w]

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([30, 65, 65]),
        np.array([90, 255, 255]),
    )

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
    )

    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    if count <= 1:
        return None

    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    fx, fy, fw, fh, area = (
        int(value) for value in stats[index]
    )

    if area < 12 or min(fw, fh) < 5:
        return None

    coverage = area / (w * h)

    if coverage < 0.08:
        return None

    return (
        (x + fx, y + fy, fw, fh),
        coverage,
    )


def evaluate(classifier, image, bbox):
    original = classifier.classify(
        image,
        bbox,
        species=("pig",),
    )

    face = extract_face_region(image, bbox)

    original_score = (
        original.best.score if original.best else 0.0
    )

    if face is None:
        return original_score, None, None, None, None

    face_bbox, coverage = face

    result = classifier.classify(
        image,
        face_bbox,
        species=("pig",),
    )

    unrestricted = classifier.classify(
        image,
        face_bbox,
    )

    score = result.best.score if result.best else 0.0

    kind = (
        unrestricted.best.species
        if unrestricted.best else "unknown"
    )

    margin = unrestricted.margin

    return original_score, score, coverage, kind, margin


def main():
    registry = SpriteRegistry(
        Path("data/assets/game_sprites")
    )

    classifier = SpriteAppearanceClassifier(registry)

    print("========== FACIAL REGION DIAGNOSTICS ==========")

    for scene in REFERENCES:
        image = cv2.imread(
            str(ROOT / scene / "playing.png")
        )

        if image is None:
            raise FileNotFoundError(scene)

        samples = [
            *REFERENCES[scene],
            *[
                ("negative", bbox)
                for bbox in NEGATIVES.get(scene, [])
            ],
        ]

        print(f"\n========== {scene} ==========")

        for index, (variant, bbox) in enumerate(samples, 1):
            before, after, coverage, kind, margin = evaluate(
                classifier,
                image,
                bbox,
            )

            if after is None:
                print(
                    f"[{index:02d}] {variant:10s} "
                    f"full={before:.4f} "
                    f"face=NOT_FOUND"
                )
                continue

            print(
                f"[{index:02d}] {variant:10s} "
                f"full={before:.4f} "
                f"face={after:.4f} "
                f"gain={after - before:+.4f} "
                f"coverage={coverage:.4f} "
                f"best={kind} "
                f"margin={margin:.4f}"
            )

    print("\n========== COMPLETE ==========")


if __name__ == "__main__":
    main()