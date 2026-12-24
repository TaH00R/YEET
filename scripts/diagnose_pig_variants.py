from pathlib import Path

import cv2

from yeet.vision.sprite_registry import SpriteRegistry
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
)

ROOT = Path("data/detection/independent_v1/images")

REFERENCES = {
    "level04_initial": [
        ("helmet", (1279, 637, 67, 54)),
        ("helmet", (1255, 763, 42, 33)),
    ],
    "level05_initial": [
        ("helmet", (1110, 718, 76, 69)),
        ("helmet", (1288, 530, 44, 35)),
        ("helmet", (1253, 706, 45, 38)),
        ("helmet", (1318, 706, 45, 38)),
    ],
    "level06_initial": [
        ("ordinary", (1231, 554, 25, 25)),
        ("ordinary", (1198, 722, 25, 25)),
        ("ordinary", (1267, 722, 25, 25)),
    ],
}


def describe(result):
    if result.best is None:
        return "NO MATCH"

    best = result.best

    return (
        f"{best.species:8s} "
        f"score={best.score:.4f} "
        f"margin={result.margin:.4f} "
        f"accepted={result.accepted} "
        f"sprite={best.sprite_name}"
    )


def main():
    registry = SpriteRegistry(
        Path("data/assets/game_sprites")
    )

    classifier = OptimizedAppearanceClassifier(
        registry,
        shortlist_config=ShortlistConfig(
            species_limit=2,
            templates_per_species=2,
        ),
    )

    reference = classifier.reference

    print("========== PIG VARIANT DIAGNOSTICS ==========")

    for scene, entities in REFERENCES.items():
        image = cv2.imread(
            str(ROOT / scene / "playing.png")
        )

        if image is None:
            raise FileNotFoundError(scene)

        print(f"\n========== {scene} ==========")

        for index, (variant, bbox) in enumerate(entities, 1):
            optimized = classifier.classify(image, bbox)

            exhaustive = reference.classify(image, bbox)

            pig_only = reference.classify(
                image,
                bbox,
                species=("pig",),
            )

            print(f"\nEntity {index}: {variant}")
            print(f"Bounding box: {bbox}")

            print(
                "Shortlisted species:",
                optimized.shortlist.species,
            )

            print(
                "Optimized:  ",
                describe(optimized.appearance),
            )

            print(
                "Exhaustive: ",
                describe(exhaustive),
            )

            print(
                "Pig-only:   ",
                describe(pig_only),
            )

    print("\n========== COMPLETE ==========")


if __name__ == "__main__":
    main()