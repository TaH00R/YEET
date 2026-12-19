import argparse
from pathlib import Path

import cv2

from yeet.vision.inspection_perception import (
    InspectionPigPerception,
)
from yeet.vision.production import (
    create_production_perception,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--templates",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sprites",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/debug/camera_diagnostic"),
    )

    args = parser.parse_args()

    engine = create_production_perception(
        templates=args.templates,
        sprites=args.sprites,
        refined=True,
        include_blocks=False,
    )

    entity_engine = engine.entity_engine

    perception = InspectionPigPerception(
        verifier=entity_engine.verifier,
        sprite_detector=(entity_engine.pig_detector.sprite_detector),
    )

    for name in (
        "restored",
        "zoomed",
        "panned",
    ):
        image = cv2.imread(str(args.directory / f"{name}.png"))

        if image is None:
            raise FileNotFoundError(name)

        pigs = perception.detect(image)
        stats = perception.last_stats

        print(f"\n========== {name.upper()} ==========")

        print(f"Search regions: {stats.search_regions}")

        print(f"Color candidates: {stats.color_candidates}")

        print(f"Sprite candidates: {stats.sprite_candidates}")

        print(f"Total candidates: {stats.raw_candidates}")

        print(f"Verified pigs: {stats.verified_pigs}")

        print(f"Rejected: {stats.rejected_candidates}")

        print(f"Sprite search: {stats.sprite_ms:.3f} ms")

        print(f"Verification: {stats.verification_ms:.3f} ms")

        print(f"Total: {stats.total_ms:.3f} ms")

        annotated = image.copy()

        for pig in pigs:
            x, y, w, h = pig.bbox

            print(f"Pig: {pig.bbox} score={pig.score:.4f} margin={pig.margin:.4f}")

            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                annotated,
                f"pig {pig.score:.2f}",
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        for rejected in perception.last_verification.rejected:
            print(
                f"Rejected: {rejected.candidate.bbox} "
                f"best={rejected.best_kind} "
                f"score={rejected.best_score} "
                f"reason={rejected.reason}"
            )

        cv2.imwrite(
            str(args.directory / f"{name}_inspection.png"),
            annotated,
        )


if __name__ == "__main__":
    main()
