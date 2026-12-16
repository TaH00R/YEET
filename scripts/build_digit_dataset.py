import json
from collections import Counter
from pathlib import Path

import cv2

from yeet.vision.score_segmentation import (
    extract_final_score_region,
    score_mask,
    segment_digits,
)

OUTPUT = Path("data/calibration/score_digits")

SOURCES = (
    (
        "reference_victory",
        Path("data/references/states/victory.png"),
        "30070",
        "train",
    ),
    (
        "recovery_001",
        Path("data/gameplay/recovery_shot_001/result.png"),
        "5133",
        "train",
    ),
    (
        "recovery_002",
        Path("data/gameplay/recovery_shot_002/result.png"),
        "6619",
        "train",
    ),
    (
        "stability_initial",
        Path("data/gameplay/stability_20261216_065914/result_initial.png"),
        "2025",
        "train",
    ),
    (
        "stability_final",
        Path("data/gameplay/stability_20261216_065914/result.png"),
        "31870",
        "test",
    ),
)


def save_image(path, image):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save {path}")


def main():
    distribution = Counter()
    records = []
    rejected = []

    for name, path, score, split in SOURCES:
        print(f"\n========== {name.upper()} ==========")

        frame = cv2.imread(str(path))

        if frame is None:
            print(f"Unavailable: {path}")
            rejected.append(name)
            continue

        region = extract_final_score_region(frame)

        mask = score_mask(region)

        glyphs = segment_digits(mask)

        debug = OUTPUT / "debug" / name

        save_image(
            debug / "region.png",
            region,
        )

        save_image(
            debug / "mask.png",
            mask,
        )

        annotated = region.copy()

        for glyph in glyphs:
            x, y, w, h = glyph.bbox

            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                1,
            )

        save_image(
            debug / "annotated.png",
            annotated,
        )

        print(f"Score: {score}")
        print(f"Split: {split}")
        print(f"Expected digits: {len(score)}")
        print(f"Extracted glyphs: {len(glyphs)}")

        if len(glyphs) != len(score):
            print("REJECTED: Glyph count mismatch")
            rejected.append(name)
            continue

        for index, (digit, glyph) in enumerate(zip(score, glyphs, strict=True)):
            filename = f"{name}_{index:02d}.png"

            relative = Path(split) / digit / filename

            save_image(
                OUTPUT / relative,
                glyph.image,
            )

            records.append(
                {
                    "source": name,
                    "digit": int(digit),
                    "index": index,
                    "split": split,
                    "path": str(relative),
                    "bbox": glyph.bbox,
                }
            )

            if split == "train":
                distribution[digit] += 1

        print("ACCEPTED FOR REVIEW")

    manifest = {
        "schema_version": 1,
        "records": records,
        "rejected": rejected,
        "training_distribution": {
            str(digit): distribution[str(digit)] for digit in range(10)
        },
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n========== DIGIT DISTRIBUTION ==========")

    for digit in range(10):
        count = distribution[str(digit)]

        print(f"Digit {digit}: {count:3d} samples")

    missing = [digit for digit in range(10) if distribution[str(digit)] == 0]

    print("\n========== SUMMARY ==========")
    print(f"Total glyphs: {len(records)}")
    print(f"Training glyphs: {sum(distribution.values())}")
    print(f"Rejected screenshots: {len(rejected)}")
    print(f"Missing training digits: {missing}")
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
