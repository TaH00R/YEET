import json
from pathlib import Path

import cv2

from yeet.vision.detectors.adaptive_slingshot import (
    AdaptiveSlingshotDetector,
)
from yeet.vision.detectors.contextual_birds import (
    BirdSearchConfig,
    build_search_region,
)

INPUT = Path("data/detection/independent_v2/images")

OUTPUT = Path("data/detection/inventory_rois/validation_v1")

SCALE = 2


def main():
    template = cv2.imread("data/templates/slingshot.png")

    if template is None:
        raise FileNotFoundError("data/templates/slingshot.png")

    detector = AdaptiveSlingshotDetector(template)

    config = BirdSearchConfig(
        backward_extent=3.0,
        forward_extent=3.0,
        upward_extent=0.8,
        downward_extent=1.8,
        min_slingshot_score=0.0,
    )

    paths = sorted(INPUT.glob("*/playing.png"))

    if not paths:
        raise ValueError("No input frames found")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    records = []

    print("========== INVENTORY ROI EXTRACTION ==========")

    for index, path in enumerate(paths, 1):
        image = cv2.imread(str(path))

        if image is None:
            raise FileNotFoundError(path)

        height, width = image.shape[:2]

        slingshot = detector.detect(image)

        if slingshot is None:
            print(f"[{index:02d}] {path.parent.name}: SLINGSHOT NOT FOUND")
            continue

        region, fallback = build_search_region(
            width,
            height,
            slingshot,
            config,
        )

        if fallback:
            print(f"[{index:02d}] {path.parent.name}: INVALID REGION")
            continue

        crop = region.crop(image)

        magnified = cv2.resize(
            crop,
            (
                region.width * SCALE,
                region.height * SCALE,
            ),
            interpolation=cv2.INTER_CUBIC,
        )

        destination = OUTPUT / f"{path.parent.name}.png"

        if not cv2.imwrite(str(destination), magnified):
            raise OSError(destination)

        records.append(
            {
                "source": str(path.resolve()),
                "roi": str(destination.resolve()),
                "bbox": list(region.bbox),
                "slingshot": list(slingshot.bbox),
                "anchor": list(slingshot.anchor),
                "scale": SCALE,
            }
        )

        print(
            f"[{index:02d}] {path.parent.name} "
            f"region={region.bbox} "
            f"resolution="
            f"{magnified.shape[1]}x{magnified.shape[0]}"
        )

    (OUTPUT / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")

    print(f"\nPrepared regions: {len(records)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
