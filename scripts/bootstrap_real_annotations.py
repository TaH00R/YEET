import json
from pathlib import Path

import cv2

ROOT = Path("data/detection/independent_v2/images")

OUTPUT = Path("data/detection/real_v2/annotations")

REFERENCES = {
    "level07_initial": [
        ("yellow", (347, 811, 26, 29), False),
        ("yellow", (375, 810, 29, 30), False),
        ("yellow", (402, 798, 32, 31), False),
        ("yellow", (435, 810, 29, 30), False),
        ("yellow", (470, 734, 22, 26), True),
        ("pig", (1288, 818, 23, 23), False),
        ("pig", (1345, 818, 23, 23), False),
    ],
    "level08_initial": [
        ("red", (391, 818, 22, 22), False),
        ("red", (411, 817, 24, 24), False),
        ("red", (434, 819, 23, 22), False),
        ("red", (472, 742, 21, 21), True),
        ("pig", (1046, 721, 22, 22), False),
        ("pig", (1123, 620, 24, 24), False),
        ("pig", (1237, 621, 22, 22), False),
        ("pig", (1318, 722, 24, 24), False),
    ],
    "level09_initial": [
        ("red", (355, 818, 21, 21), False),
        ("red", (376, 815, 21, 21), False),
        ("red", (399, 818, 21, 21), False),
        ("red", (448, 713, 22, 21), True),
        ("pig", (1192, 707, 23, 23), False),
        ("pig", (1264, 773, 36, 36), False),
        ("pig", (1342, 707, 23, 23), False),
    ],
    "level10_initial": [
        ("blue", (388, 823, 14, 16), False),
        ("blue", (403, 827, 14, 15), False),
        ("blue", (420, 798, 14, 16), False),
        ("blue", (435, 800, 14, 16), False),
        ("blue", (455, 724, 14, 16), True),
        ("pig", (1123, 751, 20, 20), False),
        ("pig", (1273, 666, 36, 36), False),
    ],
    "level11_initial": [
        ("blue", (393, 823, 14, 16), False),
        ("blue", (411, 820, 15, 17), False),
        ("blue", (427, 824, 15, 16), False),
        ("red", (447, 740, 23, 22), True),
        ("pig", (1077, 604, 24, 24), False),
        ("pig", (1149, 777, 22, 22), False),
        ("pig", (1178, 777, 22, 22), False),
        ("pig", (1295, 707, 38, 38), False),
    ],
    "level12_initial": [
        ("red", (380, 814, 21, 21), False),
        ("blue", (403, 824, 15, 16), False),
        ("blue", (418, 825, 15, 15), False),
        ("blue", (438, 750, 14, 16), True),
        ("pig", (1267, 790, 21, 21), False),
        ("pig", (1293, 739, 21, 21), False),
        ("pig", (1309, 789, 21, 21), False),
    ],
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    total = 0

    print("========== REAL ANNOTATION BOOTSTRAP ==========")

    for index, (scene, reference) in enumerate(
        sorted(REFERENCES.items()),
        1,
    ):
        path = ROOT / scene / "playing.png"

        image = cv2.imread(str(path))

        if image is None:
            raise FileNotFoundError(path)

        height, width = image.shape[:2]

        entities = []

        for kind, bbox, loaded in reference:
            x, y, w, h = bbox

            if x < 0 or y < 0 or x + w > width or y + h > height:
                raise ValueError(f"Invalid box: {scene}")

            entities.append(
                {
                    "kind": kind,
                    "bbox": list(bbox),
                    "loaded": loaded,
                }
            )

        destination = OUTPUT / f"{index:02d}_playing.json"

        if destination.exists():
            raise FileExistsError(destination)

        destination.write_text(
            json.dumps(
                {
                    "version": 1,
                    "image": str(path),
                    "width": width,
                    "height": height,
                    "entities": entities,
                    "annotation_quality": "visually_estimated",
                },
                indent=2,
            )
            + "\n"
        )

        total += len(entities)

        print(f"[{index:02d}] {scene} entities={len(entities)}")

    print("\n========== SUMMARY ==========")
    print(f"Images: {len(REFERENCES)}")
    print(f"Annotations: {total}")
    print(f"Output: {OUTPUT}")
    print("Human verification: PENDING")


if __name__ == "__main__":
    main()
