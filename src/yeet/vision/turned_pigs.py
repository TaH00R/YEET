from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from yeet.vision.detectors.entity_verification import pig_skin_fraction
from yeet.vision.shift_consensus import bbox_overlap

TURNS = (-135, -90, -45, 45, 90, 135, 180)


@dataclass(frozen=True, slots=True)
class TurnedPigConfig:
    minimum_views: int = 4
    minimum_skin: float = 0.35
    overlap: float = 0.30
    side_margin: float = 1.0
    top_margin: float = 6.0
    bottom_margin: float = 1.0


DEFAULT_CONFIG = TurnedPigConfig()


def turn(image, angle):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    size = (
        round(width * cosine + height * sine),
        round(width * sine + height * cosine),
    )
    matrix[:, 2] += (np.array(size) - (width, height)) / 2

    turned = cv2.warpAffine(image, matrix, size, borderMode=cv2.BORDER_REPLICATE)

    return turned, cv2.invertAffineTransform(matrix)


def search_region(image, sling, config=DEFAULT_CONFIG):
    height, width = image.shape[:2]
    extent = max(sling.width, sling.height)

    return (
        min(width - 1, round(sling.right + extent * config.side_margin)),
        max(0, round(sling.y - extent * config.top_margin)),
        width,
        min(height, round(sling.bottom + extent * config.bottom_margin)),
    )


def find_turned_pigs(predict, image, sling, config=DEFAULT_CONFIG):
    """Pigs lying on their side, confirmed by several turned views."""
    left, top, right, bottom = search_region(image, sling, config)
    region = image[top:bottom, left:right]

    if region.size == 0:
        return []

    groups = []

    for angle in TURNS:
        turned, inverse = turn(region, angle)

        for entity in predict(turned)["entities"]:
            if entity["kind"] != "pig":
                continue

            x, y, width, height = entity["bbox"]
            center = inverse @ np.array([x + width / 2, y + height / 2, 1.0])
            side = (width + height) / 2
            box = [
                float(center[0] + left - side / 2),
                float(center[1] + top - side / 2),
                side,
                side,
            ]

            if pig_skin_fraction(image, tuple(round(value) for value in box)) < (
                config.minimum_skin
            ):
                continue

            group = next(
                (
                    items
                    for items in groups
                    if angle not in items
                    and bbox_overlap(next(iter(items.values()))["bbox"], box)
                    >= config.overlap
                ),
                None,
            )

            if group is None:
                group = {}
                groups.append(group)

            group[angle] = {**entity, "bbox": box}

    return [
        {
            "kind": "pig",
            "bbox": [
                median(item["bbox"][index] for item in group.values())
                for index in range(4)
            ],
            "score": max(item["score"] for item in group.values()),
            "perception_source": "turned",
        }
        for group in groups
        if len(group) >= config.minimum_views
    ]
