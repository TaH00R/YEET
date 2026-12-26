from math import hypot

import cv2
import numpy as np

from yeet.vision.detectors.entity_verification import pig_skin_fraction
from yeet.world.geometry import BoundingBox

BIRD_KINDS = frozenset(
    {
        "red",
        "yellow",
        "blue",
        "black",
        "white",
        "green",
        "terence",
        "orange",
        "pink",
    }
)


def recover_damaged_pigs(
    image,
    learned,
    routed,
    minimum_score=0.30,
    minimum_skin=0.20,
    maximum_overlap=0.35,
):
    pigs = [entity for entity in routed if entity["kind"] == "pig"]

    if not pigs:
        return list(routed)

    smallest = min(min(pig["bbox"][2:]) for pig in pigs)
    recovered = []

    for entity in sorted(learned, key=lambda item: -item["score"]):
        if entity["kind"] != "pig" or entity["score"] < minimum_score:
            continue

        x, y, width, height = (round(value) for value in entity["bbox"])

        if min(width, height) < smallest * 0.70:
            continue

        box = BoundingBox(x, y, width, height)

        others = (
            BoundingBox(*(round(value) for value in pig["bbox"]))
            for pig in (*pigs, *recovered)
        )

        if any(
            box.intersection_area(other) > maximum_overlap * min(box.area, other.area)
            for other in others
        ):
            continue

        if pig_skin_fraction(image, (x, y, width, height)) < minimum_skin:
            continue

        recovered.append({**entity, "perception_source": "learned"})

    return [*routed, *recovered]


def plumage_mask(region):
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

    return cv2.inRange(hsv, (92, 90, 90), (108, 255, 235)) > 0


def plumage_fraction(image, bbox):
    x, y, width, height = (round(value) for value in bbox)
    region = image[max(0, y) : max(0, y + height), max(0, x) : max(0, x + width)]

    if not region.size:
        return 0.0

    return float(plumage_mask(region).mean())


def center_on_plumage(image, entity, minimum_pixels=6):
    """Moves a misplaced box onto the blue feathers right beside it."""
    x, y, width, height = entity["bbox"]
    left, top = max(0, round(x - width)), max(0, round(y - height))
    region = image[top : round(y + 2 * height), left : round(x + 2 * width)]

    if not region.size:
        return entity

    rows, columns = np.nonzero(plumage_mask(region))

    if len(rows) < minimum_pixels:
        return entity

    return {
        **entity,
        "bbox": [
            left + float(np.percentile(columns, (5, 95)).mean()) - width / 2,
            top + float(np.percentile(rows, (5, 95)).mean()) - height / 2,
            width,
            height,
        ],
    }


def in_pocket(bbox, sling, reach=0.40):
    x, y, width, height = bbox
    extent = max(sling.bbox.width, sling.bbox.height)

    return (
        hypot(x + width / 2 - sling.anchor.x, y + height / 2 - sling.anchor.y)
        <= reach * extent
    )


def discard_colourless_blues(image, entities, sling, minimum_plumage=0.02):
    """Drops false waiting birds; the pocket can hide most of a loaded one."""
    colourless = [
        entity
        for entity in entities
        if entity["kind"] == "blue"
        and plumage_fraction(image, entity["bbox"]) < minimum_plumage
    ]
    loaded_visible = any(
        entity["kind"] == "blue"
        and entity not in colourless
        and in_pocket(entity["bbox"], sling)
        for entity in entities
    )

    kept = []

    for entity in entities:
        if entity not in colourless:
            kept.append(entity)
        elif not loaded_visible and in_pocket(entity["bbox"], sling):
            centered = center_on_plumage(image, entity)
            kept.append(centered if in_pocket(centered["bbox"], sling) else entity)

    return kept


def terrain_coverage(bbox, terrain):
    x, y, width, height = (round(value) for value in bbox)
    region = terrain[max(0, y) : max(0, y + height), max(0, x) : max(0, x + width)]

    return float((region > 0).mean()) if region.size else 0.0


def buried_entities(entities, terrain, maximum_coverage=0.50):
    if terrain is None:
        return []

    return [
        entity
        for entity in entities
        if terrain_coverage(entity["bbox"], terrain) > maximum_coverage
    ]


def route_species(learned, hybrid):
    birds = [
        {
            **entity,
            "perception_source": "learned",
        }
        for entity in learned
        if entity["kind"] in BIRD_KINDS
    ]

    pigs = [
        {
            **entity,
            "perception_source": "hybrid",
        }
        for entity in hybrid
        if entity["kind"] == "pig"
    ]

    return birds + pigs
