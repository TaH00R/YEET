from dataclasses import replace

import cv2
import numpy as np

from yeet.world.abilities import (
    BirdSpecies,
    default_ability,
    initial_ability_state,
)
from yeet.world.entities import (
    Bird,
    BirdStatus,
    EntityObservation,
)
from yeet.world.geometry import BoundingBox, Point


def yellow_mask(image):
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    return cv2.inRange(
        hsv,
        np.array([17, 130, 130], dtype=np.uint8),
        np.array([39, 255, 255], dtype=np.uint8),
    )


def crop_square(image, center, half):
    x = round(center.x)
    y = round(center.y)

    left = x - half
    top = y - half
    right = x + half
    bottom = y + half

    h, w = image.shape[:2]

    if left < 0 or top < 0 or right > w or bottom > h:
        return None

    return image[top:bottom, left:right]


def match_loaded_region(
    reference,
    image,
    reference_anchor,
    current_anchor,
    reference_scale,
    current_scale,
):
    if reference_scale <= 0 or current_scale <= 0:
        return None, 0.0

    ratio = current_scale / reference_scale

    if not 0.65 <= ratio <= 1.5:
        return None, 0.0

    reference_half = max(
        12,
        round(18 * reference_scale / 0.8),
    )

    current_half = max(
        8,
        round(reference_half * ratio),
    )

    template = crop_square(
        reference,
        reference_anchor,
        reference_half,
    )

    if template is None:
        return None, 0.0

    expected = yellow_mask(template) > 0

    if np.count_nonzero(expected) < 16:
        return None, 0.0

    search_radius = max(4, round(6 * ratio))

    best_iou = 0.0
    best_bbox = None

    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            center = Point(
                current_anchor.x + dx,
                current_anchor.y + dy,
            )

            region = crop_square(
                image,
                center,
                current_half,
            )

            if region is None:
                continue

            actual = yellow_mask(region)

            normalized = (
                cv2.resize(
                    actual,
                    (expected.shape[1], expected.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )

            intersection = np.count_nonzero(expected & normalized)

            union = np.count_nonzero(expected | normalized)

            if intersection < 16 or union == 0:
                continue

            iou = intersection / union

            if iou <= best_iou:
                continue

            bx, by, bw, bh = cv2.boundingRect(actual)

            if not 4 <= bw <= current_half * 2:
                continue

            if not 4 <= bh <= current_half * 2:
                continue

            left = round(center.x) - current_half
            top = round(center.y) - current_half

            padding = max(2, round(3 * ratio))

            bbox = BoundingBox(
                left + bx - padding,
                top + by - padding,
                bw + padding * 2,
                bh + padding * 2,
            )

            if bbox.center.distance_to(current_anchor) > max(
                8.0,
                14.0 * current_scale / 0.8,
            ):
                continue

            best_bbox = bbox
            best_iou = iou

    if best_iou < 0.45:
        return None, best_iou

    return best_bbox, best_iou


def recover_loaded_chuck(
    state,
    image,
    reference,
    reference_plan,
):
    if state.slingshot is None:
        return state, None

    if state.loaded_bird is not None:
        return state, None

    if reference_plan["ability"] != "accelerate":
        return state, None

    sling = state.slingshot

    bbox, best_iou = match_loaded_region(
        reference,
        image,
        Point(*reference_plan["anchor"]),
        sling.anchor,
        reference_plan["camera_scale"],
        sling.scale,
    )

    if bbox is None:
        return state, None

    nearby = [
        bird
        for bird in state.birds
        if (
            bird.species == BirdSpecies.CHUCK
            and bird.center.distance_to(bbox.center) <= 12.0
        )
    ]

    profile = default_ability(BirdSpecies.CHUCK)

    if nearby:
        candidate = min(
            nearby,
            key=lambda bird: (
                bird.center.distance_to(bbox.center),
                -bird.score,
            ),
        )

        loaded = replace(
            candidate,
            ability=profile,
            status=BirdStatus.LOADED,
            ability_state=initial_ability_state(profile),
        )

    else:
        identifier = 1 + max(
            (entity.id for entity in state.entities),
            default=0,
        )

        loaded = Bird(
            observation=EntityObservation(
                id=identifier,
                center=bbox.center,
                bbox=bbox,
                score=best_iou,
            ),
            species=BirdSpecies.CHUCK,
            ability=profile,
            status=BirdStatus.LOADED,
            ability_state=initial_ability_state(profile),
        )

    retained = tuple(
        bird
        for bird in state.birds
        if (bird.id != loaded.id and bird.center.distance_to(bbox.center) > 14.0)
    )

    recovered = replace(
        state,
        birds=(*retained, loaded),
    )

    return recovered, best_iou
