from math import ceil, floor, hypot, isfinite

import cv2
import numpy as np

from yeet.vision.detectors.species_router import BIRD_KINDS, plumage_mask


def near_anchor(entity, sling, radius):
    x, y, w, h = entity["bbox"]

    return (
        w > 0
        and h > 0
        and hypot(
            x + w / 2 - sling.anchor.x,
            y + h / 2 - sling.anchor.y,
        )
        <= radius
    )


def refine_blue_bbox(image, bbox):
    x, y, w, h = bbox
    height, width = image.shape[:2]

    cx = x + w / 2
    cy = y + h / 2

    radius = max(8, max(w, h) * 1.1)

    x0 = max(0, floor(cx - radius))
    y0 = max(0, floor(cy - radius))
    x1 = min(width, ceil(cx + radius))
    y1 = min(height, ceil(cy + radius))

    hsv = cv2.cvtColor(
        image[y0:y1, x0:x1],
        cv2.COLOR_BGR2HSV,
    )

    mask = cv2.inRange(
        hsv,
        np.array([84, 90, 60], dtype=np.uint8),
        np.array([127, 255, 255], dtype=np.uint8),
    )

    ys, xs = np.where(mask > 0)

    if len(xs) < 8:
        return None

    xs = xs + x0
    ys = ys + y0

    supported = (xs >= x) & (xs < x + w) & (ys >= y) & (ys < y + h)

    if np.count_nonzero(supported) < 4:
        return None

    left = max(0, min(x, float(xs.min()) - 1))
    top = max(0, min(y, float(ys.min()) - 1))

    right = min(width, max(x + w, float(xs.max()) + 2))
    bottom = min(height, max(y + h, float(ys.max()) + 2))

    if right - left > w * 1.8 + 2:
        return None

    if bottom - top > h * 1.8 + 2:
        return None

    return [left, top, right - left, bottom - top]


def loaded_blue_plumage(image, sling, reach=0.16, minimum_plumage=0.025):
    """A blue bird in the pocket, recognised by its feathers alone."""
    extent = max(sling.bbox.width, sling.bbox.height)
    left = max(0, round(sling.anchor.x - extent * reach))
    top = max(0, round(sling.anchor.y - extent * reach))
    pocket = image[
        top : max(0, round(sling.anchor.y + extent * reach)),
        left : max(0, round(sling.anchor.x + extent * reach)),
    ]

    if not pocket.size:
        return None

    mask = plumage_mask(pocket)

    if mask.mean() < minimum_plumage:
        return None

    rows, columns = np.nonzero(mask)
    side = extent * 0.17

    return {
        "kind": "blue",
        "score": 0.35,
        "bbox": [
            left + float(np.percentile(columns, (5, 95)).mean()) - side / 2,
            top + float(np.percentile(rows, (5, 95)).mean()) - side / 2,
            side,
            side,
        ],
        "perception_source": "plumage",
    }


def recover_loaded_roi(image, sling, entities, predict):
    if sling is None or sling.reused:
        return None

    if sling.score < 0.80:
        return None

    extent = max(sling.bbox.width, sling.bbox.height)

    radius = min(
        sling.bbox.width * 0.8,
        extent * 0.40,
    )

    if any(
        entity["kind"] in BIRD_KINDS and near_anchor(entity, sling, radius)
        for entity in entities
    ):
        return None

    height, width = image.shape[:2]

    x0 = max(0, round(sling.anchor.x - extent))
    y0 = max(0, round(sling.anchor.y - extent))
    x1 = min(width, round(sling.anchor.x + extent))
    y1 = min(height, round(sling.anchor.y + extent))

    if x1 <= x0 or y1 <= y0:
        return None

    roi = cv2.resize(
        image[y0:y1, x0:x1],
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )

    return detect_loaded_roi(
        image, sling, predict(roi)["entities"], (x0, y0), radius
    ) or loaded_blue_plumage(image, sling)


def detect_loaded_roi(image, sling, predictions, origin, radius):
    extent = max(sling.bbox.width, sling.bbox.height)
    x0, y0 = origin
    candidates = []

    for entity in predictions:
        kind = entity["kind"]
        score = float(entity["score"])

        if kind not in BIRD_KINDS:
            continue

        if not isfinite(score) or score < 0.35:
            continue

        x, y, w, h = map(float, entity["bbox"])

        if not all(map(isfinite, (x, y, w, h))):
            continue

        bbox = [
            x0 + x / 2,
            y0 + y / 2,
            w / 2,
            h / 2,
        ]

        if not all(extent * 0.08 <= size <= extent * 0.85 for size in bbox[2:]):
            continue

        candidate = {
            **entity,
            "bbox": bbox,
            "score": score,
            "perception_source": "learned_roi",
        }

        if near_anchor(candidate, sling, radius):
            candidates.append(candidate)

    if len(candidates) != 1:
        return None

    candidate = candidates[0]

    if candidate["kind"] != "blue":
        return None

    refined = refine_blue_bbox(
        image,
        candidate["bbox"],
    )

    if refined is None:
        return None

    candidate["bbox"] = refined

    if not near_anchor(candidate, sling, radius):
        return None

    return candidate
