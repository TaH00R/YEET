import cv2
import numpy as np

from yeet.vision.detectors.entity_verification import (
    EntityVerifier,
    make_candidate,
)
from yeet.vision.detectors.sprite_pigs import SpritePigDetector
from yeet.world.geometry import BoundingBox


def overlap_score(
    first: BoundingBox,
    second: BoundingBox,
) -> float:
    intersection = first.intersection_area(second)
    union = first.area + second.area - intersection

    return intersection / union if union else 0.0


def search_regions(
    boxes: tuple[BoundingBox, ...],
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[int, int, int, int], ...]:
    regions = []

    for box in boxes:
        padding = max(
            6,
            round(max(box.width, box.height) * 0.65),
        )

        x0 = max(0, box.x - padding)
        y0 = max(0, box.y - padding)

        x1 = min(frame_width, box.right + padding)
        y1 = min(frame_height, box.bottom + padding)

        if x1 > x0 and y1 > y0:
            regions.append((x0, y0, x1 - x0, y1 - y0))

    return tuple(regions)


def matches_position(
    expected: BoundingBox,
    detected: BoundingBox,
) -> bool:
    extent_ratio = max(detected.width, detected.height) / max(
        expected.width, expected.height
    )

    return 0.70 <= extent_ratio <= 1.45 and overlap_score(expected, detected) >= 0.30


def locations_confirmed(
    expected: tuple[BoundingBox, ...],
    detected: tuple[BoundingBox, ...],
) -> bool:
    if len(expected) != len(detected):
        return False

    assignments: dict[int, int] = {}

    def assign(
        expected_index: int,
        visited: set[int],
    ) -> bool:
        for detected_index, box in enumerate(detected):
            if detected_index in visited:
                continue

            if not matches_position(
                expected[expected_index],
                box,
            ):
                continue

            visited.add(detected_index)

            previous = assignments.get(detected_index)

            if previous is None or assign(previous, visited):
                assignments[detected_index] = expected_index
                return True

        return False

    return all(assign(index, set()) for index in range(len(expected)))


def reverify_pig_count(
    image: np.ndarray,
    known: tuple[BoundingBox, ...],
    observed: tuple[BoundingBox, ...],
    detector: SpritePigDetector,
    verifier: EntityVerifier,
) -> int | None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected BGR image")

    if not known or len(observed) > len(known):
        return None

    if any(
        not any(matches_position(previous, box) for previous in known)
        for box in observed
    ):
        return None

    height, width = image.shape[:2]

    regions = search_regions(
        known,
        width,
        height,
    )

    if len(regions) != len(known):
        return None

    expected_extent = min(max(box.width, box.height) for box in known)

    sizes = detector.config.sizes

    minimum_extent = max(
        (size for size in sizes if size <= expected_extent * 0.90),
        default=min(sizes),
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    detections = detector.detect_regions(
        hsv,
        regions,
        min_extent=minimum_extent,
    )

    if not detections:
        return None

    candidates = tuple(make_candidate(detection) for detection in detections)

    verification = verifier.verify(
        image,
        candidates,
    )

    confirmed = tuple(BoundingBox(*map(int, pig.bbox)) for pig in verification.pigs)

    if not locations_confirmed(known, confirmed):
        return None

    return len(confirmed)
