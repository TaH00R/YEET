import numpy as np

from yeet.world.geometry import BoundingBox


def confirm_bird_count(
    observations: tuple[int, ...],
    minimum_support: int = 3,
) -> int | None:
    if minimum_support < 2:
        raise ValueError("Invalid inventory support threshold")

    if not observations:
        return None

    if any(count <= 0 for count in observations):
        raise ValueError("Invalid bird count")

    largest = max(observations)

    if observations.count(largest) < minimum_support:
        return None

    return largest


def retained_pig_count(
    reference: np.ndarray,
    current: np.ndarray,
    known: tuple[BoundingBox, ...],
    observed: tuple[BoundingBox, ...],
    *,
    mean_threshold: float = 16.0,
    pixel_threshold: int = 24,
    changed_threshold: float = 0.20,
) -> int | None:
    if reference.shape != current.shape:
        return None

    if reference.ndim != 3 or reference.shape[2] != 3:
        return None

    if not known or len(observed) > len(known):
        return None

    height, width = reference.shape[:2]

    for box in known:
        if box.x < 0 or box.y < 0 or box.right > width or box.bottom > height:
            return None

        first = reference[
            box.y : box.bottom,
            box.x : box.right,
        ].astype(np.int16)

        second = current[
            box.y : box.bottom,
            box.x : box.right,
        ].astype(np.int16)

        difference = np.abs(first - second).max(axis=2)

        if difference.mean() > mean_threshold:
            return None

        changed = (
            np.count_nonzero(
                difference > pixel_threshold,
            )
            / difference.size
        )

        if changed > changed_threshold:
            return None

    for box in observed:
        if not any(
            box.intersection_area(previous) / min(box.area, previous.area) >= 0.30
            for previous in known
        ):
            return None

    return len(known)
