import numpy as np
from numpy.typing import NDArray


def validate_pair(first, second):
    if (
        first.ndim != 2
        or second.ndim != 2
        or first.size == 0
        or first.shape != second.shape
    ):
        raise ValueError("Invalid glyph dimensions")


def glyph_iou(
    first: NDArray,
    second: NDArray,
) -> float:
    validate_pair(first, second)

    a = first > 0
    b = second > 0

    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)

    if union == 0:
        return 0.0

    return float(intersection / union)


def aligned_similarity(
    first: NDArray,
    second: NDArray,
    max_shift: int = 1,
) -> float:
    validate_pair(first, second)

    if type(max_shift) is not int or max_shift < 0:
        raise ValueError("Invalid maximum shift")

    height, width = first.shape

    a = first > 0
    b = second > 0

    total = np.count_nonzero(a) + np.count_nonzero(b)

    if total == 0:
        return 0.0

    best = 0.0

    for dy in range(-max_shift, max_shift + 1):
        if abs(dy) >= height:
            continue

        for dx in range(-max_shift, max_shift + 1):
            if abs(dx) >= width:
                continue

            ay0 = max(0, dy)
            ay1 = min(height, height + dy)

            ax0 = max(0, dx)
            ax1 = min(width, width + dx)

            by0 = ay0 - dy
            by1 = ay1 - dy

            bx0 = ax0 - dx
            bx1 = ax1 - dx

            intersection = np.count_nonzero(a[ay0:ay1, ax0:ax1] & b[by0:by1, bx0:bx1])

            union = total - intersection

            similarity = intersection / union

            best = max(best, similarity)

    return float(best)
