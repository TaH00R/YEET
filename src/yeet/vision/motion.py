import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.vision.preprocessing import grayscale


@dataclass(frozen=True, slots=True)
class MotionStats:
    mean_difference: float
    changed_pixels: int
    total_pixels: int
    changed_ratio: float
    maximum_difference: int


def frame_difference(
    previous: NDArray,
    current: NDArray,
) -> NDArray[np.uint8]:
    previous_gray = grayscale(previous)
    current_gray = grayscale(current)

    if previous_gray.shape != current_gray.shape:
        raise ValueError("Frame dimensions must match")

    return cv2.absdiff(previous_gray, current_gray)


def analyze_motion(
    previous: NDArray,
    current: NDArray,
    pixel_threshold: int = 15,
) -> MotionStats:
    if type(pixel_threshold) is not int:
        raise TypeError("Pixel threshold must be an integer")

    if not 0 <= pixel_threshold <= 255:
        raise ValueError("Pixel threshold must be between 0 and 255")

    difference = frame_difference(previous, current)

    changed_pixels = int(np.count_nonzero(difference > pixel_threshold))

    total_pixels = difference.size

    return MotionStats(
        mean_difference=float(difference.mean()),
        changed_pixels=changed_pixels,
        total_pixels=total_pixels,
        changed_ratio=changed_pixels / total_pixels,
        maximum_difference=int(difference.max()),
    )


def is_stable(
    motion: MotionStats,
    max_mean_difference: float = 2.0,
    max_changed_ratio: float = 0.01,
) -> bool:
    if not math.isfinite(max_mean_difference) or not 0 <= max_mean_difference <= 255:
        raise ValueError("Invalid mean difference threshold")

    if not math.isfinite(max_changed_ratio) or not 0 <= max_changed_ratio <= 1:
        raise ValueError("Invalid changed ratio threshold")

    return (
        motion.mean_difference <= max_mean_difference
        and motion.changed_ratio <= max_changed_ratio
    )
