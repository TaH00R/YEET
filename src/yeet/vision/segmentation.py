from dataclasses import dataclass
from numbers import Integral

import cv2
import numpy as np

from yeet.vision.colors import (
    bgr_to_hsv_opencv,
    validate_color_image,
)


@dataclass(frozen=True, slots=True)
class HSVRange:
    hue_min: int = 0
    hue_max: int = 179
    saturation_min: int = 0
    saturation_max: int = 255
    value_min: int = 0
    value_max: int = 255

    def __post_init__(self) -> None:
        values = (
            (self.hue_min, 179),
            (self.hue_max, 179),
            (self.saturation_min, 255),
            (self.saturation_max, 255),
            (self.value_min, 255),
            (self.value_max, 255),
        )

        for value, maximum in values:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError("HSV bounds must be integers")

            if not 0 <= value <= maximum:
                raise ValueError(f"HSV bound must be in [0, {maximum}]")

        if self.saturation_min > self.saturation_max:
            raise ValueError("Invalid saturation range")

        if self.value_min > self.value_max:
            raise ValueError("Invalid value range")

    @property
    def wraps_hue(self) -> bool:
        return self.hue_min > self.hue_max


def validate_hsv(image: np.ndarray) -> None:
    validate_color_image(image)

    if np.any(image[..., 0] > 179):
        raise ValueError("OpenCV hue must be in [0, 179]")


def validate_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray):
        raise TypeError("Expected a NumPy array")

    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Expected a nonempty 2D mask")

    if mask.dtype != np.uint8:
        raise TypeError("Expected uint8 mask")

    if np.any((mask != 0) & (mask != 255)):
        raise ValueError("Mask values must be 0 or 255")


def threshold_hsv_numpy(
    image: np.ndarray,
    bounds: HSVRange,
) -> np.ndarray:
    validate_hsv(image)

    h, s, v = np.moveaxis(image, -1, 0)

    if bounds.wraps_hue:
        hue_mask = (h >= bounds.hue_min) | (h <= bounds.hue_max)
    else:
        hue_mask = (h >= bounds.hue_min) & (h <= bounds.hue_max)

    saturation_mask = (s >= bounds.saturation_min) & (s <= bounds.saturation_max)

    value_mask = (v >= bounds.value_min) & (v <= bounds.value_max)

    mask = hue_mask & saturation_mask & value_mask

    return mask.astype(np.uint8) * 255


def _threshold_hsv(
    image: np.ndarray,
    bounds: HSVRange,
) -> np.ndarray:
    if bounds.wraps_hue:
        first = cv2.inRange(
            image,
            (
                bounds.hue_min,
                bounds.saturation_min,
                bounds.value_min,
            ),
            (
                179,
                bounds.saturation_max,
                bounds.value_max,
            ),
        )

        second = cv2.inRange(
            image,
            (
                0,
                bounds.saturation_min,
                bounds.value_min,
            ),
            (
                bounds.hue_max,
                bounds.saturation_max,
                bounds.value_max,
            ),
        )

        return cv2.bitwise_or(first, second)

    return cv2.inRange(
        image,
        (
            bounds.hue_min,
            bounds.saturation_min,
            bounds.value_min,
        ),
        (
            bounds.hue_max,
            bounds.saturation_max,
            bounds.value_max,
        ),
    )


def threshold_hsv(
    image: np.ndarray,
    bounds: HSVRange,
) -> np.ndarray:
    validate_hsv(image)

    return _threshold_hsv(image, bounds)


def segment_color(
    image: np.ndarray,
    bounds: HSVRange,
) -> np.ndarray:
    hsv = bgr_to_hsv_opencv(image)

    return _threshold_hsv(hsv, bounds)


def _validate_mask_pair(
    first: np.ndarray,
    second: np.ndarray,
) -> None:
    validate_mask(first)
    validate_mask(second)

    if first.shape != second.shape:
        raise ValueError("Mask dimensions must match")


def mask_and(
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    _validate_mask_pair(first, second)

    return cv2.bitwise_and(first, second)


def mask_or(
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    _validate_mask_pair(first, second)

    return cv2.bitwise_or(first, second)


def mask_xor(
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    _validate_mask_pair(first, second)

    return cv2.bitwise_xor(first, second)


def mask_not(mask: np.ndarray) -> np.ndarray:
    validate_mask(mask)

    return cv2.bitwise_not(mask)


def foreground_ratio(mask: np.ndarray) -> float:
    validate_mask(mask)

    return cv2.countNonZero(mask) / mask.size


def apply_mask(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    validate_color_image(image)
    validate_mask(mask)

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions must match")

    return cv2.bitwise_and(image, image, mask=mask)
