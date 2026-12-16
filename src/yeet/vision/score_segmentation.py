from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.vision.result_stability import crop_region


@dataclass(frozen=True, slots=True)
class DigitGlyph:
    image: NDArray[np.uint8]
    bbox: tuple[int, int, int, int]


def extract_final_score_region(
    frame: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    return crop_region(
        frame,
        (0.35, 0.548, 0.65, 0.615),
    )


def score_mask(
    image: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
        or image.dtype != np.uint8
    ):
        raise ValueError("Invalid score image")

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    return cv2.inRange(
        hsv,
        np.array([8, 20, 170], dtype=np.uint8),
        np.array([45, 255, 255], dtype=np.uint8),
    )


def normalize_glyph(
    mask: NDArray[np.uint8],
    width: int = 24,
    height: int = 36,
    padding: int = 2,
) -> NDArray[np.uint8]:
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Invalid glyph mask")

    if padding < 0 or width <= 2 * padding or height <= 2 * padding:
        raise ValueError("Invalid normalization dimensions")

    binary = np.where(
        mask > 0,
        255,
        0,
    ).astype(np.uint8)

    points = cv2.findNonZero(binary)

    if points is None:
        raise ValueError("Empty glyph")

    x, y, w, h = cv2.boundingRect(points)

    cropped = binary[
        y : y + h,
        x : x + w,
    ]

    scale = min(
        (width - 2 * padding) / w,
        (height - 2 * padding) / h,
    )

    target_w = max(1, round(w * scale))
    target_h = max(1, round(h * scale))

    resized = cv2.resize(
        cropped,
        (target_w, target_h),
        interpolation=cv2.INTER_NEAREST,
    )

    output = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    left = (width - target_w) // 2
    top = (height - target_h) // 2

    output[
        top : top + target_h,
        left : left + target_w,
    ] = resized

    return output


def segment_digits(
    mask: NDArray[np.uint8],
    min_area: int = 20,
    min_height: int = 12,
) -> tuple[DigitGlyph, ...]:
    if mask.ndim != 2 or mask.size == 0 or mask.dtype != np.uint8:
        raise ValueError("Invalid digit mask")

    if min_area <= 0 or min_height <= 0:
        raise ValueError("Invalid component constraints")

    binary = np.where(
        mask > 0,
        255,
        0,
    ).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )

    glyphs = []

    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])

        if area < min_area or h < min_height:
            continue

        if w / h > 1.2:
            continue

        component = labels[
            y : y + h,
            x : x + w,
        ]

        isolated = np.where(
            component == index,
            255,
            0,
        ).astype(np.uint8)

        glyphs.append(
            DigitGlyph(
                image=normalize_glyph(isolated),
                bbox=(x, y, w, h),
            )
        )

    glyphs.sort(key=lambda glyph: glyph.bbox[0])

    return tuple(glyphs)


def extract_score_glyphs(
    frame: NDArray[np.uint8],
) -> tuple[DigitGlyph, ...]:
    region = extract_final_score_region(frame)

    return segment_digits(score_mask(region))
