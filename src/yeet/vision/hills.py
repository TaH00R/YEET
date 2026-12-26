from dataclasses import dataclass

import cv2
import numpy as np

from yeet.physics.collision import CollisionBox
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class HillConfig:
    lower: tuple[int, int, int] = (3, 70, 18)
    upper: tuple[int, int, int] = (24, 255, 95)
    outline: int = 5
    texture: int = 19
    thickness: int = 13
    minimum_area: int = 1200
    column: int = 8
    tolerance: int = 3


DEFAULT_HILL_CONFIG = HillConfig()


def hill_mask(image, config=DEFAULT_HILL_CONFIG):
    mask = cv2.inRange(
        cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
        config.lower,
        config.upper,
    )

    for operation, size in (
        (cv2.MORPH_OPEN, config.outline),
        (cv2.MORPH_CLOSE, config.texture),
        (cv2.MORPH_OPEN, config.thickness),
    ):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.morphologyEx(mask, operation, kernel)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    accepted = stats[:, cv2.CC_STAT_AREA] >= config.minimum_area
    accepted[0] = False

    return accepted[labels]


def column_runs(column):
    edges = np.flatnonzero(np.diff(np.pad(column.astype(np.int8), 1)))

    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def hill_boxes(mask, slingshot, scale, radius, config=DEFAULT_HILL_CONFIG):
    """Solid terrain right of the slingshot, relative to its anchor.

    The outline is drawn in by the bird radius, which collision checks add back.
    """
    inset = max(0, round(radius * scale))
    kernel = np.ones((2 * inset + 1, 2 * inset + 1), np.uint8)
    solid = cv2.erode(
        mask.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE
    ).astype(bool)

    slabs = []
    active = []

    for left in range(slingshot.bbox.right, solid.shape[1], config.column):
        right = min(left + config.column, solid.shape[1])
        extended = []

        for top, bottom in column_runs(solid[:, (left + right) // 2]):
            for slab in active:
                if (
                    abs(slab[2] - top) <= config.tolerance
                    and abs(slab[3] - bottom) <= config.tolerance
                ):
                    slab[1] = right
                    extended.append(slab)
                    break

            else:
                slab = [left, right, top, bottom]
                slabs.append(slab)
                extended.append(slab)

        active = extended

    anchor = slingshot.anchor

    return tuple(
        CollisionBox(
            str(-1 - index),
            Point((left - anchor.x) / scale, (anchor.y - bottom) / scale),
            Point((right - anchor.x) / scale, (anchor.y - top) / scale),
        )
        for index, (left, right, top, bottom) in enumerate(slabs)
    )
