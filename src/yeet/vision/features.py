from dataclasses import dataclass
from math import pi

import cv2
import numpy as np

from yeet.vision.components import Component, ComponentResult
from yeet.vision.contours import (
    contour_perimeter,
    convex_hull,
    find_contours,
    polygon_area,
)


@dataclass(frozen=True, slots=True)
class ShapeFeatures:
    component: Component
    contour_area: float
    perimeter: float
    circularity: float
    hull_area: float
    solidity: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.component.bbox

    @property
    def center(self) -> tuple[float, float]:
        return self.component.center

    @property
    def area(self) -> int:
        return self.component.area

    @property
    def aspect_ratio(self) -> float:
        return self.component.aspect_ratio

    @property
    def fill_ratio(self) -> float:
        return self.component.fill_ratio


def component_mask(
    result: ComponentResult,
    component: Component,
) -> np.ndarray:
    x, y, width, height = component.bbox

    region = result.labels[
        y : y + height,
        x : x + width,
    ]

    return (region == component.label).astype(np.uint8) * 255


def extract_features(
    result: ComponentResult,
    component: Component,
) -> ShapeFeatures:
    mask = component_mask(result, component)

    contours = find_contours(mask)

    if not contours:
        raise ValueError("Component has no contour")

    area = sum(polygon_area(contour) for contour in contours)

    perimeter = sum(contour_perimeter(contour) for contour in contours)

    points = np.concatenate(contours, axis=0)

    hull = convex_hull(points)
    hull_area = polygon_area(hull)

    circularity = 4.0 * pi * area / perimeter**2 if perimeter > 0 else 0.0

    solidity = area / hull_area if hull_area > 0 else 0.0

    return ShapeFeatures(
        component=component,
        contour_area=area,
        perimeter=perimeter,
        circularity=circularity,
        hull_area=hull_area,
        solidity=solidity,
    )


def extract_all_features(
    result: ComponentResult,
    min_area: int = 1,
    max_area: int | None = None,
) -> tuple[ShapeFeatures, ...]:
    if min_area < 1:
        raise ValueError("Minimum area must be positive")

    if max_area is not None and max_area < min_area:
        raise ValueError("Maximum area must not be below minimum")

    return tuple(
        extract_features(result, component)
        for component in result.components
        if component.area >= min_area
        and (max_area is None or component.area <= max_area)
    )


def mask_centroid(
    mask: np.ndarray,
) -> tuple[float, float] | None:
    from yeet.vision.segmentation import validate_mask

    validate_mask(mask)

    moments = cv2.moments(
        mask,
        binaryImage=True,
    )

    area = moments["m00"]

    if area == 0:
        return None

    return (
        moments["m10"] / area,
        moments["m01"] / area,
    )
