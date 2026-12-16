from dataclasses import dataclass
from enum import Enum
from math import isfinite

import cv2
import numpy as np

from yeet.vision.detectors.materials import MaterialSegmentation
from yeet.world.entities import Material


class BlockShape(str, Enum):
    RECTANGLE = "rectangle"
    TRIANGLE = "triangle"
    COMPOSITE = "composite"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class BlockDetectorConfig:
    min_area: int = 40
    min_side: float = 2.0
    min_rectangularity: float = 0.78
    min_solidity: float = 0.88
    min_triangle_solidity: float = 0.90
    min_interior_coverage: float = 0.80
    polygon_epsilon: float = 0.035
    max_aspect_ratio: float = 30.0

    def __post_init__(self):
        if self.min_area < 1:
            raise ValueError("Minimum area must be positive")

        if not isfinite(self.min_side) or self.min_side <= 0:
            raise ValueError("Invalid minimum side")

        for value in (
            self.min_rectangularity,
            self.min_solidity,
            self.min_triangle_solidity,
            self.min_interior_coverage,
            self.polygon_epsilon,
        ):
            if not 0 < value <= 1:
                raise ValueError("Invalid geometry threshold")

        if not isfinite(self.max_aspect_ratio) or self.max_aspect_ratio < 1:
            raise ValueError("Invalid aspect ratio")


@dataclass(frozen=True, slots=True)
class BlockCandidate:
    material: Material
    shape: BlockShape
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    width: float
    height: float
    rotation: float
    area: float
    pixel_area: int
    rectangularity: float
    solidity: float
    occupancy: float
    interior_coverage: float
    confidence: float
    polygon: tuple[tuple[float, float], ...]

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1e-9)

    @property
    def is_primitive(self) -> bool:
        return self.shape in (
            BlockShape.RECTANGLE,
            BlockShape.TRIANGLE,
        )


@dataclass(frozen=True, slots=True)
class BlockDetectionResult:
    candidates: tuple[BlockCandidate, ...]

    @property
    def primitives(self) -> tuple[BlockCandidate, ...]:
        return tuple(
            candidate for candidate in self.candidates if candidate.is_primitive
        )

    @property
    def composites(self) -> tuple[BlockCandidate, ...]:
        return tuple(
            candidate
            for candidate in self.candidates
            if candidate.shape == BlockShape.COMPOSITE
        )

    @property
    def unknown(self) -> tuple[BlockCandidate, ...]:
        return tuple(
            candidate
            for candidate in self.candidates
            if candidate.shape == BlockShape.UNKNOWN
        )

    def by_material(
        self,
        material: Material,
    ) -> tuple[BlockCandidate, ...]:
        return tuple(
            candidate for candidate in self.candidates if candidate.material == material
        )


def normalize_rectangle(
    rectangle,
) -> tuple[float, float, float]:
    _, (width, height), angle = rectangle

    width = float(width)
    height = float(height)
    angle = float(angle)

    if height > width:
        width, height = height, width
        angle += 90.0

    angle = (angle + 90.0) % 180.0 - 90.0

    return width, height, angle


def polygon_points(
    polygon: np.ndarray,
    offset_x: int,
    offset_y: int,
) -> tuple[tuple[float, float], ...]:
    return tuple(
        (
            float(point[0] + offset_x),
            float(point[1] + offset_y),
        )
        for point in polygon.reshape(-1, 2)
    )


class BlockDetector:
    def __init__(
        self,
        config: BlockDetectorConfig | None = None,
    ) -> None:
        self.config = config or BlockDetectorConfig()

    def detect(
        self,
        segmentation: MaterialSegmentation,
    ) -> BlockDetectionResult:
        candidates = []

        for material in (
            Material.WOOD,
            Material.STONE,
            Material.ICE,
        ):
            candidates.extend(
                self.detect_mask(
                    segmentation.mask(material),
                    material,
                )
            )

        candidates.sort(
            key=lambda item: (
                item.material.value,
                item.bbox[1],
                item.bbox[0],
            )
        )

        return BlockDetectionResult(tuple(candidates))

    def detect_mask(
        self,
        mask: np.ndarray,
        material: Material,
    ) -> tuple[BlockCandidate, ...]:
        if mask.ndim != 2:
            raise ValueError("Expected a two-dimensional mask")

        if mask.dtype != np.uint8:
            raise ValueError("Expected uint8 mask")

        if mask.size == 0:
            raise ValueError("Empty mask")

        x, y, width, height = cv2.boundingRect(mask)

        if width == 0 or height == 0:
            return ()

        roi = mask[y : y + height, x : x + width]

        count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
            roi,
            8,
            cv2.CV_32S,
            cv2.CCL_DEFAULT,
        )

        candidates = []

        for label in range(1, count):
            left, top, w, h, pixel_area = map(
                int,
                stats[label],
            )

            if pixel_area < self.config.min_area:
                continue

            component = (labels[top : top + h, left : left + w] == label).astype(
                np.uint8
            ) * 255

            contours, _ = cv2.findContours(
                component,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            if not contours:
                continue

            contour = max(
                contours,
                key=cv2.contourArea,
            )

            candidate = self._candidate(
                contour,
                component,
                material,
                x + left,
                y + top,
                pixel_area,
            )

            if candidate is not None:
                candidates.append(candidate)

        candidates.sort(
            key=lambda item: (
                item.bbox[1],
                item.bbox[0],
            )
        )

        return tuple(candidates)

    def _candidate(
        self,
        contour,
        component,
        material,
        offset_x,
        offset_y,
        pixel_area,
    ) -> BlockCandidate | None:
        config = self.config

        area = float(cv2.contourArea(contour))

        if area <= 0:
            return None

        rectangle = cv2.minAreaRect(contour)

        width, height, rotation = normalize_rectangle(rectangle)

        if height < config.min_side:
            return None

        rectangle_area = width * height

        if rectangle_area <= 0:
            return None

        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))

        if hull_area <= 0:
            return None

        rectangularity = min(
            1.0,
            area / rectangle_area,
        )

        solidity = min(
            1.0,
            area / hull_area,
        )

        perimeter = cv2.arcLength(contour, True)

        approximation = cv2.approxPolyDP(
            contour,
            config.polygon_epsilon * perimeter,
            True,
        )

        filled = np.zeros_like(component)

        cv2.drawContours(
            filled,
            [contour],
            -1,
            255,
            cv2.FILLED,
        )

        interior_area = cv2.countNonZero(filled)

        interior_coverage = min(
            1.0,
            pixel_area / max(1, interior_area),
        )

        bbox_x, bbox_y, bbox_w, bbox_h = cv2.boundingRect(contour)

        occupancy = min(
            1.0,
            pixel_area / max(1, bbox_w * bbox_h),
        )

        aspect_ratio = width / height

        shape = BlockShape.UNKNOWN
        confidence = 0.0
        polygon = approximation

        if (
            interior_coverage < config.min_interior_coverage
            or solidity < config.min_solidity
        ):
            shape = BlockShape.COMPOSITE

        elif (
            len(approximation) == 3
            and solidity >= config.min_triangle_solidity
            and cv2.isContourConvex(approximation)
            and aspect_ratio <= config.max_aspect_ratio
        ):
            shape = BlockShape.TRIANGLE
            confidence = solidity * interior_coverage

        elif (
            rectangularity >= config.min_rectangularity
            and aspect_ratio <= config.max_aspect_ratio
        ):
            shape = BlockShape.RECTANGLE

            confidence = (rectangularity * solidity * interior_coverage) ** (1.0 / 3.0)

            polygon = cv2.boxPoints(rectangle)

        center_x, center_y = rectangle[0]

        return BlockCandidate(
            material=material,
            shape=shape,
            bbox=(
                offset_x + bbox_x,
                offset_y + bbox_y,
                bbox_w,
                bbox_h,
            ),
            center=(
                float(center_x + offset_x),
                float(center_y + offset_y),
            ),
            width=width,
            height=height,
            rotation=rotation,
            area=area,
            pixel_area=pixel_area,
            rectangularity=rectangularity,
            solidity=solidity,
            occupancy=occupancy,
            interior_coverage=interior_coverage,
            confidence=confidence,
            polygon=polygon_points(
                polygon,
                offset_x,
                offset_y,
            ),
        )
