from dataclasses import dataclass

import cv2
import numpy as np

from yeet.world.geometry import Point
from yeet.world.terrain import (
    TerrainMap,
    TerrainRegion,
    validate_mask,
)


@dataclass(frozen=True, slots=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("Invalid HSV dimensions")

        for lower, upper, limit in zip(
            self.lower,
            self.upper,
            (179, 255, 255),
            strict=True,
        ):
            if not 0 <= lower <= upper <= limit:
                raise ValueError("Invalid HSV bounds")


DEFAULT_RANGES = (
    HSVRange(
        lower=(5, 75, 30),
        upper=(28, 255, 230),
    ),
    HSVRange(
        lower=(30, 60, 30),
        upper=(85, 255, 230),
    ),
)


@dataclass(frozen=True, slots=True)
class TerrainSegmentationConfig:
    color_ranges: tuple[HSVRange, ...] = DEFAULT_RANGES

    min_component_area: int = 100
    opening_size: int = 3
    closing_size: int = 3

    bottom_anchor_rows: int = 5

    include_platforms: bool = False
    min_platform_area: int = 250
    min_platform_width: int = 30

    contour_epsilon: float = 2.0

    def __post_init__(self) -> None:
        if not self.color_ranges:
            raise ValueError("No terrain color ranges")

        for value in (
            self.min_component_area,
            self.bottom_anchor_rows,
            self.min_platform_area,
            self.min_platform_width,
        ):
            if type(value) is not int:
                raise TypeError("Invalid integer parameter")

            if value <= 0:
                raise ValueError("Invalid component parameter")

        for value in (
            self.opening_size,
            self.closing_size,
        ):
            if type(value) is not int:
                raise TypeError("Invalid kernel type")

            if value < 0 or (value > 0 and value % 2 == 0):
                raise ValueError("Invalid kernel size")

        if not np.isfinite(self.contour_epsilon):
            raise ValueError("Invalid contour epsilon")

        if self.contour_epsilon < 0.0:
            raise ValueError("Negative contour epsilon")


DEFAULT_CONFIG = TerrainSegmentationConfig()


@dataclass(frozen=True, slots=True)
class TerrainSegmentationResult:
    terrain: TerrainMap
    candidate_pixels: int
    cleaned_pixels: int
    accepted_components: int
    rejected_components: int


def validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Expected numpy image")

    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected nonempty RGB image")

    if image.dtype != np.uint8:
        raise TypeError("Expected uint8 image")


def segment_colors(
    image: np.ndarray,
    color_ranges: tuple[HSVRange, ...],
) -> np.ndarray:
    validate_image(image)

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV,
    )

    result = np.zeros(
        image.shape[:2],
        dtype=np.uint8,
    )

    for color_range in color_ranges:
        mask = cv2.inRange(
            hsv,
            np.array(
                color_range.lower,
                dtype=np.uint8,
            ),
            np.array(
                color_range.upper,
                dtype=np.uint8,
            ),
        )

        result = cv2.bitwise_or(
            result,
            mask,
        )

    return result


def clean_mask(
    mask: np.ndarray,
    config: TerrainSegmentationConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    validate_mask(mask)

    result = (
        np.asarray(
            mask != 0,
            dtype=np.uint8,
        )
        * 255
    )

    for operation, size in (
        (cv2.MORPH_OPEN, config.opening_size),
        (cv2.MORPH_CLOSE, config.closing_size),
    ):
        if size == 0:
            continue

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size),
        )

        result = cv2.morphologyEx(
            result,
            operation,
            kernel,
        )

    return result


class TerrainSegmenter:
    def __init__(
        self,
        config: TerrainSegmentationConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config

    def reconstruct(
        self,
        image: np.ndarray,
        exclusion_mask: np.ndarray | None = None,
    ) -> TerrainSegmentationResult:
        candidate = segment_colors(
            image,
            self.config.color_ranges,
        )

        if exclusion_mask is not None:
            validate_mask(exclusion_mask)

            if exclusion_mask.shape != candidate.shape:
                raise ValueError("Exclusion mask shape mismatch")

            candidate[exclusion_mask != 0] = 0

        candidate_pixels = int(np.count_nonzero(candidate))

        cleaned = clean_mask(
            candidate,
            self.config,
        )

        if exclusion_mask is not None:
            cleaned[exclusion_mask != 0] = 0

        cleaned_pixels = int(np.count_nonzero(cleaned))

        total, labels, stats, _ = cv2.connectedComponentsWithStats(
            cleaned,
            connectivity=8,
        )

        ground_labels = set(
            np.unique(
                labels[
                    -self.config.bottom_anchor_rows :,
                    :,
                ]
            ).tolist()
        )

        ground_labels.discard(0)

        accepted_labels = np.zeros(
            total,
            dtype=np.uint8,
        )

        accepted_ground = np.zeros(
            total,
            dtype=np.uint8,
        )

        regions = []

        for label in range(1, total):
            area = int(stats[label, cv2.CC_STAT_AREA])

            if area < self.config.min_component_area:
                continue

            ground_connected = label in ground_labels

            width = int(stats[label, cv2.CC_STAT_WIDTH])

            platform = (
                self.config.include_platforms
                and area >= self.config.min_platform_area
                and width >= self.config.min_platform_width
            )

            if not ground_connected and not platform:
                continue

            accepted_labels[label] = 1

            if ground_connected:
                accepted_ground[label] = 1

            x = int(stats[label, cv2.CC_STAT_LEFT])

            y = int(stats[label, cv2.CC_STAT_TOP])

            height = int(stats[label, cv2.CC_STAT_HEIGHT])

            component = (
                np.asarray(
                    labels[y : y + height, x : x + width] == label,
                    dtype=np.uint8,
                )
                * 255
            )

            contours, _ = cv2.findContours(
                component,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            contour = ()

            if contours:
                largest = max(
                    contours,
                    key=cv2.contourArea,
                )

                simplified = cv2.approxPolyDP(
                    largest,
                    self.config.contour_epsilon,
                    True,
                )

                contour = tuple(
                    Point(
                        float(px + x),
                        float(py + y),
                    )
                    for px, py in simplified.reshape(-1, 2)
                )

            regions.append(
                TerrainRegion(
                    id=len(regions) + 1,
                    area=area,
                    ground_connected=ground_connected,
                    contour=contour,
                )
            )

        occupancy = accepted_labels[labels]
        ground = accepted_ground[labels]

        terrain = TerrainMap(
            mask=occupancy,
            ground_mask=ground,
            regions=regions,
        )

        return TerrainSegmentationResult(
            terrain=terrain,
            candidate_pixels=candidate_pixels,
            cleaned_pixels=cleaned_pixels,
            accepted_components=len(regions),
            rejected_components=total - 1 - len(regions),
        )
