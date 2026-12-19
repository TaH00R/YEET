from dataclasses import dataclass, replace
from math import ceil, floor, isfinite

import numpy as np

from yeet.vision.detectors.base import Detection
from yeet.vision.detectors.birds import (
    BirdDetectionResult,
    BirdDetector,
)
from yeet.vision.detectors.slingshot import SlingshotDetection


@dataclass(frozen=True, slots=True)
class BirdSearchRegion:
    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        if not (0 <= self.x0 < self.x1 and 0 <= self.y0 < self.y1):
            raise ValueError("Invalid search region")

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (
            self.x0,
            self.y0,
            self.width,
            self.height,
        )

    def crop(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]

        if self.x1 > width or self.y1 > height:
            raise ValueError("Search region outside image")

        return image[
            self.y0 : self.y1,
            self.x0 : self.x1,
        ]


@dataclass(frozen=True, slots=True)
class BirdSearchConfig:
    backward_extent: float = 1.5
    forward_extent: float = 4.0
    upward_extent: float = 0.8
    downward_extent: float = 1.6
    min_slingshot_score: float = 0.75
    queue_direction: int = 1

    def __post_init__(self) -> None:
        extents = (
            self.backward_extent,
            self.forward_extent,
            self.upward_extent,
            self.downward_extent,
        )

        if any(not isfinite(value) or value <= 0 for value in extents):
            raise ValueError("Search extents must be finite and positive")

        if not 0 <= self.min_slingshot_score <= 1:
            raise ValueError("Invalid slingshot score threshold")

        if self.queue_direction not in (-1, 1):
            raise ValueError("Invalid queue direction")


@dataclass(frozen=True, slots=True)
class ContextualBirdResult:
    detections: tuple[Detection, ...]
    local_result: BirdDetectionResult
    region: BirdSearchRegion
    frame_area: int
    used_fallback: bool

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def processed_pixels(self) -> int:
        return self.region.area

    @property
    def processed_fraction(self) -> float:
        return self.processed_pixels / self.frame_area

    @property
    def pixel_reduction(self) -> float:
        return 1.0 - self.processed_fraction


def build_search_region(
    width: int,
    height: int,
    slingshot: SlingshotDetection | None,
    config: BirdSearchConfig,
) -> tuple[BirdSearchRegion, bool]:
    if width <= 0 or height <= 0:
        raise ValueError("Invalid frame dimensions")

    full_region = BirdSearchRegion(
        x0=0,
        y0=0,
        x1=width,
        y1=height,
    )

    if slingshot is None:
        return full_region, True

    if not isfinite(slingshot.score) or slingshot.score < config.min_slingshot_score:
        return full_region, True

    x, y, sling_width, sling_height = slingshot.bbox
    anchor_x, anchor_y = slingshot.anchor

    if (
        sling_width <= 0
        or sling_height <= 0
        or x < 0
        or y < 0
        or x + sling_width > width
        or y + sling_height > height
        or not isfinite(anchor_x)
        or not isfinite(anchor_y)
        or not 0 <= anchor_x < width
        or not 0 <= anchor_y < height
    ):
        return full_region, True

    scale = float(max(sling_width, sling_height))

    backward = config.backward_extent * scale
    forward = config.forward_extent * scale

    if config.queue_direction == 1:
        left_extent = backward
        right_extent = forward
    else:
        left_extent = forward
        right_extent = backward

    x0 = max(
        0,
        floor(anchor_x - left_extent),
    )

    y0 = max(
        0,
        floor(anchor_y - config.upward_extent * scale),
    )

    x1 = min(
        width,
        ceil(anchor_x + right_extent),
    )

    y1 = min(
        height,
        ceil(anchor_y + config.downward_extent * scale),
    )

    if x0 >= x1 or y0 >= y1:
        return full_region, True

    return BirdSearchRegion(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
    ), False


def restore_detection(
    detection: Detection,
    region: BirdSearchRegion,
) -> Detection:
    if region.x0 == 0 and region.y0 == 0:
        return detection

    component = detection.features.component

    translated_component = replace(
        component,
        x=component.x + region.x0,
        y=component.y + region.y0,
        center_x=component.center_x + region.x0,
        center_y=component.center_y + region.y0,
    )

    translated_features = replace(
        detection.features,
        component=translated_component,
    )

    return replace(
        detection,
        features=translated_features,
    )


class ContextualBirdDetector:
    def __init__(
        self,
        detector: BirdDetector,
        config: BirdSearchConfig | None = None,
    ) -> None:
        self.detector = detector
        self.config = config if config is not None else BirdSearchConfig()

    def detect_hsv(
        self,
        hsv: np.ndarray,
        slingshot: SlingshotDetection | None,
    ) -> ContextualBirdResult:
        if (
            not isinstance(hsv, np.ndarray)
            or hsv.ndim != 3
            or hsv.shape[2] != 3
            or hsv.dtype != np.uint8
            or hsv.size == 0
        ):
            raise ValueError("Expected a nonempty uint8 HSV image")

        height, width = hsv.shape[:2]

        region, fallback = build_search_region(
            width,
            height,
            slingshot,
            self.config,
        )

        local_hsv = region.crop(hsv)

        local_result = self.detector.detect_hsv(local_hsv)

        detections = tuple(
            restore_detection(detection, region)
            for detection in local_result.detections
        )

        return ContextualBirdResult(
            detections=detections,
            local_result=local_result,
            region=region,
            frame_area=width * height,
            used_fallback=fallback,
        )
