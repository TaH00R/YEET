from dataclasses import dataclass

import cv2
import numpy as np

from yeet.vision.detectors.rectangle_kernel import largest_rectangle_kernel


@dataclass(frozen=True, slots=True)
class RectangleRegion:
    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (
            self.x + (self.width - 1) / 2,
            self.y + (self.height - 1) / 2,
        )

    @property
    def aspect_ratio(self) -> float:
        return max(self.width, self.height) / min(self.width, self.height)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


@dataclass(frozen=True, slots=True)
class DecompositionConfig:
    min_area: int = 60
    min_side: int = 4
    max_aspect_ratio: float = 20.0
    max_rectangles: int = 64
    min_remaining_fraction: float = 0.05
    max_roi_pixels: int = 160_000

    def __post_init__(self):
        if self.min_area <= 0:
            raise ValueError("Invalid minimum area")

        if self.min_side <= 0:
            raise ValueError("Invalid minimum side")

        if self.max_aspect_ratio < 1:
            raise ValueError("Invalid aspect ratio")

        if self.max_rectangles <= 0:
            raise ValueError("Invalid rectangle limit")

        if not 0 <= self.min_remaining_fraction < 1:
            raise ValueError("Invalid remaining fraction")

        if self.max_roi_pixels <= 0:
            raise ValueError("Invalid ROI limit")


@dataclass(frozen=True, slots=True)
class DecompositionResult:
    rectangles: tuple[RectangleRegion, ...]
    original_pixels: int
    explained_pixels: int
    remaining_pixels: int
    residual: np.ndarray

    @property
    def coverage(self) -> float:
        if self.original_pixels == 0:
            return 0.0

        return self.explained_pixels / self.original_pixels


def largest_histogram_rectangle(
    heights: np.ndarray,
    row: int,
    config: DecompositionConfig,
) -> RectangleRegion | None:
    stack = []
    best = None
    width = len(heights)

    for index in range(width + 1):
        current = int(heights[index]) if index < width else 0
        start = index

        while stack and stack[-1][1] > current:
            left, height = stack.pop()

            start = left
            region_width = index - left

            if height < config.min_side:
                continue

            if region_width < config.min_side:
                continue

            area = height * region_width

            if area < config.min_area:
                continue

            aspect = max(height, region_width) / min(height, region_width)

            if aspect > config.max_aspect_ratio:
                continue

            if best is None or area > best.area:
                best = RectangleRegion(
                    x=left,
                    y=row - height + 1,
                    width=region_width,
                    height=height,
                )

        if current and (not stack or stack[-1][1] < current):
            stack.append((start, current))

    return best


def largest_rectangle_reference(
    mask: np.ndarray,
    config: DecompositionConfig | None = None,
) -> RectangleRegion | None:
    config = config or DecompositionConfig()

    if mask.ndim != 2:
        raise ValueError("Expected two-dimensional mask")

    if mask.dtype != np.uint8:
        raise ValueError("Expected uint8 mask")

    if mask.size == 0:
        return None

    heights = np.zeros(mask.shape[1], dtype=np.int32)

    best = None

    for row, pixels in enumerate(mask):
        heights += 1
        heights[pixels == 0] = 0

        candidate = largest_histogram_rectangle(
            heights,
            row,
            config,
        )

        if candidate is not None and (best is None or candidate.area > best.area):
            best = candidate

    return best


def largest_rectangle(
    mask: np.ndarray,
    config: DecompositionConfig | None = None,
) -> RectangleRegion | None:
    config = config or DecompositionConfig()

    if mask.ndim != 2:
        raise ValueError("Expected two-dimensional mask")

    if mask.dtype != np.uint8:
        raise ValueError("Expected uint8 mask")

    if mask.size == 0:
        return None

    x, y, width, height = largest_rectangle_kernel(
        np.ascontiguousarray(mask),
        config.min_area,
        config.min_side,
        config.max_aspect_ratio,
    )

    if x < 0:
        return None

    return RectangleRegion(
        x=x,
        y=y,
        width=width,
        height=height,
    )


class BlockDecomposer:
    def __init__(
        self,
        config: DecompositionConfig | None = None,
    ) -> None:
        self.config = config or DecompositionConfig()

    def decompose(
        self,
        mask: np.ndarray,
        offset: tuple[int, int] = (0, 0),
    ) -> DecompositionResult:
        if mask.ndim != 2:
            raise ValueError("Expected two-dimensional mask")

        if mask.dtype != np.uint8:
            raise ValueError("Expected uint8 mask")

        working = np.ascontiguousarray((mask != 0).astype(np.uint8) * 255)

        original = int(np.count_nonzero(working))
        remaining = original

        rectangles = []

        if working.size > self.config.max_roi_pixels:
            return DecompositionResult(
                rectangles=(),
                original_pixels=original,
                explained_pixels=0,
                remaining_pixels=original,
                residual=working,
            )

        while (
            remaining >= self.config.min_area
            and len(rectangles) < self.config.max_rectangles
        ):
            if remaining / original <= self.config.min_remaining_fraction:
                break

            x, y, width, height = cv2.boundingRect(working)

            if width == 0 or height == 0:
                break

            roi = working[y : y + height, x : x + width]

            rectangle = largest_rectangle(
                roi,
                self.config,
            )

            if rectangle is None:
                break

            left = x + rectangle.x
            top = y + rectangle.y

            working[
                top : top + rectangle.height,
                left : left + rectangle.width,
            ] = 0

            rectangles.append(
                RectangleRegion(
                    x=left + offset[0],
                    y=top + offset[1],
                    width=rectangle.width,
                    height=rectangle.height,
                )
            )

            remaining -= rectangle.area

        return DecompositionResult(
            rectangles=tuple(rectangles),
            original_pixels=original,
            explained_pixels=original - remaining,
            remaining_pixels=remaining,
            residual=working,
        )
