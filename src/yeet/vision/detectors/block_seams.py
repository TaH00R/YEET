from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from yeet.vision.detectors.block_decomposition import RectangleRegion


@dataclass(frozen=True, slots=True)
class SeamConfig:
    min_side: int = 6
    min_area: int = 60
    sampling_radius: int = 3
    min_contrast: float = 12.0
    min_continuity: float = 0.70
    max_depth: int = 5
    max_parts: int = 32
    trim_fraction: float = 0.10

    def __post_init__(self):
        if self.min_side < 1:
            raise ValueError("Invalid minimum side")

        if self.min_area < 1:
            raise ValueError("Invalid minimum area")

        if self.sampling_radius < 1:
            raise ValueError("Invalid sampling radius")

        if not isfinite(self.min_contrast) or self.min_contrast <= 0:
            raise ValueError("Invalid contrast threshold")

        if not 0 < self.min_continuity <= 1:
            raise ValueError("Invalid continuity threshold")

        if self.max_depth < 0:
            raise ValueError("Invalid maximum depth")

        if self.max_parts < 1:
            raise ValueError("Invalid part limit")

        if not 0 <= self.trim_fraction < 0.5:
            raise ValueError("Invalid trim fraction")


@dataclass(frozen=True, slots=True)
class Seam:
    axis: str
    position: int
    strength: float
    continuity: float

    @property
    def score(self) -> float:
        return self.strength * self.continuity


@dataclass(frozen=True, slots=True)
class SeamSplit:
    parent: RectangleRegion
    seam: Seam
    children: tuple[RectangleRegion, RectangleRegion]


@dataclass(frozen=True, slots=True)
class SeamResult:
    original: RectangleRegion
    rectangles: tuple[RectangleRegion, ...]
    splits: tuple[SeamSplit, ...]

    @property
    def split_count(self) -> int:
        return len(self.splits)

    @property
    def area(self) -> int:
        return sum(region.area for region in self.rectangles)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    if image.size == 0:
        raise ValueError("Empty image")

    if image.ndim == 2:
        return image

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    raise ValueError("Expected grayscale or BGR image")


def validate_region(
    gray: np.ndarray,
    region: RectangleRegion,
) -> None:
    height, width = gray.shape

    if (
        region.x < 0
        or region.y < 0
        or region.width <= 0
        or region.height <= 0
        or region.x + region.width > width
        or region.y + region.height > height
    ):
        raise ValueError("Rectangle outside image")


def seam_profile(
    patch: np.ndarray,
    config: SeamConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if patch.ndim != 2:
        raise ValueError("Expected grayscale patch")

    height, width = patch.shape

    strengths = np.zeros(width, dtype=np.float32)
    continuity = np.zeros(width, dtype=np.float32)

    radius = config.sampling_radius

    if height == 0 or width <= 2 * radius:
        return strengths, continuity

    trim = int(height * config.trim_fraction)

    interior = patch[trim : height - trim] if trim else patch

    values = interior.astype(np.float32)

    center = values[:, radius : width - radius]
    left = values[:, : width - 2 * radius]
    right = values[:, 2 * radius :]

    contrast = np.maximum(
        (left + right) * 0.5 - center,
        0.0,
    )

    strengths[radius : width - radius] = contrast.mean(axis=0)

    continuity[radius : width - radius] = (contrast >= config.min_contrast).mean(axis=0)

    return strengths, continuity


class BlockSeamDetector:
    def __init__(
        self,
        config: SeamConfig | None = None,
    ) -> None:
        self.config = config or SeamConfig()

    def _axis_seams(
        self,
        patch: np.ndarray,
        axis: str,
    ) -> tuple[Seam, ...]:
        config = self.config

        height, width = patch.shape

        strengths, continuity = seam_profile(
            patch,
            config,
        )

        minimum = max(
            config.min_side,
            config.sampling_radius,
        )

        candidates = []

        for position in range(minimum, width - minimum + 1):
            if position >= width:
                break

            if strengths[position] < config.min_contrast:
                continue

            if continuity[position] < config.min_continuity:
                continue

            if position * height < config.min_area:
                continue

            if (width - position) * height < config.min_area:
                continue

            candidates.append(
                Seam(
                    axis=axis,
                    position=position,
                    strength=float(strengths[position]),
                    continuity=float(continuity[position]),
                )
            )

        return tuple(candidates)

    def detect(
        self,
        image: np.ndarray,
        region: RectangleRegion,
    ) -> tuple[Seam, ...]:
        gray = to_grayscale(image)

        validate_region(gray, region)

        patch = gray[
            region.y : region.y + region.height,
            region.x : region.x + region.width,
        ]

        candidates = self._axis_seams(patch, "vertical") + self._axis_seams(
            patch.T, "horizontal"
        )

        return tuple(
            sorted(
                candidates,
                key=lambda seam: (
                    -seam.score,
                    seam.axis,
                    seam.position,
                ),
            )
        )

    @staticmethod
    def split(
        region: RectangleRegion,
        seam: Seam,
    ) -> tuple[RectangleRegion, RectangleRegion]:
        position = seam.position

        if seam.axis == "vertical":
            if not 0 < position < region.width:
                raise ValueError("Invalid vertical seam")

            return (
                RectangleRegion(
                    region.x,
                    region.y,
                    position,
                    region.height,
                ),
                RectangleRegion(
                    region.x + position,
                    region.y,
                    region.width - position,
                    region.height,
                ),
            )

        if seam.axis == "horizontal":
            if not 0 < position < region.height:
                raise ValueError("Invalid horizontal seam")

            return (
                RectangleRegion(
                    region.x,
                    region.y,
                    region.width,
                    position,
                ),
                RectangleRegion(
                    region.x,
                    region.y + position,
                    region.width,
                    region.height - position,
                ),
            )

        raise ValueError("Invalid seam axis")

    def refine(
        self,
        image: np.ndarray,
        region: RectangleRegion,
    ) -> SeamResult:
        gray = to_grayscale(image)

        validate_region(gray, region)

        pending = [(region, 0)]
        rectangles = []
        splits = []

        while pending:
            current, depth = pending.pop()

            part_count = len(rectangles) + len(pending) + 1

            if depth >= self.config.max_depth or part_count >= self.config.max_parts:
                rectangles.append(current)
                continue

            candidates = self.detect(gray, current)

            if not candidates:
                rectangles.append(current)
                continue

            seam = candidates[0]

            first, second = self.split(current, seam)

            splits.append(
                SeamSplit(
                    parent=current,
                    seam=seam,
                    children=(first, second),
                )
            )

            pending.append((second, depth + 1))
            pending.append((first, depth + 1))

        rectangles.sort(key=lambda item: (item.y, item.x))

        return SeamResult(
            original=region,
            rectangles=tuple(rectangles),
            splits=tuple(splits),
        )
