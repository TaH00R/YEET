from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from yeet.vision.detectors.block_decomposition import RectangleRegion


class ExclusionKind(StrEnum):
    TERRAIN = "terrain"
    SLINGSHOT = "slingshot"
    BIRD = "bird"
    PIG = "pig"
    BACKGROUND = "background"
    HUD = "hud"


@dataclass(frozen=True, slots=True)
class ExclusionPolygon:
    kind: ExclusionKind
    points: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if len(self.points) < 3:
            raise ValueError("Polygon requires at least three points")


@dataclass(frozen=True, slots=True)
class ExclusionConfig:
    terrain_overlap: float = 0.35
    entity_overlap: float = 0.40
    background_overlap: float = 0.50

    def __post_init__(self):
        for value in (
            self.terrain_overlap,
            self.entity_overlap,
            self.background_overlap,
        ):
            if not 0 < value <= 1:
                raise ValueError("Invalid overlap threshold")

    def threshold(self, kind: ExclusionKind) -> float:
        if kind == ExclusionKind.TERRAIN:
            return self.terrain_overlap

        if kind == ExclusionKind.BACKGROUND:
            return self.background_overlap

        return self.entity_overlap


@dataclass(frozen=True, slots=True)
class ExclusionDecision:
    region: RectangleRegion
    accepted: bool
    reason: ExclusionKind | None
    overlap: float


@dataclass(frozen=True, slots=True)
class ExclusionResult:
    decisions: tuple[ExclusionDecision, ...]

    @property
    def accepted(self) -> tuple[RectangleRegion, ...]:
        return tuple(
            decision.region for decision in self.decisions if decision.accepted
        )

    @property
    def rejected(self) -> tuple[ExclusionDecision, ...]:
        return tuple(decision for decision in self.decisions if not decision.accepted)


def rectangle_polygon(
    region: RectangleRegion,
    kind: ExclusionKind,
) -> ExclusionPolygon:
    x, y, width, height = region.bbox

    if width <= 0 or height <= 0:
        raise ValueError("Invalid rectangle")

    return ExclusionPolygon(
        kind=kind,
        points=(
            (x, y),
            (x + width - 1, y),
            (x + width - 1, y + height - 1),
            (x, y + height - 1),
        ),
    )


class ExclusionMap:
    def __init__(
        self,
        shape: tuple[int, int],
        polygons: tuple[ExclusionPolygon, ...] = (),
    ) -> None:
        height, width = shape

        if height <= 0 or width <= 0:
            raise ValueError("Invalid image shape")

        self.shape = shape
        self._masks = {}
        self._integrals = {}

        for polygon in polygons:
            mask = self._masks.setdefault(
                polygon.kind,
                np.zeros(shape, dtype=np.uint8),
            )

            points = np.asarray(
                polygon.points,
                dtype=np.int32,
            )

            cv2.fillPoly(mask, [points], 1)

        for kind, mask in self._masks.items():
            self._integrals[kind] = cv2.integral(
                mask,
                sdepth=cv2.CV_64F,
            )

    @property
    def kinds(self) -> tuple[ExclusionKind, ...]:
        return tuple(self._masks)

    def mask(self, kind: ExclusionKind) -> np.ndarray:
        if kind not in self._masks:
            return np.zeros(self.shape, dtype=np.uint8)

        return self._masks[kind].copy() * 255

    @property
    def combined(self) -> np.ndarray:
        result = np.zeros(self.shape, dtype=np.uint8)

        for mask in self._masks.values():
            result |= mask

        return result * 255

    def validate_region(self, region: RectangleRegion) -> None:
        height, width = self.shape

        if (
            region.x < 0
            or region.y < 0
            or region.width <= 0
            or region.height <= 0
            or region.x + region.width > width
            or region.y + region.height > height
        ):
            raise ValueError("Rectangle outside image")

    def overlap(
        self,
        region: RectangleRegion,
        kind: ExclusionKind,
    ) -> float:
        self.validate_region(region)

        integral = self._integrals.get(kind)

        if integral is None:
            return 0.0

        x0 = region.x
        y0 = region.y
        x1 = x0 + region.width
        y1 = y0 + region.height

        area = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]

        return float(area / region.area)

    def suppress_mask(self, mask: np.ndarray) -> np.ndarray:
        if mask.shape != self.shape:
            raise ValueError("Mask shape mismatch")

        if mask.dtype != np.uint8:
            raise ValueError("Expected uint8 mask")

        result = mask.copy()
        result[self.combined != 0] = 0

        return result


class BlockExclusionFilter:
    def __init__(
        self,
        config: ExclusionConfig | None = None,
    ) -> None:
        self.config = config or ExclusionConfig()

    def evaluate(
        self,
        region: RectangleRegion,
        exclusions: ExclusionMap,
    ) -> ExclusionDecision:
        exclusions.validate_region(region)

        rejected = []

        for kind in exclusions.kinds:
            overlap = exclusions.overlap(region, kind)
            threshold = self.config.threshold(kind)

            if overlap >= threshold:
                rejected.append((overlap / threshold, kind, overlap))

        if not rejected:
            return ExclusionDecision(
                region=region,
                accepted=True,
                reason=None,
                overlap=0.0,
            )

        _, reason, overlap = max(
            rejected,
            key=lambda item: (
                item[0],
                item[2],
                item[1].value,
            ),
        )

        return ExclusionDecision(
            region=region,
            accepted=False,
            reason=reason,
            overlap=overlap,
        )

    def apply(
        self,
        regions: tuple[RectangleRegion, ...],
        exclusions: ExclusionMap,
    ) -> ExclusionResult:
        return ExclusionResult(
            decisions=tuple(self.evaluate(region, exclusions) for region in regions)
        )
