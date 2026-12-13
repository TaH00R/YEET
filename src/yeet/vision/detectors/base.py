from dataclasses import dataclass
from math import isfinite

from yeet.vision.components import Component
from yeet.vision.features import ShapeFeatures


@dataclass(frozen=True, slots=True)
class ShapeConstraints:
    min_area: int = 80
    max_area: int = 15000
    min_aspect: float = 0.55
    max_aspect: float = 1.80
    min_fill: float = 0.40
    min_circularity: float = 0.35
    min_solidity: float = 0.65

    def __post_init__(self) -> None:
        if self.min_area < 1:
            raise ValueError("Minimum area must be positive")

        if self.max_area < self.min_area:
            raise ValueError("Invalid area range")

        if not (
            isfinite(self.min_aspect)
            and isfinite(self.max_aspect)
            and 0 < self.min_aspect <= self.max_aspect
        ):
            raise ValueError("Invalid aspect ratio range")

        for value in (
            self.min_fill,
            self.min_circularity,
            self.min_solidity,
        ):
            if not 0 <= value <= 1:
                raise ValueError("Shape thresholds must be in [0, 1]")

    def accepts_component(
        self,
        component: Component,
    ) -> bool:
        return (
            self.min_area <= component.area <= self.max_area
            and self.min_aspect <= component.aspect_ratio <= self.max_aspect
            and component.fill_ratio >= self.min_fill
        )

    def accepts(
        self,
        features: ShapeFeatures,
    ) -> bool:
        return (
            self.accepts_component(features.component)
            and features.circularity >= self.min_circularity
            and features.solidity >= self.min_solidity
        )


@dataclass(frozen=True, slots=True)
class Detection:
    kind: str
    features: ShapeFeatures
    score: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.features.bbox

    @property
    def center(self) -> tuple[float, float]:
        return self.features.center

    @property
    def area(self) -> int:
        return self.features.area


def shape_score(features: ShapeFeatures) -> float:
    ratio = features.aspect_ratio

    symmetry = min(ratio, 1.0 / ratio)

    score = (
        0.35 * features.circularity
        + 0.30 * features.solidity
        + 0.20 * features.fill_ratio
        + 0.15 * symmetry
    )

    return max(0.0, min(1.0, score))
