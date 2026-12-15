from dataclasses import dataclass, field

import cv2
import numpy as np

from yeet.vision.colors import bgr_to_hsv_opencv
from yeet.vision.segmentation import HSVRange, threshold_hsv
from yeet.world.entities import Material


@dataclass(frozen=True, slots=True)
class MaterialDetectorConfig:
    wood: HSVRange = field(
        default_factory=lambda: HSVRange(
            hue_min=9,
            hue_max=20,
            saturation_min=155,
            value_min=97,
            value_max=244,
        )
    )

    stone: HSVRange = field(
        default_factory=lambda: HSVRange(
            saturation_max=30,
            value_min=115,
            value_max=165,
        )
    )

    ice: HSVRange = field(
        default_factory=lambda: HSVRange(
            hue_min=90,
            hue_max=107,
            saturation_min=68,
            saturation_max=188,
            value_min=182,
        )
    )


@dataclass(frozen=True, slots=True)
class MaterialSegmentation:
    wood: np.ndarray
    stone: np.ndarray
    ice: np.ndarray

    def mask(self, material: Material) -> np.ndarray:
        match material:
            case Material.WOOD:
                return self.wood
            case Material.STONE:
                return self.stone
            case Material.ICE:
                return self.ice
            case _:
                raise ValueError(f"Unsupported material: {material}")

    @property
    def combined(self) -> np.ndarray:
        return cv2.bitwise_or(
            cv2.bitwise_or(self.wood, self.stone),
            self.ice,
        )

    @property
    def unknown(self) -> np.ndarray:
        return cv2.bitwise_not(self.combined)

    def pixel_count(self, material: Material) -> int:
        return cv2.countNonZero(self.mask(material))

    def coverage(self, material: Material) -> float:
        mask = self.mask(material)
        return cv2.countNonZero(mask) / mask.size

    def classify(
        self,
        x: int,
        y: int,
    ) -> Material:
        height, width = self.wood.shape

        if not (0 <= x < width and 0 <= y < height):
            raise IndexError("Pixel outside image")

        candidates = [
            material
            for material in (
                Material.WOOD,
                Material.STONE,
                Material.ICE,
            )
            if self.mask(material)[y, x] != 0
        ]

        if len(candidates) != 1:
            return Material.UNKNOWN

        return candidates[0]


class MaterialDetector:
    def __init__(
        self,
        config: MaterialDetectorConfig | None = None,
    ) -> None:
        self.config = config if config is not None else MaterialDetectorConfig()

    def segment(
        self,
        image: np.ndarray,
    ) -> MaterialSegmentation:
        return self.segment_hsv(bgr_to_hsv_opencv(image))

    def segment_hsv(
        self,
        hsv: np.ndarray,
    ) -> MaterialSegmentation:
        return MaterialSegmentation(
            wood=threshold_hsv(
                hsv,
                self.config.wood,
            ),
            stone=threshold_hsv(
                hsv,
                self.config.stone,
            ),
            ice=threshold_hsv(
                hsv,
                self.config.ice,
            ),
        )
