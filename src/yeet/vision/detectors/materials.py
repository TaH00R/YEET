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

    sky_contrast: int = 22
    sky_coverage: float = 0.25
    minimum_sky_pixels: int = 64

    def __post_init__(self):
        if type(self.sky_contrast) is not int or not 0 <= self.sky_contrast <= 255:
            raise ValueError("Invalid sky contrast")

        if not 0 < self.sky_coverage <= 1:
            raise ValueError("Invalid sky coverage")

        if type(self.minimum_sky_pixels) is not int or self.minimum_sky_pixels <= 0:
            raise ValueError("Invalid sky sample size")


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


def suppress_sky(mask, hsv, config):
    hue, saturation, value = cv2.split(hsv)

    sky = (
        (hue >= config.ice.hue_min)
        & (hue <= config.ice.hue_max)
        & (value >= config.ice.value_min)
    )

    result = mask.copy()
    minimum = max(
        config.minimum_sky_pixels,
        hsv.shape[1] * config.sky_coverage,
    )

    for row in np.flatnonzero(mask.any(axis=1)):
        selected = sky[row]

        if np.count_nonzero(selected) < minimum:
            continue

        background = np.median(saturation[row][selected])
        result[row][saturation[row] < background + config.sky_contrast] = 0

    return result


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
            ice=suppress_sky(
                threshold_hsv(
                    hsv,
                    self.config.ice,
                ),
                hsv,
                self.config,
            ),
        )
