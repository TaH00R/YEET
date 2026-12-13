from dataclasses import dataclass
from math import hypot, isfinite

import cv2
import numpy as np

from yeet.vision.detectors.base import Detection
from yeet.vision.preprocessing import grayscale, validate_image


@dataclass(frozen=True, slots=True)
class SlingshotConfig:
    scales: tuple[float, ...] = (
        0.70,
        0.80,
        0.90,
        1.00,
        1.10,
        1.20,
        1.30,
    )
    min_score: float = 0.75
    anchor_x: float = 0.5
    anchor_y: float = -0.15
    search_roi: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.scales or any(
            not isfinite(scale) or scale <= 0 for scale in self.scales
        ):
            raise ValueError("Scales must be finite and positive")

        if not 0 < self.min_score <= 1:
            raise ValueError("Invalid matching threshold")

        if not (isfinite(self.anchor_x) and isfinite(self.anchor_y)):
            raise ValueError("Anchor coordinates must be finite")

        if self.search_roi is not None:
            x0, y0, x1, y1 = self.search_roi

            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("Invalid normalized search ROI")


@dataclass(frozen=True, slots=True)
class SlingshotDetection:
    bbox: tuple[int, int, int, int]
    anchor: tuple[float, float]
    score: float
    scale: float
    method: str = "grayscale"


@dataclass(frozen=True, slots=True)
class ScaledTemplate:
    scale: float
    image: np.ndarray


class SlingshotDetector:
    def __init__(
        self,
        template: np.ndarray,
        config: SlingshotConfig | None = None,
    ) -> None:
        validate_image(template)

        self.config = config if config is not None else SlingshotConfig()

        template = grayscale(template)

        if np.std(template) < 1e-6:
            raise ValueError("Template cannot be constant")

        height, width = template.shape

        templates = []
        dimensions = set()

        for scale in self.config.scales:
            size = (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            )

            if size in dimensions:
                continue

            dimensions.add(size)

            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

            resized = cv2.resize(
                template,
                size,
                interpolation=interpolation,
            )

            if np.std(resized) < 1e-6:
                continue

            templates.append(
                ScaledTemplate(
                    scale=scale,
                    image=resized,
                )
            )

        if not templates:
            raise ValueError("No valid scaled templates")

        self.templates = tuple(templates)

    def detect(
        self,
        image: np.ndarray,
    ) -> SlingshotDetection | None:
        image = grayscale(image)

        height, width = image.shape

        offset_x = 0
        offset_y = 0

        if self.config.search_roi is not None:
            x0, y0, x1, y1 = self.config.search_roi

            offset_x = int(x0 * width)
            offset_y = int(y0 * height)

            image = image[
                offset_y : round(y1 * height),
                offset_x : round(x1 * width),
            ]

        best = None

        for template in self.templates:
            th, tw = template.image.shape

            if th > image.shape[0] or tw > image.shape[1]:
                continue

            response = cv2.matchTemplate(
                image,
                template.image,
                cv2.TM_CCOEFF_NORMED,
            )

            _, score, _, location = cv2.minMaxLoc(response)

            if not isfinite(score) or score < self.config.min_score:
                continue

            if best is not None and score <= best.score:
                continue

            x = location[0] + offset_x
            y = location[1] + offset_y

            anchor = (
                x + tw * self.config.anchor_x,
                y + th * self.config.anchor_y,
            )

            if not (0 <= anchor[0] < width and 0 <= anchor[1] < height):
                continue

            best = SlingshotDetection(
                bbox=(x, y, tw, th),
                anchor=anchor,
                score=float(score),
                scale=template.scale,
            )

        return best


def find_loaded_bird(
    slingshot: SlingshotDetection,
    birds: tuple[Detection, ...],
    max_distance: float | None = None,
) -> Detection | None:
    if max_distance is None:
        max_distance = slingshot.bbox[2] * 0.8

    if not isfinite(max_distance) or max_distance <= 0:
        raise ValueError("Invalid association distance")

    ax, ay = slingshot.anchor

    nearest = None
    nearest_distance = max_distance

    for bird in birds:
        bx, by = bird.center

        distance = hypot(bx - ax, by - ay)

        if distance <= nearest_distance:
            nearest = bird
            nearest_distance = distance

    return nearest
