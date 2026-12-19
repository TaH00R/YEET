from dataclasses import dataclass
from math import isfinite, sqrt

import cv2
import numpy as np

from yeet.vision.components import Component
from yeet.vision.detectors.base import Detection
from yeet.vision.detectors.pig_templates import box_iou
from yeet.vision.features import ShapeFeatures
from yeet.vision.sprite_registry import (
    SpriteRegistry,
    SpriteState,
)


@dataclass(frozen=True, slots=True)
class SpritePigConfig:
    search_scale: float = 0.5
    sizes: tuple[int, ...] = (
        16,
        20,
        24,
        28,
        36,
        44,
        56,
        72,
        96,
    )
    min_score: float = 0.80
    min_green_fraction: float = 0.25
    overlap_threshold: float = 0.30
    peaks_per_template: int = 4
    max_candidates: int = 32

    def __post_init__(self):
        for value in (
            self.search_scale,
            self.min_score,
            self.min_green_fraction,
            self.overlap_threshold,
        ):
            if not isfinite(value) or not 0 < value <= 1:
                raise ValueError("Invalid sprite pig threshold")

        if not self.sizes or any(size < 8 for size in self.sizes):
            raise ValueError("Invalid sprite sizes")

        if self.peaks_per_template <= 0:
            raise ValueError("Invalid peak budget")

        if self.max_candidates <= 0:
            raise ValueError("Invalid candidate budget")


@dataclass(frozen=True, slots=True)
class PigSearchTemplate:
    name: str
    image: np.ndarray
    mask: np.ndarray
    width: int
    height: int
    active_pixels: int


@dataclass(frozen=True, slots=True)
class PigSpriteMatch:
    bbox: tuple[int, int, int, int]
    score: float
    sprite_name: str
    green_fraction: float


@dataclass(frozen=True, slots=True)
class PigSearchResult:
    matches: tuple[PigSpriteMatch, ...]
    templates_searched: int
    peaks_examined: int

    @property
    def count(self) -> int:
        return len(self.matches)


def suppress_pig_matches(
    matches: tuple[PigSpriteMatch, ...],
    threshold: float,
    limit: int,
) -> tuple[PigSpriteMatch, ...]:
    accepted = []

    ordered = sorted(
        matches,
        key=lambda match: (
            -match.score,
            -match.green_fraction,
            match.bbox,
            match.sprite_name,
        ),
    )

    for match in ordered:
        if any(box_iou(match.bbox, other.bbox) >= threshold for other in accepted):
            continue

        accepted.append(match)

        if len(accepted) >= limit:
            break

    return tuple(
        sorted(
            accepted,
            key=lambda match: match.bbox,
        )
    )


def match_to_detection(
    match: PigSpriteMatch,
) -> Detection:
    x, y, w, h = match.bbox

    area = max(
        1,
        round(w * h * 0.70),
    )

    component = Component(
        label=1,
        x=x,
        y=y,
        width=w,
        height=h,
        area=area,
        center_x=x + w / 2,
        center_y=y + h / 2,
    )

    features = ShapeFeatures(
        component=component,
        contour_area=float(area),
        perimeter=float(2 * (w + h)),
        circularity=0.75,
        hull_area=float(area),
        solidity=1.0,
    )

    return Detection(
        kind="pig",
        features=features,
        score=match.score,
    )


class SpritePigDetector:
    def __init__(
        self,
        registry: SpriteRegistry,
        config: SpritePigConfig | None = None,
    ):
        self.config = config or SpritePigConfig()

        sprites = registry.get(
            "pig",
            states=(
                SpriteState.IDLE,
                SpriteState.BLINK,
                SpriteState.SPECIAL,
            ),
        )

        templates = []

        for sprite in sprites:
            for size in self.config.sizes:
                ratio = size / max(
                    sprite.width,
                    sprite.height,
                )

                width = max(
                    8,
                    round(sprite.width * ratio),
                )

                height = max(
                    8,
                    round(sprite.height * ratio),
                )

                search_width = max(
                    4,
                    round(width * self.config.search_scale),
                )

                search_height = max(
                    4,
                    round(height * self.config.search_scale),
                )

                image = cv2.resize(
                    sprite.image,
                    (search_width, search_height),
                    interpolation=cv2.INTER_AREA,
                )

                mask = cv2.resize(
                    sprite.mask,
                    (search_width, search_height),
                    interpolation=cv2.INTER_NEAREST,
                )

                mask = (mask > 0).astype(np.uint8) * 255

                active = int(np.count_nonzero(mask))

                if active < 12:
                    continue

                templates.append(
                    PigSearchTemplate(
                        name=sprite.name,
                        image=image,
                        mask=mask,
                        width=width,
                        height=height,
                        active_pixels=active,
                    )
                )

        if not templates:
            raise ValueError("No valid pig sprite templates")

        self.templates = tuple(templates)

        self.last_result = PigSearchResult(
            matches=(),
            templates_searched=0,
            peaks_examined=0,
        )

    def search(
        self,
        hsv: np.ndarray,
    ) -> PigSearchResult:
        if hsv.ndim != 3 or hsv.shape[2] != 3 or hsv.dtype != np.uint8:
            raise ValueError("Expected uint8 HSV image")

        config = self.config

        height, width = hsv.shape[:2]

        search_width = max(
            1,
            round(width * config.search_scale),
        )

        search_height = max(
            1,
            round(height * config.search_scale),
        )

        scale_x = search_width / width
        scale_y = search_height / height

        image = cv2.cvtColor(
            hsv,
            cv2.COLOR_HSV2BGR,
        )

        reduced = cv2.resize(
            image,
            (search_width, search_height),
            interpolation=cv2.INTER_AREA,
        )

        reduced_hsv = cv2.cvtColor(
            reduced,
            cv2.COLOR_BGR2HSV,
        )

        green = cv2.inRange(
            reduced_hsv,
            (30, 45, 45),
            (90, 255, 255),
        )

        points = cv2.findNonZero(green)

        if points is None:
            return PigSearchResult(
                matches=(),
                templates_searched=0,
                peaks_examined=0,
            )

        gx, gy, gw, gh = cv2.boundingRect(points)

        padding = max(max(template.image.shape[:2]) for template in self.templates)

        x0 = max(0, gx - padding)
        y0 = max(0, gy - padding)

        x1 = min(
            search_width,
            gx + gw + padding,
        )

        y1 = min(
            search_height,
            gy + gh + padding,
        )

        region = reduced[y0:y1, x0:x1]
        green_region = green[y0:y1, x0:x1]

        region_height, region_width = region.shape[:2]

        matches = []
        searched = 0
        examined = 0

        for template in self.templates:
            th, tw = template.image.shape[:2]

            if th > region_height or tw > region_width:
                continue

            searched += 1

            response = cv2.matchTemplate(
                region,
                template.image,
                cv2.TM_SQDIFF,
                mask=template.mask,
            )

            response = np.maximum(response, 0)

            response[~np.isfinite(response)] = np.inf

            denominator = template.active_pixels * 3 * 255.0**2

            active = template.mask > 0

            for _ in range(config.peaks_per_template):
                error, _, location, _ = cv2.minMaxLoc(response)

                if not isfinite(error):
                    break

                score = 1.0 - sqrt(error / denominator)

                if score < config.min_score:
                    break

                examined += 1

                x, y = location

                patch = green_region[
                    y : y + th,
                    x : x + tw,
                ]

                green_fraction = float(
                    np.count_nonzero(patch[active]) / template.active_pixels
                )

                if green_fraction >= config.min_green_fraction:
                    bx = round((x + x0) / scale_x)
                    by = round((y + y0) / scale_y)

                    bw = min(
                        template.width,
                        width - bx,
                    )

                    bh = min(
                        template.height,
                        height - by,
                    )

                    if bw > 0 and bh > 0:
                        matches.append(
                            PigSpriteMatch(
                                bbox=(bx, by, bw, bh),
                                score=min(1.0, score),
                                sprite_name=template.name,
                                green_fraction=green_fraction,
                            )
                        )

                rx = max(1, tw // 2)
                ry = max(1, th // 2)

                response[
                    max(0, y - ry) : y + ry + 1,
                    max(0, x - rx) : x + rx + 1,
                ] = np.inf

        return PigSearchResult(
            matches=suppress_pig_matches(
                tuple(matches),
                config.overlap_threshold,
                config.max_candidates,
            ),
            templates_searched=searched,
            peaks_examined=examined,
        )

    def detect_hsv(
        self,
        hsv: np.ndarray,
    ) -> tuple[Detection, ...]:
        self.last_result = self.search(hsv)

        return tuple(match_to_detection(match) for match in self.last_result.matches)

    def detect_regions(
        self,
        hsv: np.ndarray,
        regions: tuple[tuple[int, int, int, int], ...],
    ) -> tuple[Detection, ...]:
        height, width = hsv.shape[:2]

        matches = []
        templates_searched = 0
        peaks_examined = 0

        for x, y, w, h in regions:
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(width, x + w)
            y1 = min(height, y + h)

            if x1 <= x0 or y1 <= y0:
                continue

            region = hsv[y0:y1, x0:x1]

            result = self.search(region)

            templates_searched += result.templates_searched
            peaks_examined += result.peaks_examined

            for match in result.matches:
                mx, my, mw, mh = match.bbox

                matches.append(
                    PigSpriteMatch(
                        bbox=(
                            mx + x0,
                            my + y0,
                            mw,
                            mh,
                        ),
                        score=match.score,
                        sprite_name=match.sprite_name,
                        green_fraction=match.green_fraction,
                    )
                )

        self.last_result = PigSearchResult(
            matches=suppress_pig_matches(
                tuple(matches),
                self.config.overlap_threshold,
                self.config.max_candidates,
            ),
            templates_searched=templates_searched,
            peaks_examined=peaks_examined,
        )

        return tuple(match_to_detection(match) for match in self.last_result.matches)
