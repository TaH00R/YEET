from dataclasses import dataclass
from math import isfinite, sqrt

import cv2
import numpy as np

from yeet.vision.components import Component
from yeet.vision.detectors.base import Detection
from yeet.vision.detectors.pig_templates import box_iou
from yeet.vision.detectors.sprite_search_bands import (
    SearchWindow,
    clip_tiles,
    group_windows,
)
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
    response_evaluations: int = 0
    response_cells: int = 0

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
        *,
        min_extent: int | None = None,
    ) -> PigSearchResult:
        if hsv.ndim != 3 or hsv.shape[2] != 3 or hsv.dtype != np.uint8:
            raise ValueError("Expected uint8 HSV image")

        config = self.config
        templates = self._select_templates(min_extent)
        if not templates:
            return PigSearchResult((), 0, 0)

        height, width = hsv.shape[:2]
        if not height or not width:
            return PigSearchResult((), 0, 0)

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

        padding = max(max(template.image.shape[:2]) for template in templates)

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
        cells = 0

        for template in templates:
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

            cells += response.size
            found, peaks = self._extract_peaks(
                template,
                response,
                green_region,
                origin=(x0, y0),
                scale=(scale_x, scale_y),
                limits=(width, height),
            )
            matches.extend(found)
            examined += peaks

        return PigSearchResult(
            matches=suppress_pig_matches(
                tuple(matches),
                config.overlap_threshold,
                config.max_candidates,
            ),
            templates_searched=searched,
            peaks_examined=examined,
            response_evaluations=searched,
            response_cells=cells,
        )

    def _select_templates(
        self,
        min_extent: int | None,
    ) -> tuple[PigSearchTemplate, ...]:
        if min_extent is None:
            return self.templates
        if not isfinite(min_extent) or min_extent <= 0:
            raise ValueError("Invalid minimum sprite extent")
        return tuple(
            template
            for template in self.templates
            if max(template.width, template.height) >= min_extent
        )

    def _extract_peaks(
        self,
        template: PigSearchTemplate,
        response: np.ndarray,
        green: np.ndarray,
        *,
        origin: tuple[int, int],
        scale: tuple[float, float],
        limits: tuple[int, int],
    ) -> tuple[list[PigSpriteMatch], int]:
        response = np.maximum(response, 0)
        response[~np.isfinite(response)] = np.inf
        denominator = template.active_pixels * 3 * 255.0**2
        active = template.mask > 0
        th, tw = active.shape
        matches = []
        examined = 0
        for _ in range(self.config.peaks_per_template):
            error, _, location, _ = cv2.minMaxLoc(response)
            if not isfinite(error):
                break
            score = 1.0 - sqrt(error / denominator)
            if score < self.config.min_score:
                break

            examined += 1
            x, y = location
            patch = green[y : y + th, x : x + tw]
            fraction = float(np.count_nonzero(patch[active]) / template.active_pixels)
            if fraction >= self.config.min_green_fraction:
                bx = round((x + origin[0]) / scale[0])
                by = round((y + origin[1]) / scale[1])
                bw = min(template.width, limits[0] - bx)
                bh = min(template.height, limits[1] - by)
                if bw > 0 and bh > 0:
                    matches.append(
                        PigSpriteMatch(
                            bbox=(bx, by, bw, bh),
                            score=min(1.0, score),
                            sprite_name=template.name,
                            green_fraction=fraction,
                        )
                    )

            rx = max(1, tw // 2)
            ry = max(1, th // 2)
            response[max(0, y - ry) : y + ry + 1, max(0, x - rx) : x + rx + 1] = np.inf
        return matches, examined

    def detect_hsv(
        self,
        hsv: np.ndarray,
    ) -> tuple[Detection, ...]:
        self.last_result = self.search(hsv)

        return tuple(match_to_detection(match) for match in self.last_result.matches)

    def detect_regions_reference(
        self,
        hsv: np.ndarray,
        regions: tuple[tuple[int, int, int, int], ...],
        *,
        min_extent: int | None = None,
    ) -> tuple[Detection, ...]:
        if hsv.ndim != 3 or hsv.shape[2] != 3 or hsv.dtype != np.uint8:
            raise ValueError("Expected uint8 HSV image")
        self._select_templates(min_extent)
        height, width = hsv.shape[:2]

        matches = []
        templates_searched = 0
        peaks_examined = 0
        cells = 0

        for x, y, w, h in regions:
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(width, x + w)
            y1 = min(height, y + h)

            if x1 <= x0 or y1 <= y0:
                continue

            region = hsv[y0:y1, x0:x1]

            result = (
                self.search(region)
                if min_extent is None
                else self.search(region, min_extent=min_extent)
            )

            cells += result.response_cells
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
            response_evaluations=templates_searched,
            response_cells=cells,
        )

        return tuple(match_to_detection(match) for match in self.last_result.matches)

    def detect_regions(
        self,
        hsv: np.ndarray,
        regions: tuple[tuple[int, int, int, int], ...],
        *,
        min_extent: int | None = None,
    ) -> tuple[Detection, ...]:
        if min_extent is None:
            return self.detect_regions_reference(hsv, regions)
        return self.detect_regions_shared(hsv, regions, min_extent=min_extent)

    def detect_regions_shared(
        self,
        hsv: np.ndarray,
        regions: tuple[tuple[int, int, int, int], ...],
        *,
        min_extent: int | None = None,
    ) -> tuple[Detection, ...]:
        if hsv.ndim != 3 or hsv.shape[2] != 3 or hsv.dtype != np.uint8:
            raise ValueError("Expected uint8 HSV image")

        height, width = hsv.shape[:2]
        tiles = clip_tiles(regions, width, height)
        templates = self._select_templates(min_extent)
        if not tiles or not templates:
            self.last_result = PigSearchResult((), 0, 0)
            return ()

        if (
            self.config.search_scale != 0.5
            or width % 2
            or height % 2
            or any(value % 2 for tile in tiles for value in tile)
        ):
            return self.detect_regions_reference(hsv, regions, min_extent=min_extent)

        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        reduced = cv2.resize(
            image,
            (width // 2, height // 2),
            interpolation=cv2.INTER_AREA,
        )
        reduced_hsv = cv2.cvtColor(reduced, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(reduced_hsv, (30, 45, 45), (90, 255, 255))

        padding = max(max(template.image.shape[:2]) for template in templates)
        windows = []
        for index, tile in enumerate(tiles):
            x0, y0, x1, y1 = (value // 2 for value in tile)
            points = cv2.findNonZero(green[y0:y1, x0:x1])
            if points is None:
                continue
            gx, gy, gw, gh = cv2.boundingRect(points)
            bounds = (
                max(x0, x0 + gx - padding),
                max(y0, y0 + gy - padding),
                min(x1, x0 + gx + gw + padding),
                min(y1, y0 + gy + gh + padding),
            )
            windows.append(SearchWindow(index, bounds, tile))

        tile_matches: list[list[PigSpriteMatch]] = [[] for _ in tiles]
        searched = 0
        evaluations = 0
        examined = 0
        cells = 0

        for band in group_windows(tuple(windows)):
            bx0, by0, bx1, by1 = band.bounds
            region = reduced[by0:by1, bx0:bx1]

            for template in templates:
                th, tw = template.image.shape[:2]
                fitting = tuple(
                    window
                    for window in band.windows
                    if window.bounds[2] - window.bounds[0] >= tw
                    and window.bounds[3] - window.bounds[1] >= th
                )
                if not fitting:
                    continue

                response = cv2.matchTemplate(
                    region,
                    template.image,
                    cv2.TM_SQDIFF,
                    mask=template.mask,
                )
                evaluations += 1
                cells += response.size
                searched += len(fitting)

                for window in fitting:
                    x0, y0, x1, y1 = window.bounds
                    local = response[
                        y0 - by0 : y1 - by0 - th + 1,
                        x0 - bx0 : x1 - bx0 - tw + 1,
                    ]
                    found, peaks = self._extract_peaks(
                        template,
                        local,
                        green[y0:y1, x0:x1],
                        origin=(x0, y0),
                        scale=(0.5, 0.5),
                        limits=(window.tile[2], window.tile[3]),
                    )
                    tile_matches[window.index].extend(found)
                    examined += peaks

        matches = tuple(
            match
            for candidates in tile_matches
            for match in suppress_pig_matches(
                tuple(candidates),
                self.config.overlap_threshold,
                self.config.max_candidates,
            )
        )
        self.last_result = PigSearchResult(
            matches=suppress_pig_matches(
                matches,
                self.config.overlap_threshold,
                self.config.max_candidates,
            ),
            templates_searched=searched,
            peaks_examined=examined,
            response_evaluations=evaluations,
            response_cells=cells,
        )
        return tuple(match_to_detection(match) for match in self.last_result.matches)
