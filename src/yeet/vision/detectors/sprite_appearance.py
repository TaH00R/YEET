from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import cv2
import numpy as np

from yeet.vision.sprite_registry import (
    SpriteRegistry,
    SpriteState,
)


@dataclass(frozen=True, slots=True)
class AppearanceConfig:
    scales: tuple[float, ...] = (
        0.85,
        1.0,
        1.15,
        1.35,
        1.6,
    )
    padding: float = 0.75
    min_score: float = 0.78
    min_margin: float = 0.025
    min_size: int = 6
    max_size: int = 256
    cache_size: int = 1024
    min_candidate_overlap: float = 0.50

    def __post_init__(self):
        if not self.scales or any(
            not isfinite(scale) or scale <= 0 for scale in self.scales
        ):
            raise ValueError("Invalid appearance scales")

        if not isfinite(self.padding) or self.padding < 0:
            raise ValueError("Invalid padding")

        for value in (
            self.min_score,
            self.min_margin,
            self.min_candidate_overlap,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid appearance threshold")

        if self.min_size < 2:
            raise ValueError("Invalid minimum size")

        if self.max_size < self.min_size:
            raise ValueError("Invalid maximum size")

        if self.cache_size <= 0:
            raise ValueError("Invalid cache size")


@dataclass(frozen=True, slots=True)
class AppearanceMatch:
    species: str
    sprite_name: str
    bbox: tuple[int, int, int, int]
    score: float


@dataclass(frozen=True, slots=True)
class AppearanceResult:
    best: AppearanceMatch | None
    alternatives: tuple[AppearanceMatch, ...]
    accepted: bool
    margin: float
    comparisons: int

    @property
    def species(self) -> str:
        if self.accepted and self.best is not None:
            return self.best.species

        return "unknown"


class SpriteAppearanceClassifier:
    def __init__(
        self,
        registry: SpriteRegistry,
        config: AppearanceConfig | None = None,
    ):
        self.config = config or AppearanceConfig()

        self.templates = tuple(
            sprite
            for sprite in registry.sprites
            if sprite.state
            in (
                SpriteState.IDLE,
                SpriteState.BLINK,
            )
        )

        if not self.templates:
            raise ValueError("No recognition templates")

        self._resize = lru_cache(maxsize=self.config.cache_size)(self._resize_template)

    def _resize_template(
        self,
        index: int,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        sprite = self.templates[index]

        interpolation = cv2.INTER_AREA if width < sprite.width else cv2.INTER_LINEAR

        image = cv2.resize(
            sprite.image,
            (width, height),
            interpolation=interpolation,
        )

        mask = cv2.resize(
            sprite.mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        active = int(np.count_nonzero(mask))

        return image, mask, active

    def cache_info(self):
        return self._resize.cache_info()

    def clear_cache(self) -> None:
        self._resize.cache_clear()

    def classify(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        species: tuple[str, ...] | None = None,
        *,
        template_indices: tuple[int, ...] | None = None,
        physical_scale: float | None = None,
    ) -> AppearanceResult:
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise ValueError("Expected nonempty uint8 BGR image")

        if physical_scale is not None and (
            not isfinite(physical_scale) or physical_scale <= 0
        ):
            raise ValueError("Invalid physical sprite scale")

        frame_height, frame_width = image.shape[:2]

        x, y, w, h = bbox

        if (
            x < 0
            or y < 0
            or w <= 0
            or h <= 0
            or x + w > frame_width
            or y + h > frame_height
        ):
            raise ValueError("Invalid candidate bounds")

        padding = round(max(w, h) * self.config.padding)

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)

        x1 = min(frame_width, x + w + padding)
        y1 = min(frame_height, y + h + padding)

        region = image[y0:y1, x0:x1]

        region_height, region_width = region.shape[:2]

        allowed = None if species is None else frozenset(species)

        matches: dict[str, AppearanceMatch] = {}

        comparisons = 0

        indices = (
            range(len(self.templates)) if template_indices is None else template_indices
        )

        for index in indices:
            sprite = self.templates[index]
            if allowed is not None and sprite.species not in allowed:
                continue

            base_scale = (
                max(
                    w / sprite.width,
                    h / sprite.height,
                )
                if physical_scale is None
                else physical_scale
            )

            factors = (
                self.config.scales
                if physical_scale is None
                else (0.85, 0.925, 1.0, 1.075, 1.15)
            )

            seen_sizes = set()

            for factor in factors:
                scale = base_scale * factor

                tw = round(sprite.width * scale)
                th = round(sprite.height * scale)

                if (
                    min(tw, th) < self.config.min_size
                    or max(tw, th) > self.config.max_size
                    or tw > region_width
                    or th > region_height
                ):
                    continue

                size = (tw, th)

                if size in seen_sizes:
                    continue

                seen_sizes.add(size)

                template, mask, active = self._resize(
                    index,
                    tw,
                    th,
                )

                if active < 16:
                    continue

                response = cv2.matchTemplate(
                    region,
                    template,
                    cv2.TM_SQDIFF,
                    mask=mask,
                )

                comparisons += 1

                response[~np.isfinite(response)] = np.inf

                response_height, response_width = response.shape

                positions_x = np.arange(response_width) + x0
                positions_y = np.arange(response_height) + y0

                overlap_x = np.maximum(
                    0,
                    np.minimum(positions_x + tw, x + w) - np.maximum(positions_x, x),
                )

                overlap_y = np.maximum(
                    0,
                    np.minimum(positions_y + th, y + h) - np.maximum(positions_y, y),
                )

                overlap = overlap_y[:, None] * overlap_x[None, :]

                overlap = overlap / min(w * h, tw * th)

                response[overlap < self.config.min_candidate_overlap] = np.inf

                minimum, _, location, _ = cv2.minMaxLoc(response)

                if not isfinite(minimum):
                    continue

                error = max(
                    0.0,
                    minimum / (active * 3 * 255**2),
                )

                score = float(np.clip(1.0 - np.sqrt(error), 0.0, 1.0))

                mx, my = location

                match = AppearanceMatch(
                    species=sprite.species,
                    sprite_name=sprite.name,
                    bbox=(x0 + mx, y0 + my, tw, th),
                    score=score,
                )

                previous = matches.get(sprite.species)

                if previous is None or score > previous.score:
                    matches[sprite.species] = match

        ranked = tuple(
            sorted(
                matches.values(),
                key=lambda match: (
                    -match.score,
                    match.species,
                    match.sprite_name,
                ),
            )
        )

        if not ranked:
            return AppearanceResult(
                best=None,
                alternatives=(),
                accepted=False,
                margin=0.0,
                comparisons=comparisons,
            )

        best = ranked[0]

        margin = best.score - ranked[1].score if len(ranked) > 1 else best.score

        accepted = (
            best.score >= self.config.min_score and margin >= self.config.min_margin
        )

        return AppearanceResult(
            best=best,
            alternatives=ranked[1:],
            accepted=accepted,
            margin=margin,
            comparisons=comparisons,
        )
