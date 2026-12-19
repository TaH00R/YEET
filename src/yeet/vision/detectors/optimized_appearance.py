from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from yeet.vision.detectors.sprite_appearance import (
    AppearanceConfig,
    AppearanceResult,
    SpriteAppearanceClassifier,
)
from yeet.vision.sprite_registry import SpriteRegistry

HUE_BINS = 18
SATURATION_BINS = 4
VALUE_BINS = 4

HISTOGRAM_SIZE = HUE_BINS * SATURATION_BINS + VALUE_BINS


@dataclass(frozen=True, slots=True)
class ShortlistConfig:
    species_limit: int = 4
    templates_per_species: int = 2
    aspect_weight: float = 0.08
    crop_fractions: tuple[float, ...] = (
        0.6,
        0.8,
        1.0,
    )

    def __post_init__(self):
        if self.species_limit <= 0:
            raise ValueError("Invalid species limit")

        if self.templates_per_species <= 0:
            raise ValueError("Invalid template limit")

        if not isfinite(self.aspect_weight) or self.aspect_weight < 0:
            raise ValueError("Invalid aspect weight")

        if not self.crop_fractions or any(
            not isfinite(fraction) or not 0 < fraction <= 1
            for fraction in self.crop_fractions
        ):
            raise ValueError("Invalid crop fractions")


@dataclass(frozen=True, slots=True)
class TemplateCandidate:
    index: int
    species: str
    sprite_name: str
    distance: float


@dataclass(frozen=True, slots=True)
class ShortlistResult:
    candidates: tuple[TemplateCandidate, ...]
    total_templates: int

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(candidate.index for candidate in self.candidates)

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(candidate.species for candidate in self.candidates))

    @property
    def count(self) -> int:
        return len(self.candidates)

    @property
    def reduction(self) -> float:
        if not self.total_templates:
            return 0.0

        return 1.0 - self.count / self.total_templates


@dataclass(frozen=True, slots=True)
class OptimizedAppearanceResult:
    appearance: AppearanceResult
    shortlist: ShortlistResult

    @property
    def species(self) -> str:
        return self.appearance.species

    @property
    def accepted(self) -> bool:
        return self.appearance.accepted

    @property
    def comparisons(self) -> int:
        return self.appearance.comparisons


def normalized_histogram(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    chromatic = cv2.inRange(
        hsv,
        (0, 45, 45),
        (179, 255, 255),
    )

    if mask is not None:
        chromatic = cv2.bitwise_and(
            chromatic,
            mask,
        )

    chromatic_hist = cv2.calcHist(
        [hsv],
        [0, 1],
        chromatic,
        [HUE_BINS, SATURATION_BINS],
        [0, 180, 0, 256],
    ).reshape(-1)

    achromatic = cv2.bitwise_not(chromatic)

    if mask is not None:
        achromatic = cv2.bitwise_and(
            achromatic,
            mask,
        )

    achromatic_hist = cv2.calcHist(
        [hsv],
        [2],
        achromatic,
        [VALUE_BINS],
        [0, 256],
    ).reshape(-1)

    histogram = np.concatenate((chromatic_hist, achromatic_hist)).astype(np.float32)

    total = float(histogram.sum())

    if total > 0:
        histogram /= total

    return np.sqrt(histogram)


def validate_candidate(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise ValueError("Expected nonempty uint8 BGR image")

    x, y, w, h = bbox
    height, width = image.shape[:2]

    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError("Invalid candidate bounds")


class OptimizedAppearanceClassifier:
    def __init__(
        self,
        registry: SpriteRegistry,
        appearance_config: AppearanceConfig | None = None,
        shortlist_config: ShortlistConfig | None = None,
    ):
        self.reference = SpriteAppearanceClassifier(
            registry,
            appearance_config,
        )

        self.config = shortlist_config or ShortlistConfig()

        self.templates = self.reference.templates

        self._descriptors = np.stack(
            [
                normalized_histogram(
                    sprite.image,
                    sprite.mask,
                )
                for sprite in self.templates
            ]
        )

        self._aspects = np.asarray(
            [np.log(sprite.width / sprite.height) for sprite in self.templates],
            dtype=np.float32,
        )

        self._descriptors.setflags(write=False)
        self._aspects.setflags(write=False)

    @property
    def descriptor_memory_bytes(self) -> int:
        return self._descriptors.nbytes + self._aspects.nbytes

    def _candidate_descriptors(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> np.ndarray:
        x, y, w, h = bbox

        descriptors = []

        for fraction in self.config.crop_fractions:
            cw = max(1, round(w * fraction))
            ch = max(1, round(h * fraction))

            cx = x + (w - cw) // 2
            cy = y + (h - ch) // 2

            crop = image[
                cy : cy + ch,
                cx : cx + cw,
            ]

            descriptors.append(normalized_histogram(crop))

        return np.stack(descriptors)

    def shortlist(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        species: tuple[str, ...] | None = None,
    ) -> ShortlistResult:
        validate_candidate(image, bbox)

        descriptors = self._candidate_descriptors(
            image,
            bbox,
        )

        similarities = descriptors @ self._descriptors.T

        similarities = np.clip(
            similarities,
            0.0,
            1.0,
        )

        distances = 1.0 - similarities.max(axis=0)

        _, _, w, h = bbox

        aspect = np.log(w / h)

        distances += self.config.aspect_weight * np.abs(self._aspects - aspect)

        allowed = None if species is None else frozenset(species)

        grouped: dict[
            str,
            list[TemplateCandidate],
        ] = {}

        for index, sprite in enumerate(self.templates):
            if allowed is not None and sprite.species not in allowed:
                continue

            candidate = TemplateCandidate(
                index=index,
                species=sprite.species,
                sprite_name=sprite.name,
                distance=float(distances[index]),
            )

            grouped.setdefault(
                sprite.species,
                [],
            ).append(candidate)

        for candidates in grouped.values():
            candidates.sort(
                key=lambda candidate: (
                    candidate.distance,
                    candidate.index,
                )
            )

        ranked_species = sorted(
            grouped,
            key=lambda kind: (
                grouped[kind][0].distance,
                kind,
            ),
        )

        selected = []

        for kind in ranked_species[: self.config.species_limit]:
            selected.extend(grouped[kind][: self.config.templates_per_species])

        selected.sort(
            key=lambda candidate: (
                candidate.distance,
                candidate.index,
            )
        )

        return ShortlistResult(
            candidates=tuple(selected),
            total_templates=sum(len(candidates) for candidates in grouped.values()),
        )

    def classify(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        species: tuple[str, ...] | None = None,
    ) -> OptimizedAppearanceResult:
        shortlist = self.shortlist(
            image,
            bbox,
            species,
        )

        appearance = self.reference.classify(
            image,
            bbox,
            species,
            template_indices=shortlist.indices,
        )

        return OptimizedAppearanceResult(
            appearance=appearance,
            shortlist=shortlist,
        )

    def cache_info(self):
        return self.reference.cache_info()

    def clear_cache(self) -> None:
        self.reference.clear_cache()
