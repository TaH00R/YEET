from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import cv2
import numpy as np

from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
    ShortlistConfig,
    validate_candidate,
)
from yeet.vision.detectors.sprite_appearance import (
    AppearanceMatch,
    AppearanceResult,
)
from yeet.vision.sprite_registry import SpriteRegistry


@dataclass(frozen=True, slots=True)
class FastAppearanceConfig:
    coarse_extent: int = 48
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
    strong_score: float = 0.92
    strong_margin: float = 0.06
    initial_species: int = 2
    initial_templates: int = 2
    expanded_species: int = 4
    expanded_templates: int = 3
    finalists_per_species: int = 2
    fine_radius: int = 3
    scale_quantum: int = 2
    min_extent: int = 6
    max_extent: int = 256
    cache_size: int = 2048
    min_overlap: float = 0.50

    def __post_init__(self):
        if self.coarse_extent < 8:
            raise ValueError("Invalid coarse extent")

        if not self.scales or any(
            not isfinite(value) or value <= 0 for value in self.scales
        ):
            raise ValueError("Invalid scales")

        if not isfinite(self.padding) or self.padding < 0:
            raise ValueError("Invalid padding")

        for value in (
            self.min_score,
            self.min_margin,
            self.strong_score,
            self.strong_margin,
            self.min_overlap,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid threshold")

        if self.strong_score < self.min_score:
            raise ValueError("Invalid strong score")

        if self.strong_margin < self.min_margin:
            raise ValueError("Invalid strong margin")

        if (
            min(
                self.initial_species,
                self.initial_templates,
                self.expanded_species,
                self.expanded_templates,
                self.finalists_per_species,
                self.scale_quantum,
                self.cache_size,
            )
            <= 0
        ):
            raise ValueError("Invalid search budget")

        if self.expanded_species < self.initial_species:
            raise ValueError("Invalid expanded species budget")

        if self.expanded_templates < self.initial_templates:
            raise ValueError("Invalid expanded template budget")

        if self.fine_radius < 0:
            raise ValueError("Invalid fine radius")

        if self.min_extent < 2:
            raise ValueError("Invalid minimum extent")

        if self.max_extent < self.min_extent:
            raise ValueError("Invalid maximum extent")


@dataclass(frozen=True, slots=True)
class CoarseHypothesis:
    index: int
    species: str
    bbox: tuple[int, int, int, int]
    score: float


@dataclass(frozen=True, slots=True)
class FastAppearanceResult:
    appearance: AppearanceResult
    shortlisted_species: tuple[str, ...]
    coarse_comparisons: int
    fine_comparisons: int
    expanded: bool

    @property
    def species(self) -> str:
        return self.appearance.species

    @property
    def accepted(self) -> bool:
        return self.appearance.accepted

    @property
    def comparisons(self) -> int:
        return self.coarse_comparisons + self.fine_comparisons


def quantize_extent(
    value: float,
    quantum: int,
) -> int:
    return max(
        quantum,
        round(value / quantum) * quantum,
    )


def overlap_bounds(
    candidate_start: int,
    candidate_extent: int,
    template_extent: int,
    search_extent: int,
    required_overlap: int,
) -> tuple[int, int]:
    if required_overlap > min(
        candidate_extent,
        template_extent,
    ):
        return 0, 0

    lower = max(
        0,
        candidate_start + required_overlap - template_extent,
    )

    upper = min(
        search_extent - template_extent,
        candidate_start + candidate_extent - required_overlap,
    )

    return lower, upper + 1


def best_masked_match(
    image: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray,
    candidate: tuple[int, int, int, int],
    min_overlap: float,
) -> tuple[float, tuple[int, int]] | None:
    ih, iw = image.shape[:2]
    th, tw = template.shape[:2]

    if th > ih or tw > iw:
        return None

    active = int(cv2.countNonZero(mask))

    if active < 8:
        return None

    x, y, w, h = candidate

    required = min_overlap * min(
        w * h,
        tw * th,
    )

    required_x = int(np.ceil(required / min(h, th)))

    required_y = int(np.ceil(required / min(w, tw)))

    lx, ux = overlap_bounds(
        x,
        w,
        tw,
        iw,
        required_x,
    )

    ly, uy = overlap_bounds(
        y,
        h,
        th,
        ih,
        required_y,
    )

    if lx >= ux or ly >= uy:
        return None

    search = image[
        ly : uy + th - 1,
        lx : ux + tw - 1,
    ]

    response = cv2.matchTemplate(
        search,
        template,
        cv2.TM_SQDIFF,
        mask=mask,
    )

    xs = np.arange(lx, ux)
    ys = np.arange(ly, uy)

    overlap_x = np.maximum(
        0,
        np.minimum(xs + tw, x + w) - np.maximum(xs, x),
    )

    overlap_y = np.maximum(
        0,
        np.minimum(ys + th, y + h) - np.maximum(ys, y),
    )

    for row, vertical in enumerate(overlap_y):
        response[row, overlap_x * vertical < required] = np.inf

    response[~np.isfinite(response)] = np.inf

    minimum, _, location, _ = cv2.minMaxLoc(response)

    if not isfinite(minimum):
        return None

    error = max(
        0.0,
        minimum / (active * 3 * 255**2),
    )

    score = float(
        np.clip(
            1.0 - np.sqrt(error),
            0.0,
            1.0,
        )
    )

    return score, (
        lx + location[0],
        ly + location[1],
    )


class FastAppearanceClassifier:
    def __init__(
        self,
        registry: SpriteRegistry,
        config: FastAppearanceConfig | None = None,
    ):
        self.config = config or FastAppearanceConfig()

        self.ranker = OptimizedAppearanceClassifier(
            registry,
            shortlist_config=ShortlistConfig(
                species_limit=self.config.expanded_species,
                templates_per_species=self.config.expanded_templates,
            ),
        )

        self.templates = self.ranker.templates

        self._resize = lru_cache(maxsize=self.config.cache_size)(self._resize_template)

    def _resize_template(
        self,
        index: int,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        sprite = self.templates[index]

        alpha = sprite.mask.astype(np.float32) / 255.0

        premultiplied = sprite.image.astype(np.float32) * alpha[:, :, None]

        interpolation = (
            cv2.INTER_AREA
            if width <= sprite.width and height <= sprite.height
            else cv2.INTER_LINEAR
        )

        resized_alpha = cv2.resize(
            alpha,
            (width, height),
            interpolation=interpolation,
        )

        resized_image = cv2.resize(
            premultiplied,
            (width, height),
            interpolation=interpolation,
        )

        denominator = np.maximum(
            resized_alpha,
            1e-6,
        )

        image = np.clip(
            resized_image / denominator[:, :, None],
            0,
            255,
        ).astype(np.uint8)

        mask = (resized_alpha >= 0.5).astype(np.uint8) * 255

        image.setflags(write=False)
        mask.setflags(write=False)

        return image, mask

    def cache_info(self):
        return self._resize.cache_info()

    def clear_cache(self) -> None:
        self._resize.cache_clear()

    def _coarse_search(
        self,
        region,
        candidate,
        indices,
        factor,
    ):
        rh, rw = region.shape[:2]

        cw = max(1, round(rw * factor))
        ch = max(1, round(rh * factor))

        coarse = cv2.resize(
            region,
            (cw, ch),
            interpolation=cv2.INTER_AREA,
        )

        sx = cw / rw
        sy = ch / rh

        x, y, w, h = candidate

        coarse_candidate = (
            round(x * sx),
            round(y * sy),
            max(1, round(w * sx)),
            max(1, round(h * sy)),
        )

        grouped = {}
        comparisons = 0

        for index in indices:
            sprite = self.templates[index]

            base = max(
                w / sprite.width,
                h / sprite.height,
            )

            seen = set()

            for multiplier in self.config.scales:
                scale = base * multiplier

                extent = quantize_extent(
                    max(
                        sprite.width,
                        sprite.height,
                    )
                    * scale,
                    self.config.scale_quantum,
                )

                ratio = extent / max(
                    sprite.width,
                    sprite.height,
                )

                tw = max(
                    1,
                    round(sprite.width * ratio),
                )

                th = max(
                    1,
                    round(sprite.height * ratio),
                )

                if (
                    min(tw, th) < self.config.min_extent
                    or max(tw, th) > self.config.max_extent
                    or tw > rw
                    or th > rh
                ):
                    continue

                if (tw, th) in seen:
                    continue

                seen.add((tw, th))

                ctw = max(1, round(tw * sx))
                cth = max(1, round(th * sy))

                template, mask = self._resize(
                    index,
                    ctw,
                    cth,
                )

                comparisons += 1

                match = best_masked_match(
                    coarse,
                    template,
                    mask,
                    coarse_candidate,
                    self.config.min_overlap,
                )

                if match is None:
                    continue

                score, (mx, my) = match

                hypothesis = CoarseHypothesis(
                    index=index,
                    species=sprite.species,
                    bbox=(
                        round(mx / sx),
                        round(my / sy),
                        tw,
                        th,
                    ),
                    score=score,
                )

                grouped.setdefault(
                    sprite.species,
                    [],
                ).append(hypothesis)

        finalists = []

        for hypotheses in grouped.values():
            hypotheses.sort(
                key=lambda item: (
                    -item.score,
                    item.index,
                    item.bbox,
                )
            )

            finalists.extend(hypotheses[: self.config.finalists_per_species])

        return finalists, comparisons

    def _fine_search(
        self,
        region,
        candidate,
        hypotheses,
        origin,
        factor,
    ):
        rh, rw = region.shape[:2]

        radius = max(
            self.config.fine_radius,
            int(np.ceil(1.0 / factor)),
        )

        matches = {}
        comparisons = 0

        for hypothesis in hypotheses:
            x, y, w, h = hypothesis.bbox

            x0 = max(0, x - radius)
            y0 = max(0, y - radius)

            x1 = min(rw, x + w + radius)
            y1 = min(rh, y + h + radius)

            search = region[
                y0:y1,
                x0:x1,
            ]

            template, mask = self._resize(
                hypothesis.index,
                w,
                h,
            )

            cx, cy, cw, ch = candidate

            local_candidate = (
                cx - x0,
                cy - y0,
                cw,
                ch,
            )

            comparisons += 1

            match = best_masked_match(
                search,
                template,
                mask,
                local_candidate,
                self.config.min_overlap,
            )

            if match is None:
                continue

            score, (mx, my) = match

            sprite = self.templates[hypothesis.index]

            result = AppearanceMatch(
                species=sprite.species,
                sprite_name=sprite.name,
                bbox=(
                    origin[0] + x0 + mx,
                    origin[1] + y0 + my,
                    w,
                    h,
                ),
                score=score,
            )

            previous = matches.get(result.species)

            if previous is None or result.score > previous.score:
                matches[result.species] = result

        return matches, comparisons

    def _result(
        self,
        matches,
        comparisons,
    ) -> AppearanceResult:
        ranked = tuple(
            sorted(
                matches.values(),
                key=lambda item: (
                    -item.score,
                    item.species,
                    item.sprite_name,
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

        margin = best.score - ranked[1].score if len(ranked) > 1 else 0.0

        return AppearanceResult(
            best=best,
            alternatives=ranked[1:],
            accepted=(
                best.score >= self.config.min_score and margin >= self.config.min_margin
            ),
            margin=margin,
            comparisons=comparisons,
        )

    def classify(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        species: tuple[str, ...] | None = None,
    ) -> FastAppearanceResult:
        validate_candidate(image, bbox)

        shortlist = self.ranker.shortlist(
            image,
            bbox,
            species,
        )

        x, y, w, h = bbox

        fh, fw = image.shape[:2]

        padding = round(max(w, h) * self.config.padding)

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)

        x1 = min(fw, x + w + padding)
        y1 = min(fh, y + h + padding)

        region = image[y0:y1, x0:x1]

        candidate = (
            x - x0,
            y - y0,
            w,
            h,
        )

        factor = min(
            1.0,
            self.config.coarse_extent / max(region.shape[:2]),
        )

        initial_species = set(shortlist.species[: self.config.initial_species])

        counts = {}
        initial = []

        for item in shortlist.candidates:
            if item.species not in initial_species:
                continue

            count = counts.get(
                item.species,
                0,
            )

            if count >= self.config.initial_templates:
                continue

            initial.append(item.index)
            counts[item.species] = count + 1

        hypotheses, coarse_count = self._coarse_search(
            region,
            candidate,
            initial,
            factor,
        )

        matches, fine_count = self._fine_search(
            region,
            candidate,
            hypotheses,
            (x0, y0),
            factor,
        )

        appearance = self._result(
            matches,
            coarse_count + fine_count,
        )

        strong = (
            appearance.accepted
            and appearance.best is not None
            and appearance.best.score >= self.config.strong_score
            and appearance.margin >= self.config.strong_margin
        )

        processed = set(initial)

        remaining = [index for index in shortlist.indices if index not in processed]

        expanded = bool(not strong and remaining)

        if expanded:
            hypotheses, extra_coarse = self._coarse_search(
                region,
                candidate,
                remaining,
                factor,
            )

            additional, extra_fine = self._fine_search(
                region,
                candidate,
                hypotheses,
                (x0, y0),
                factor,
            )

            coarse_count += extra_coarse
            fine_count += extra_fine

            for kind, match in additional.items():
                previous = matches.get(kind)

                if previous is None or match.score > previous.score:
                    matches[kind] = match

            appearance = self._result(
                matches,
                coarse_count + fine_count,
            )

        return FastAppearanceResult(
            appearance=appearance,
            shortlisted_species=shortlist.species,
            coarse_comparisons=coarse_count,
            fine_comparisons=fine_count,
            expanded=expanded,
        )
