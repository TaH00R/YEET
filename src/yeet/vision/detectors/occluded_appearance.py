from dataclasses import dataclass

import cv2
import numpy as np

from yeet.vision.detectors.sprite_appearance import (
    AppearanceMatch,
    AppearanceResult,
)


@dataclass(frozen=True, slots=True)
class OcclusionConfig:
    min_visibility: float = 0.55
    max_visibility: float = 0.97
    visibility_penalty: float = 0.04

    def __post_init__(self):
        if not 0 < self.min_visibility <= self.max_visibility <= 1:
            raise ValueError("Invalid visibility range")

        if not 0 <= self.visibility_penalty <= 1:
            raise ValueError("Invalid visibility penalty")


def connected_wood_visibility(image):
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV,
    )

    wood = cv2.inRange(
        hsv,
        (5, 65, 25),
        (35, 255, 255),
    )

    _, labels = cv2.connectedComponents(
        wood,
        connectivity=8,
    )

    seed_height = max(1, image.shape[0] // 5)

    connected = np.unique(labels[-seed_height:])

    connected = connected[connected != 0]

    occluded = np.isin(labels, connected)

    return (~occluded).astype(np.float32)


def masked_score_map(
    image,
    template,
    alpha,
    visibility,
    config,
):
    image = image.astype(np.float32) / 255.0
    template = template.astype(np.float32) / 255.0
    alpha = (alpha > 0).astype(np.float32)
    visibility = visibility.astype(np.float32)

    total = float(alpha.sum())

    if total <= 0:
        raise ValueError("Empty template mask")

    visible_pixels = cv2.matchTemplate(
        visibility,
        alpha,
        cv2.TM_CCORR,
    )

    visible_pixels = np.clip(
        visible_pixels,
        0.0,
        total,
    )

    image_energy = np.sum(image * image, axis=2) * visibility

    template_energy = np.sum(template * template, axis=2) * alpha

    first = cv2.matchTemplate(
        image_energy,
        alpha,
        cv2.TM_CCORR,
    )

    second = cv2.matchTemplate(
        visibility,
        template_energy,
        cv2.TM_CCORR,
    )

    cross = cv2.matchTemplate(
        image * visibility[:, :, None],
        template * alpha[:, :, None],
        cv2.TM_CCORR,
    )

    error = np.maximum(
        first + second - 2.0 * cross,
        0.0,
    )

    denominator = np.maximum(
        visible_pixels * 3.0,
        1.0,
    )

    visibility_ratio = visible_pixels / total

    score = 1.0 - np.sqrt(error / denominator)

    score -= config.visibility_penalty * (1.0 - visibility_ratio)

    score = np.clip(
        score,
        0.0,
        1.0,
    )

    valid = (
        (visibility_ratio >= config.min_visibility)
        & (visibility_ratio <= config.max_visibility)
        & np.isfinite(score)
    )

    score[~valid] = -1.0

    return score, visibility_ratio


class OccludedAppearanceClassifier:
    def __init__(
        self,
        reference,
        config=None,
    ):
        self.reference = reference
        self.config = config or OcclusionConfig()
        self.templates = reference.templates

    def cache_info(self):
        return self.reference.cache_info()

    def clear_cache(self):
        self.reference.clear_cache()

    def classify(
        self,
        image,
        bbox,
        species=None,
    ):
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
        ):
            raise ValueError("Expected uint8 BGR image")

        height, width = image.shape[:2]
        x, y, w, h = bbox

        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError("Invalid candidate bounds")

        appearance = self.reference.config

        padding = round(max(w, h) * appearance.padding)

        x0 = max(0, x - padding)
        y0 = max(0, y - padding)
        x1 = min(width, x + w + padding)
        y1 = min(height, y + h + padding)

        region = image[y0:y1, x0:x1]

        visibility = connected_wood_visibility(region)

        if np.all(visibility == 1):
            return AppearanceResult(
                best=None,
                alternatives=(),
                accepted=False,
                margin=0.0,
                comparisons=0,
            )

        region_height, region_width = region.shape[:2]

        allowed = None if species is None else frozenset(species)

        matches = {}
        comparisons = 0

        for index, sprite in enumerate(self.templates):
            if allowed is not None and sprite.species not in allowed:
                continue

            base_scale = max(
                w / sprite.width,
                h / sprite.height,
            )

            seen = set()

            for factor in appearance.scales:
                scale = base_scale * factor

                tw = round(sprite.width * scale)
                th = round(sprite.height * scale)

                if (
                    min(tw, th) < appearance.min_size
                    or max(tw, th) > appearance.max_size
                    or tw > region_width
                    or th > region_height
                    or (tw, th) in seen
                ):
                    continue

                seen.add((tw, th))

                template, alpha, active = self.reference._resize(
                    index,
                    tw,
                    th,
                )

                if active < 16:
                    continue

                scores, _ = masked_score_map(
                    region,
                    template,
                    alpha,
                    visibility,
                    self.config,
                )

                comparisons += 1

                rows, columns = scores.shape

                positions_x = np.arange(columns) + x0
                positions_y = np.arange(rows) + y0

                overlap_x = np.maximum(
                    0,
                    np.minimum(
                        positions_x + tw,
                        x + w,
                    )
                    - np.maximum(
                        positions_x,
                        x,
                    ),
                )

                overlap_y = np.maximum(
                    0,
                    np.minimum(
                        positions_y + th,
                        y + h,
                    )
                    - np.maximum(
                        positions_y,
                        y,
                    ),
                )

                overlap = overlap_y[:, None] * overlap_x[None, :]

                overlap = overlap / min(
                    w * h,
                    tw * th,
                )

                scores[overlap < appearance.min_candidate_overlap] = -1.0

                _, maximum, _, location = cv2.minMaxLoc(scores)

                if maximum < 0:
                    continue

                mx, my = location

                match = AppearanceMatch(
                    species=sprite.species,
                    sprite_name=sprite.name,
                    bbox=(
                        x0 + mx,
                        y0 + my,
                        tw,
                        th,
                    ),
                    score=float(maximum),
                )

                previous = matches.get(sprite.species)

                if previous is None or match.score > previous.score:
                    matches[sprite.species] = match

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
                best.score >= appearance.min_score and margin >= appearance.min_margin
            ),
            margin=margin,
            comparisons=comparisons,
        )
