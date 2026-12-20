from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np

from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
    bbox_iou,
)
from yeet.vision.detectors.queue_recovery import (
    QueueRecoveryPolicy,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@dataclass(frozen=True, slots=True)
class ContextualVerificationConfig:
    loaded_radius_ratio: float = 0.40
    loaded_min_score: float = 0.75
    loaded_min_extent_ratio: float = 0.12
    loaded_min_margin: float = 0.0
    queue_min_score: float = 0.76
    queue_min_margin: float = 0.025
    queue_reclassification_min_score: float = 0.80
    queue_reclassification_min_margin: float = 0.04
    queue_context_min_score: float = 0.80
    queue_context_min_margin: float = 0.0
    queue_fragment_extent_ratio: float = 0.12
    queue_min_extent_ratio: float = 0.16
    queue_max_extent_ratio: float = 0.85
    queue_min_thickness_ratio: float = 0.12
    queue_max_horizontal_distance: float = 4.0
    queue_min_vertical_distance: float = 0.15
    queue_max_vertical_distance: float = 1.8
    pig_min_score: float = 0.78
    pig_min_margin: float = 0.025
    pig_support_iou: float = 0.20
    terrain_overlap_threshold: float = 0.65
    min_pig_extent_ratio: float = 0.16
    queue_context_max_extent_ratio: float = 0.26

    def __post_init__(self):
        for value in (
            self.loaded_radius_ratio,
            self.loaded_min_extent_ratio,
            self.loaded_min_score,
            self.loaded_min_margin,
            self.queue_min_score,
            self.queue_min_margin,
            self.queue_reclassification_min_score,
            self.queue_reclassification_min_margin,
            self.queue_context_min_score,
            self.queue_context_min_margin,
            self.queue_fragment_extent_ratio,
            self.queue_min_extent_ratio,
            self.queue_max_extent_ratio,
            self.queue_min_thickness_ratio,
            self.pig_min_score,
            self.pig_min_margin,
            self.pig_support_iou,
            self.terrain_overlap_threshold,
            self.min_pig_extent_ratio,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid contextual threshold")

        for value in (
            self.queue_max_horizontal_distance,
            self.queue_min_vertical_distance,
            self.queue_max_vertical_distance,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid queue distance")

        if self.queue_min_extent_ratio > self.queue_max_extent_ratio:
            raise ValueError("Invalid queue extent range")

        if self.queue_min_vertical_distance > self.queue_max_vertical_distance:
            raise ValueError("Invalid queue vertical range")

        if self.queue_fragment_extent_ratio > self.queue_min_extent_ratio:
            raise ValueError("Invalid fragment extent threshold")


@dataclass(frozen=True, slots=True)
class VerificationDecision:
    accepted: bool
    reason: str
    context: str
    terrain_overlap: float
    pig_supported: bool


def terrain_overlap(
    mask: np.ndarray | None,
    bbox: tuple[int, int, int, int],
) -> float:
    if mask is None:
        return 0.0

    x, y, w, h = bbox

    height, width = mask.shape[:2]

    x0 = max(0, x)
    y0 = max(0, y)

    x1 = min(width, x + w)
    y1 = min(height, y + h)

    if x0 >= x1 or y0 >= y1:
        return 0.0

    region = mask[y0:y1, x0:x1]

    if region.size == 0:
        return 0.0

    return float(np.count_nonzero(region) / region.size)


def is_loaded_candidate(
    bbox: tuple[int, int, int, int],
    slingshot: SlingshotDetection | None,
    radius_ratio: float,
) -> bool:
    if slingshot is None:
        return False

    x, y, w, h = bbox

    cx = x + w / 2
    cy = y + h / 2

    ax, ay = slingshot.anchor

    scale = max(slingshot.bbox[2:])

    if scale <= 0:
        return False

    return hypot(cx - ax, cy - ay) <= scale * radius_ratio


class ContextualVerificationPolicy:
    def __init__(
        self,
        config: ContextualVerificationConfig | None = None,
    ):
        self.config = config or ContextualVerificationConfig()

        self.queue_recovery = QueueRecoveryPolicy()

    def queue_geometry_supported(
        self,
        candidate: EntityCandidate,
        species: str,
        bbox: tuple[int, int, int, int],
        slingshot: SlingshotDetection | None,
    ) -> bool:
        if slingshot is None:
            return False

        if species == "pig":
            return False

        if candidate.kind != species:
            return False

        config = self.config

        scale = max(slingshot.bbox[2:])

        if scale <= 0:
            return False

        x, y, width, height = bbox

        if width <= 0 or height <= 0:
            return False

        extent = max(width, height) / scale
        thickness = min(width, height) / scale

        center_x = x + width / 2
        center_y = y + height / 2

        anchor_x, anchor_y = slingshot.anchor

        horizontal = abs(center_x - anchor_x) / scale
        vertical = (center_y - anchor_y) / scale

        return (
            config.queue_min_extent_ratio
            <= extent
            <= min(
                config.queue_max_extent_ratio,
                config.queue_context_max_extent_ratio,
            )
            and thickness >= config.queue_min_thickness_ratio
            and horizontal <= config.queue_max_horizontal_distance
            and config.queue_min_vertical_distance
            <= vertical
            <= config.queue_max_vertical_distance
        )

    def evaluate(
        self,
        candidate: EntityCandidate,
        species: str,
        bbox: tuple[int, int, int, int],
        score: float,
        margin: float,
        slingshot: SlingshotDetection | None,
        pig_candidates: tuple[EntityCandidate, ...],
        terrain_mask: np.ndarray | None = None,
    ) -> VerificationDecision:
        config = self.config

        loaded = is_loaded_candidate(
            candidate.bbox,
            slingshot,
            config.loaded_radius_ratio,
        )

        overlap = terrain_overlap(
            terrain_mask,
            bbox,
        )

        supported = any(
            bbox_iou(
                bbox,
                pig.bbox,
            )
            >= config.pig_support_iou
            for pig in pig_candidates
        )

        context = "pig" if species == "pig" else "loaded" if loaded else "queue"

        def decision(
            accepted: bool,
            reason: str,
        ) -> VerificationDecision:
            return VerificationDecision(
                accepted=accepted,
                reason=reason,
                context=context,
                terrain_overlap=overlap,
                pig_supported=supported,
            )

        if not isfinite(score) or not isfinite(margin):
            return decision(
                False,
                "invalid_confidence",
            )

        if bbox[2] <= 0 or bbox[3] <= 0:
            return decision(
                False,
                "invalid_geometry",
            )

        if species == "pig":
            if loaded:
                return decision(
                    False,
                    "pig_at_anchor",
                )

            if not supported:
                return decision(
                    False,
                    "unsupported_pig",
                )

            if slingshot is not None:
                scale = max(slingshot.bbox[2:])
                extent = max(bbox[2:])

                if extent < scale * config.min_pig_extent_ratio:
                    return decision(
                        False,
                        "pig_scale",
                    )

            if score < config.pig_min_score:
                return decision(
                    False,
                    "low_score",
                )

            if margin < config.pig_min_margin:
                return decision(
                    False,
                    "ambiguous",
                )

            return decision(
                True,
                "accepted",
            )

        if loaded:
            if candidate.kind != species:
                return decision(
                    False,
                    "loaded_species_conflict",
                )

            if score < config.loaded_min_score:
                return decision(
                    False,
                    "loaded_low_score",
                )

            if margin < config.loaded_min_margin:
                return decision(
                    False,
                    "loaded_ambiguous",
                )

            if (
                slingshot is not None
                and max(bbox[2:])
                < max(slingshot.bbox[2:]) * config.loaded_min_extent_ratio
            ):
                return decision(False, "loaded_fragment")

            return decision(
                True,
                "accepted",
            )

        if overlap >= config.terrain_overlap_threshold and candidate.kind != species:
            return decision(
                False,
                "terrain_conflict",
            )

        if slingshot is not None:
            scale = max(slingshot.bbox[2:])

            if scale > 0 and max(bbox[2:]) < scale * config.queue_fragment_extent_ratio:
                return decision(
                    False,
                    "queue_fragment",
                )

        if candidate.kind != species and (
            score < config.queue_reclassification_min_score
            or margin < config.queue_reclassification_min_margin
        ):
            return decision(
                False,
                "queue_species_conflict",
            )

        if score < config.queue_min_score:
            recovered = self.queue_recovery.accepts(
                candidate=candidate,
                species=species,
                bbox=bbox,
                score=score,
                margin=margin,
                slingshot=slingshot,
                terrain_overlap=overlap,
            )

            if recovered:
                return decision(
                    True,
                    "queue_recovered",
                )

            return decision(
                False,
                "low_score",
            )

        if margin < config.queue_min_margin:
            context_supported = (
                score >= config.queue_context_min_score
                and margin >= config.queue_context_min_margin
                and self.queue_geometry_supported(
                    candidate,
                    species,
                    bbox,
                    slingshot,
                )
            )

            if context_supported:
                return decision(
                    True,
                    "queue_context_confirmed",
                )

            return decision(
                False,
                "ambiguous",
            )

        return decision(
            True,
            "accepted",
        )
