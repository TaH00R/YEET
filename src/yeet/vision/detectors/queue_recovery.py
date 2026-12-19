from dataclasses import dataclass
from math import isfinite

from yeet.vision.detectors.entity_verification import (
    EntityCandidate,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@dataclass(frozen=True, slots=True)
class QueueRecoveryConfig:
    min_score: float = 0.66
    min_margin: float = 0.025
    min_extent_ratio: float = 0.16
    max_extent_ratio: float = 0.85
    max_horizontal_distance: float = 4.0
    min_vertical_distance: float = 0.15
    max_vertical_distance: float = 1.8
    max_terrain_overlap: float = 0.60
    min_bbox_area_ratio: float = 0.45

    def __post_init__(self):
        for value in (
            self.min_score,
            self.min_margin,
            self.min_extent_ratio,
            self.max_extent_ratio,
            self.max_horizontal_distance,
            self.min_vertical_distance,
            self.max_vertical_distance,
            self.max_terrain_overlap,
            self.min_bbox_area_ratio,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid queue recovery threshold")

        if self.min_extent_ratio > self.max_extent_ratio:
            raise ValueError("Invalid extent range")

        if self.min_vertical_distance > self.max_vertical_distance:
            raise ValueError("Invalid vertical range")


class QueueRecoveryPolicy:
    def __init__(
        self,
        config: QueueRecoveryConfig | None = None,
    ):
        self.config = config or QueueRecoveryConfig()

    def accepts(
        self,
        candidate: EntityCandidate,
        species: str,
        bbox: tuple[int, int, int, int],
        score: float,
        margin: float,
        slingshot: SlingshotDetection | None,
        terrain_overlap: float,
    ) -> bool:
        config = self.config

        if slingshot is None:
            return False

        if species == "pig":
            return False

        if candidate.kind != species:
            return False

        if score < config.min_score:
            return False

        if margin < config.min_margin:
            return False

        if terrain_overlap > config.max_terrain_overlap:
            return False

        scale = max(slingshot.bbox[2:])

        if scale <= 0:
            return False

        x, y, w, h = bbox

        if w <= 0 or h <= 0:
            return False

        extent = max(w, h) / scale

        if not (config.min_extent_ratio <= extent <= config.max_extent_ratio):
            return False

        candidate_area = candidate.bbox[2] * candidate.bbox[3]

        area_ratio = min(candidate_area, w * h) / max(candidate_area, w * h)

        if area_ratio < config.min_bbox_area_ratio:
            return False

        cx = x + w / 2
        cy = y + h / 2

        ax, ay = slingshot.anchor

        horizontal = abs(cx - ax) / scale
        vertical = (cy - ay) / scale

        return (
            horizontal <= config.max_horizontal_distance
            and config.min_vertical_distance <= vertical <= config.max_vertical_distance
        )
