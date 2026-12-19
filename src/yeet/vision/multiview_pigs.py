from collections.abc import Callable
from dataclasses import dataclass, replace
from math import hypot, isfinite

import numpy as np

from yeet.control.camera_inspection import CameraInspectionResult
from yeet.vision.camera_registration import CameraTransform
from yeet.vision.detectors.entity_verification import VerifiedEntity


@dataclass(frozen=True, slots=True)
class MultiViewPigConfig:
    min_score: float = 0.78
    min_zoom_scale: float = 1.08
    duplicate_iou: float = 0.25
    duplicate_center_ratio: float = 0.40
    max_registration_error: float = 3.0

    def __post_init__(self) -> None:
        values = (
            self.min_score,
            self.min_zoom_scale,
            self.duplicate_iou,
            self.duplicate_center_ratio,
            self.max_registration_error,
        )

        if not all(isfinite(value) for value in values):
            raise ValueError("Configuration must be finite")

        if not 0 <= self.min_score <= 1:
            raise ValueError("Invalid minimum score")

        if self.min_zoom_scale <= 1:
            raise ValueError("Invalid minimum zoom")

        if not 0 < self.duplicate_iou <= 1:
            raise ValueError("Invalid duplicate IoU")

        if not 0 < self.duplicate_center_ratio <= 1:
            raise ValueError("Invalid center ratio")

        if self.max_registration_error <= 0:
            raise ValueError("Invalid registration error")


@dataclass(frozen=True, slots=True)
class MultiViewPigResult:
    pigs: tuple[VerifiedEntity, ...]
    original_count: int
    recovered_count: int
    duplicate_count: int
    rejected_count: int
    views_processed: int
    restored: bool

    @property
    def count(self) -> int:
        return len(self.pigs)

    @property
    def usable(self) -> bool:
        return self.restored


def bbox_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    width = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    )

    height = max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )

    intersection = width * height
    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def same_pig(
    first: VerifiedEntity,
    second: VerifiedEntity,
    config: MultiViewPigConfig,
) -> bool:
    if bbox_iou(first.bbox, second.bbox) >= config.duplicate_iou:
        return True

    ax, ay, aw, ah = first.bbox
    bx, by, bw, bh = second.bbox

    distance = hypot(
        ax + aw / 2 - bx - bw / 2,
        ay + ah / 2 - by - bh / 2,
    )

    extent = min(
        max(aw, ah),
        max(bw, bh),
    )

    return distance <= extent * config.duplicate_center_ratio


def project_pig(
    pig: VerifiedEntity,
    transform: CameraTransform,
    width: int,
    height: int,
) -> VerifiedEntity | None:
    x, y, w, h = transform.inverse_bbox(pig.bbox)

    if x < 0 or y < 0 or x + w > width or y + h > height:
        return None

    return replace(
        pig,
        bbox=(x, y, w, h),
        original_bbox=transform.inverse_bbox(
            pig.original_bbox,
        ),
    )


class MultiViewPigFusion:
    def __init__(
        self,
        config: MultiViewPigConfig | None = None,
    ) -> None:
        self.config = config or MultiViewPigConfig()

    def fuse(
        self,
        overview_pigs: tuple[VerifiedEntity, ...],
        inspection: CameraInspectionResult,
        detect: Callable[
            [np.ndarray],
            tuple[VerifiedEntity, ...],
        ],
        *,
        detect_view=None,
    ) -> MultiViewPigResult:
        original = tuple(pig for pig in overview_pigs if pig.kind == "pig")

        if not inspection.restored:
            return MultiViewPigResult(
                pigs=original,
                original_count=len(original),
                recovered_count=0,
                duplicate_count=0,
                rejected_count=0,
                views_processed=0,
                restored=False,
            )

        height, width = inspection.overview.shape[:2]

        recovered = []
        rejected = 0
        processed = 0

        for observation in inspection.observations:
            transform = observation.transform

            if (
                transform.scale < self.config.min_zoom_scale
                or transform.median_error > self.config.max_registration_error
            ):
                continue

            processed += 1

            for pig in (
                detect(observation.frame)
                if detect_view is None
                else detect_view(
                    observation.frame, view_scale=observation.transform.scale
                )
            ):
                if (
                    pig.kind != "pig"
                    or not isfinite(pig.score)
                    or pig.score < self.config.min_score
                ):
                    rejected += 1
                    continue

                projected = project_pig(
                    pig,
                    transform,
                    width,
                    height,
                )

                if projected is None:
                    rejected += 1
                    continue

                recovered.append(projected)

        recovered.sort(
            key=lambda pig: (
                -pig.score,
                -pig.margin,
                pig.bbox,
            ),
        )

        merged = list(original)
        duplicates = 0
        additions = 0

        for pig in recovered:
            if any(same_pig(pig, existing, self.config) for existing in merged):
                duplicates += 1
                continue

            merged.append(pig)
            additions += 1

        merged.sort(
            key=lambda pig: (
                pig.center[0],
                pig.center[1],
            ),
        )

        return MultiViewPigResult(
            pigs=tuple(merged),
            original_count=len(original),
            recovered_count=additions,
            duplicate_count=duplicates,
            rejected_count=rejected,
            views_processed=processed,
            restored=True,
        )
