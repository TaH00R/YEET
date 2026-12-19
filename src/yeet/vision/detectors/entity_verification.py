from dataclasses import dataclass
from math import isfinite

import numpy as np

from yeet.vision.detectors.base import Detection
from yeet.vision.detectors.optimized_appearance import (
    OptimizedAppearanceClassifier,
)
from yeet.vision.detectors.slingshot import (
    SlingshotDetection,
)


@dataclass(frozen=True, slots=True)
class EntityVerificationConfig:
    candidate_iou: float = 0.65
    entity_iou: float = 0.35
    min_score: float = 0.78
    min_margin: float = 0.025
    max_candidates: int = 128

    def __post_init__(self):
        for value in (
            self.candidate_iou,
            self.entity_iou,
            self.min_score,
            self.min_margin,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid verification threshold")

        if self.max_candidates <= 0:
            raise ValueError("Invalid candidate budget")


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    kind: str
    bbox: tuple[int, int, int, int]
    score: float


@dataclass(frozen=True, slots=True)
class VerifiedEntity:
    kind: str
    bbox: tuple[int, int, int, int]
    score: float
    margin: float
    sprite_name: str
    original_kind: str
    original_bbox: tuple[int, int, int, int]
    context: str = "generic"

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox

        return x + w / 2, y + h / 2

    @property
    def area(self) -> int:
        return self.bbox[2] * self.bbox[3]

    @property
    def reclassified(self) -> bool:
        return self.kind != self.original_kind


@dataclass(frozen=True, slots=True)
class RejectedEntity:
    candidate: EntityCandidate
    reason: str
    best_kind: str | None
    best_score: float
    margin: float


@dataclass(frozen=True, slots=True)
class EntityVerificationResult:
    entities: tuple[VerifiedEntity, ...]
    rejected: tuple[RejectedEntity, ...]
    input_count: int
    candidate_duplicates: int
    entity_duplicates: int
    budget_dropped: int
    comparisons: int

    @property
    def birds(self) -> tuple[VerifiedEntity, ...]:
        return tuple(entity for entity in self.entities if entity.kind != "pig")

    @property
    def pigs(self) -> tuple[VerifiedEntity, ...]:
        return tuple(entity for entity in self.entities if entity.kind == "pig")

    @property
    def bird_count(self) -> int:
        return len(self.birds)

    @property
    def pig_count(self) -> int:
        return len(self.pigs)

    @property
    def reclassified_count(self) -> int:
        return sum(entity.reclassified for entity in self.entities)


def bbox_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    intersection = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    ) * max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )

    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def make_candidate(
    detection: Detection,
) -> EntityCandidate:
    return EntityCandidate(
        kind=detection.kind,
        bbox=tuple(int(value) for value in detection.bbox),
        score=float(detection.score),
    )


def candidate_order(candidate):
    _, _, w, h = candidate.bbox

    return (
        -candidate.score,
        -(w * h),
        candidate.kind,
        candidate.bbox,
    )


def entity_order(entity):
    return (
        -entity.score,
        -entity.margin,
        -entity.area,
        entity.kind,
        entity.bbox,
    )


class EntityVerifier:
    def __init__(
        self,
        classifier: OptimizedAppearanceClassifier,
        config: EntityVerificationConfig | None = None,
        policy=None,
    ):
        self.classifier = classifier
        self.config = config or EntityVerificationConfig()
        self.policy = policy

    def _deduplicate_candidates(
        self,
        candidates,
    ):
        retained = []
        duplicates = 0

        for candidate in sorted(
            candidates,
            key=candidate_order,
        ):
            duplicate = any(
                candidate.kind == previous.kind
                and bbox_iou(
                    candidate.bbox,
                    previous.bbox,
                )
                > self.config.candidate_iou
                for previous in retained
            )

            if duplicate:
                duplicates += 1
            else:
                retained.append(candidate)

        return retained, duplicates

    def _deduplicate_entities(
        self,
        entities,
    ):
        retained = []
        duplicates = 0

        for entity in sorted(
            entities,
            key=entity_order,
        ):
            duplicate = any(
                bbox_iou(
                    entity.bbox,
                    previous.bbox,
                )
                > self.config.entity_iou
                or (entity.context == "loaded" and previous.context == "loaded")
                for previous in retained
            )

            if duplicate:
                duplicates += 1
            else:
                retained.append(entity)

        retained.sort(
            key=lambda entity: (
                entity.center[0],
                entity.center[1],
                entity.kind,
            )
        )

        return tuple(retained), duplicates

    def verify(
        self,
        image: np.ndarray,
        candidates: tuple[EntityCandidate, ...],
        *,
        slingshot: SlingshotDetection | None = None,
        terrain_mask: np.ndarray | None = None,
    ) -> EntityVerificationResult:
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
        ):
            raise ValueError("Expected nonempty uint8 BGR image")

        height, width = image.shape[:2]

        if terrain_mask is not None and terrain_mask.shape != (height, width):
            raise ValueError("Invalid terrain mask dimensions")

        valid = []
        rejected = []

        def reject(
            candidate,
            reason,
            kind=None,
            score=0.0,
            margin=0.0,
        ):
            rejected.append(
                RejectedEntity(
                    candidate=candidate,
                    reason=reason,
                    best_kind=kind,
                    best_score=score,
                    margin=margin,
                )
            )

        for candidate in candidates:
            x, y, w, h = candidate.bbox

            if (
                x < 0
                or y < 0
                or w <= 0
                or h <= 0
                or x + w > width
                or y + h > height
                or not isfinite(candidate.score)
            ):
                reject(
                    candidate,
                    "invalid_candidate",
                )
                continue

            valid.append(candidate)

        pig_candidates = tuple(
            candidate for candidate in valid if candidate.kind == "pig"
        )

        retained, candidate_duplicates = self._deduplicate_candidates(valid)

        budget_dropped = max(
            0,
            len(retained) - self.config.max_candidates,
        )

        for candidate in retained[self.config.max_candidates :]:
            reject(
                candidate,
                "budget_exceeded",
            )

        retained = retained[: self.config.max_candidates]

        verified = []
        comparisons = 0

        for candidate in retained:
            result = self.classifier.classify(
                image,
                candidate.bbox,
            )

            comparisons += result.comparisons

            appearance = result.appearance
            best = appearance.best

            if best is None:
                reject(
                    candidate,
                    "no_match",
                )
                continue

            context = "generic"
            reason = None

            if self.policy is not None:
                decision = self.policy.evaluate(
                    candidate=candidate,
                    species=best.species,
                    bbox=best.bbox,
                    score=best.score,
                    margin=appearance.margin,
                    slingshot=slingshot,
                    pig_candidates=pig_candidates,
                    terrain_mask=terrain_mask,
                )

                context = decision.context

                if not decision.accepted:
                    reason = decision.reason

            elif best.score < self.config.min_score:
                reason = "low_score"

            elif appearance.margin < self.config.min_margin:
                reason = "ambiguous"

            elif not appearance.accepted:
                reason = "classifier_rejected"

            if reason is not None:
                reject(
                    candidate,
                    reason,
                    best.species,
                    best.score,
                    appearance.margin,
                )
                continue

            verified.append(
                VerifiedEntity(
                    kind=best.species,
                    bbox=best.bbox,
                    score=best.score,
                    margin=appearance.margin,
                    sprite_name=best.sprite_name,
                    original_kind=candidate.kind,
                    original_bbox=candidate.bbox,
                    context=context,
                )
            )

        entities, entity_duplicates = self._deduplicate_entities(verified)

        return EntityVerificationResult(
            entities=entities,
            rejected=tuple(rejected),
            input_count=len(candidates),
            candidate_duplicates=candidate_duplicates,
            entity_duplicates=entity_duplicates,
            budget_dropped=budget_dropped,
            comparisons=comparisons,
        )
