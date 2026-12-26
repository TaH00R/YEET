from dataclasses import dataclass
from math import hypot, isfinite
from statistics import median

import cv2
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
    min_pig_skin_fraction: float = 0.08

    def __post_init__(self):
        for value in (
            self.candidate_iou,
            self.entity_iou,
            self.min_score,
            self.min_margin,
            self.min_pig_skin_fraction,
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


def pig_skin_fraction(image, bbox):
    x, y, w, h = bbox
    region = image[max(0, y) : y + h, max(0, x) : x + w]

    if region.size == 0:
        return 0.0

    skin = cv2.inRange(
        cv2.cvtColor(region, cv2.COLOR_BGR2HSV),
        (46, 90, 80),
        (68, 255, 255),
    )

    return float(np.count_nonzero(skin) / skin.size)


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


def infer_scene_sprite_scale(entities, templates):
    lookup = {(sprite.species, sprite.name): sprite for sprite in templates}

    estimates = []
    retained = []

    for entity in entities:
        if (
            entity.context != "queue"
            or entity.kind != entity.original_kind
            or entity.score < 0.82
            or entity.margin < 0.025
        ):
            continue

        if any(bbox_iou(entity.bbox, other.bbox) > 0.35 for other in retained):
            continue

        sprite = lookup.get((entity.kind, entity.sprite_name))

        if sprite is None:
            continue

        native_extent = max(
            sprite.width,
            sprite.height,
        )

        observed_extent = max(entity.bbox[2:])

        if native_extent <= 0 or observed_extent <= 0:
            continue

        estimates.append(observed_extent / native_extent)

        retained.append(entity)

    if len(estimates) < 2:
        return None

    center = median(estimates)

    consistent = [scale for scale in estimates if 0.80 <= scale / center <= 1.20]

    if len(consistent) < 2 or len(consistent) / len(estimates) < 0.75:
        return None

    return float(median(consistent))


class EntityVerifier:
    def __init__(
        self,
        classifier: OptimizedAppearanceClassifier,
        config: EntityVerificationConfig | None = None,
        policy=None,
        *,
        loaded_classifier=None,
        occluded_classifier=None,
        scene_scale_classifier=None,
    ):
        self.classifier = classifier
        self.config = config or EntityVerificationConfig()
        self.policy = policy
        self.loaded_classifier = loaded_classifier
        self.occluded_classifier = occluded_classifier
        self.scene_scale_classifier = scene_scale_classifier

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

    def _recover_loaded(
        self,
        image,
        slingshot,
        verified,
        rejected,
        pig_candidates,
        terrain_mask,
        *,
        occluded=False,
        physical_scale=None,
    ):
        classifier = self.occluded_classifier if occluded else self.loaded_classifier

        if physical_scale is not None:
            classifier = self.scene_scale_classifier

        if classifier is None or self.policy is None or slingshot is None:
            return 0

        if any(entity.context == "loaded" for entity in verified):
            return 0

        extent = max(slingshot.bbox[2:])
        ax, ay = slingshot.anchor
        height, width = image.shape[:2]

        if extent <= 0 or not 0 <= ax < width or not 0 <= ay < height:
            return 0

        def near_anchor(bbox):
            x, y, w, h = bbox

            return (
                hypot(
                    x + w / 2 - ax,
                    y + h / 2 - ay,
                )
                <= extent * 0.22
            )

        support = [
            item
            for item in rejected
            if item.reason
            in (
                "loaded_species_conflict",
                "loaded_low_score",
                "loaded_ambiguous",
                "loaded_fragment",
            )
            and item.candidate.kind != "pig"
            and min(item.candidate.bbox[2:]) >= extent * 0.08
            and extent * 0.10 <= max(item.candidate.bbox[2:]) <= extent * 0.65
            and near_anchor(item.candidate.bbox)
        ]

        if not support:
            return 0

        size = max(
            round(extent * 0.26),
            max(max(item.candidate.bbox[2:]) for item in support),
        )

        expanded_size = min(
            round(size * 1.15),
            int(extent * 0.65),
        )

        sizes = (size,)

        if expanded_size > size and not occluded and physical_scale is None:
            sizes = (size, expanded_size)

        comparisons = 0

        for index, search_size in enumerate(sizes):
            x = round(ax - search_size / 2)
            y = round(ay - search_size / 2)

            if (
                search_size < 6
                or x < 0
                or y < 0
                or x + search_size > width
                or y + search_size > height
            ):
                return comparisons

            if physical_scale is None:
                result = classifier.classify(
                    image,
                    (x, y, search_size, search_size),
                )
            else:
                result = classifier.classify(
                    image,
                    (x, y, search_size, search_size),
                    physical_scale=physical_scale,
                )

                if not result.alternatives:
                    return comparisons + result.comparisons

            comparisons += result.comparisons

            best = result.best

            if (
                best is None
                or best.species == "pig"
                or not isfinite(best.score)
                or not isfinite(result.margin)
                or best.score < 0.76
                or result.margin < 0.025
                or not near_anchor(best.bbox)
            ):
                return comparisons

            bx, by, bw, bh = best.bbox

            if (
                bx < 0
                or by < 0
                or bw <= 0
                or bh <= 0
                or bx + bw > width
                or by + bh > height
                or not extent * 0.16 <= max(bw, bh) <= extent * 0.65
                or any(
                    bbox_iou(best.bbox, entity.bbox) > self.config.entity_iou
                    for entity in verified
                )
            ):
                return comparisons

            retry = False

            for item in support:
                candidate = item.candidate

                if candidate.kind != best.species:
                    continue

                cx, cy, cw, ch = candidate.bbox

                overlap = max(
                    0,
                    min(cx + cw, bx + bw) - max(cx, bx),
                ) * max(
                    0,
                    min(cy + ch, by + bh) - max(cy, by),
                )

                if overlap < 0.65 * cw * ch:
                    continue

                decision = self.policy.evaluate(
                    candidate=candidate,
                    species=best.species,
                    bbox=best.bbox,
                    score=best.score,
                    margin=result.margin,
                    slingshot=slingshot,
                    pig_candidates=pig_candidates,
                    terrain_mask=terrain_mask,
                )

                if not decision.accepted or decision.context != "loaded":
                    continue

                if result.margin < 0.04:
                    retry = index == 0
                    break

                verified.append(
                    VerifiedEntity(
                        kind=best.species,
                        bbox=best.bbox,
                        score=best.score,
                        margin=result.margin,
                        sprite_name=best.sprite_name,
                        original_kind=candidate.kind,
                        original_bbox=candidate.bbox,
                        context="loaded",
                    )
                )

                rejected.remove(item)

                return comparisons

            if not retry:
                return comparisons

        return comparisons

    def _recover_scene_scaled_queue(
        self,
        image,
        slingshot,
        verified,
        rejected,
        pig_candidates,
        terrain_mask,
        scene_scale,
    ):
        if (
            self.scene_scale_classifier is None
            or self.policy is None
            or slingshot is None
        ):
            return 0

        extent = max(slingshot.bbox[2:])

        if extent <= 0:
            return 0

        ax, ay = slingshot.anchor
        config = self.policy.config

        trusted_species = {
            entity.kind
            for entity in verified
            if entity.context == "queue"
            and entity.kind == entity.original_kind
            and entity.score >= 0.82
            and entity.margin >= 0.025
        }

        comparisons = 0
        searches = 0

        candidates = sorted(
            rejected,
            key=lambda item: candidate_order(item.candidate),
        )

        for item in candidates:
            if searches >= 4:
                break

            candidate = item.candidate

            if item.reason not in (
                "queue_species_conflict",
                "low_score",
                "ambiguous",
            ):
                continue

            if candidate.kind not in trusted_species:
                continue

            if item.best_score < 0.66:
                continue

            x, y, w, h = candidate.bbox

            cx = x + w / 2
            cy = y + h / 2

            horizontal = abs(cx - ax) / extent
            vertical = (cy - ay) / extent

            if hypot(cx - ax, cy - ay) <= extent * config.loaded_radius_ratio:
                continue

            if not (
                config.queue_min_extent_ratio
                <= max(w, h) / extent
                <= config.queue_max_extent_ratio
            ):
                continue

            if min(w, h) / extent < config.queue_min_thickness_ratio:
                continue

            if horizontal > config.queue_max_horizontal_distance:
                continue

            if not (
                config.queue_min_vertical_distance
                <= vertical
                <= config.queue_max_vertical_distance
            ):
                continue

            if any(bbox_iou(candidate.bbox, entity.bbox) > 0.25 for entity in verified):
                continue

            result = self.scene_scale_classifier.classify(
                image,
                candidate.bbox,
                physical_scale=scene_scale,
            )

            searches += 1
            comparisons += result.comparisons

            best = result.best

            if (
                best is None
                or best.species != candidate.kind
                or not result.alternatives
                or not isfinite(best.score)
                or not isfinite(result.margin)
                or best.score < 0.78
                or result.margin < config.queue_min_margin
            ):
                continue

            if bbox_iou(candidate.bbox, best.bbox) < 0.20:
                continue

            if any(
                bbox_iou(best.bbox, entity.bbox) > self.config.entity_iou
                for entity in verified
            ):
                continue

            decision = self.policy.evaluate(
                candidate=candidate,
                species=best.species,
                bbox=best.bbox,
                score=best.score,
                margin=result.margin,
                slingshot=slingshot,
                pig_candidates=pig_candidates,
                terrain_mask=terrain_mask,
            )

            if not decision.accepted or decision.context != "queue":
                continue

            verified.append(
                VerifiedEntity(
                    kind=best.species,
                    bbox=best.bbox,
                    score=best.score,
                    margin=result.margin,
                    sprite_name=best.sprite_name,
                    original_kind=candidate.kind,
                    original_bbox=candidate.bbox,
                    context="queue",
                )
            )

            rejected.remove(item)

        return comparisons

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

                elif (
                    best.species == "pig"
                    and pig_skin_fraction(image, best.bbox)
                    < self.config.min_pig_skin_fraction
                ):
                    reason = "pig_skin"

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

        comparisons += self._recover_loaded(
            image,
            slingshot,
            verified,
            rejected,
            pig_candidates,
            terrain_mask,
        )

        comparisons += self._recover_loaded(
            image,
            slingshot,
            verified,
            rejected,
            pig_candidates,
            terrain_mask,
            occluded=True,
        )

        if self.scene_scale_classifier is not None:
            scene_scale = infer_scene_sprite_scale(
                verified,
                self.scene_scale_classifier.templates,
            )

            if scene_scale is not None:
                comparisons += self._recover_scene_scaled_queue(
                    image,
                    slingshot,
                    verified,
                    rejected,
                    pig_candidates,
                    terrain_mask,
                    scene_scale,
                )

                if not any(entity.context == "loaded" for entity in verified):
                    comparisons += self._recover_loaded(
                        image,
                        slingshot,
                        verified,
                        rejected,
                        pig_candidates,
                        terrain_mask,
                        physical_scale=scene_scale,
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
