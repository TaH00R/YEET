from dataclasses import dataclass
from math import hypot, isfinite

from yeet.vision.detectors.entity_verification import (
    VerifiedEntity,
)


@dataclass(frozen=True, slots=True)
class EntityReconciliationConfig:
    max_fragment_area_ratio: float = 0.30
    min_containment: float = 0.55
    max_fragment_extent_ratio: float = 0.65
    max_center_distance: float = 0.75
    min_parent_score: float = 0.75

    def __post_init__(self):
        for value in (
            self.max_fragment_area_ratio,
            self.min_containment,
            self.max_fragment_extent_ratio,
            self.max_center_distance,
            self.min_parent_score,
        ):
            if not isfinite(value) or not 0 < value <= 1:
                raise ValueError("Invalid reconciliation threshold")


@dataclass(frozen=True, slots=True)
class SuppressedFragment:
    fragment: VerifiedEntity
    parent: VerifiedEntity
    containment: float
    area_ratio: float


@dataclass(frozen=True, slots=True)
class EntityReconciliationResult:
    entities: tuple[VerifiedEntity, ...]
    fragments: tuple[SuppressedFragment, ...]
    comparisons: int

    @property
    def removed_count(self) -> int:
        return len(self.fragments)


def intersection_area(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> int:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    return max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx),
    ) * max(
        0,
        min(ay + ah, by + bh) - max(ay, by),
    )


def fragment_containment(
    fragment: VerifiedEntity,
    parent: VerifiedEntity,
) -> float:
    if fragment.area <= 0:
        return 0.0

    return (
        intersection_area(
            fragment.bbox,
            parent.bbox,
        )
        / fragment.area
    )


class EntityReconciler:
    def __init__(
        self,
        config: EntityReconciliationConfig | None = None,
    ):
        self.config = config or EntityReconciliationConfig()

    def evaluate(
        self,
        fragment: VerifiedEntity,
        parent: VerifiedEntity,
    ) -> SuppressedFragment | None:
        config = self.config

        if fragment.kind == "pig" or parent.kind == "pig":
            return None

        if fragment.context == "loaded":
            return None

        if parent.score < config.min_parent_score:
            return None

        if parent.area <= 0 or fragment.area <= 0:
            return None

        area_ratio = fragment.area / parent.area

        if area_ratio > config.max_fragment_area_ratio:
            return None

        extent_ratio = max(fragment.bbox[2:]) / max(parent.bbox[2:])

        if extent_ratio > config.max_fragment_extent_ratio:
            return None

        containment = fragment_containment(
            fragment,
            parent,
        )

        if containment < config.min_containment:
            return None

        distance = hypot(
            fragment.center[0] - parent.center[0],
            fragment.center[1] - parent.center[1],
        )

        normalized_distance = distance / max(parent.bbox[2:])

        if normalized_distance > config.max_center_distance:
            return None

        return SuppressedFragment(
            fragment=fragment,
            parent=parent,
            containment=containment,
            area_ratio=area_ratio,
        )

    def reconcile(
        self,
        entities: tuple[VerifiedEntity, ...],
    ) -> EntityReconciliationResult:
        ordered = sorted(
            entities,
            key=lambda entity: (
                -entity.area,
                -entity.score,
                entity.kind,
                entity.bbox,
            ),
        )

        retained = []
        suppressed = []
        comparisons = 0

        for entity in ordered:
            matches = []

            for parent in retained:
                comparisons += 1

                match = self.evaluate(
                    entity,
                    parent,
                )

                if match is not None:
                    matches.append(match)

            if matches:
                suppressed.append(
                    max(
                        matches,
                        key=lambda match: (
                            match.containment,
                            match.parent.score,
                            -match.area_ratio,
                        ),
                    )
                )
            else:
                retained.append(entity)

        retained.sort(
            key=lambda entity: (
                entity.center[0],
                entity.center[1],
                entity.kind,
            )
        )

        return EntityReconciliationResult(
            entities=tuple(retained),
            fragments=tuple(suppressed),
            comparisons=comparisons,
        )
