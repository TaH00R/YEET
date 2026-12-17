from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log, sqrt

from yeet.world.entities import EntityObservation


@dataclass(frozen=True, slots=True)
class AssociationConfig:
    distance_weight: float = 0.45
    iou_weight: float = 0.40
    size_weight: float = 0.15
    max_distance: float = 2.0
    max_size_ratio: float = 3.0
    max_cost: float = 0.90

    def __post_init__(self) -> None:
        weights = (
            self.distance_weight,
            self.iou_weight,
            self.size_weight,
        )

        if any(not isfinite(w) or w < 0 for w in weights):
            raise ValueError("Invalid association weights")

        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("Association weights must sum to one")

        if not isfinite(self.max_distance) or self.max_distance <= 0:
            raise ValueError("Invalid distance gate")

        if not isfinite(self.max_size_ratio) or self.max_size_ratio < 1:
            raise ValueError("Invalid size gate")

        if not isfinite(self.max_cost) or self.max_cost <= 0:
            raise ValueError("Invalid cost gate")


@dataclass(frozen=True, slots=True)
class AssociationMatch:
    track_index: int
    detection_index: int
    cost: float


@dataclass(frozen=True, slots=True)
class AssociationResult:
    matches: tuple[AssociationMatch, ...]
    unmatched_tracks: tuple[int, ...]
    unmatched_detections: tuple[int, ...]


def association_cost(
    previous: EntityObservation,
    current: EntityObservation,
    config: AssociationConfig = AssociationConfig(),
) -> float:
    previous_area = previous.bbox.area
    current_area = current.bbox.area

    scale = sqrt((previous_area + current_area) / 2.0)

    distance = previous.center.distance_to(current.center) / scale

    if distance > config.max_distance:
        return float("inf")

    ratio = max(previous_area, current_area) / min(
        previous_area,
        current_area,
    )

    if ratio > config.max_size_ratio:
        return float("inf")

    overlap = previous.bbox.iou(current.bbox)

    return (
        config.distance_weight * distance
        + config.iou_weight * (1.0 - overlap)
        + config.size_weight * log(ratio)
    )


def associate_entities(
    tracks: Sequence[EntityObservation],
    detections: Sequence[EntityObservation],
    config: AssociationConfig = AssociationConfig(),
) -> AssociationResult:
    candidates: list[AssociationMatch] = []

    for i, track in enumerate(tracks):
        for j, detection in enumerate(detections):
            cost = association_cost(
                track,
                detection,
                config,
            )

            if cost <= config.max_cost:
                candidates.append(AssociationMatch(i, j, cost))

    candidates.sort(
        key=lambda match: (
            match.cost,
            match.track_index,
            match.detection_index,
        )
    )

    used_tracks: set[int] = set()
    used_detections: set[int] = set()
    matches: list[AssociationMatch] = []

    for candidate in candidates:
        i = candidate.track_index
        j = candidate.detection_index

        if i in used_tracks or j in used_detections:
            continue

        used_tracks.add(i)
        used_detections.add(j)
        matches.append(candidate)

    matches.sort(key=lambda match: match.track_index)

    return AssociationResult(
        matches=tuple(matches),
        unmatched_tracks=tuple(i for i in range(len(tracks)) if i not in used_tracks),
        unmatched_detections=tuple(
            j for j in range(len(detections)) if j not in used_detections
        ),
    )
