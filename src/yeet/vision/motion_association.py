from collections.abc import Sequence
from dataclasses import dataclass
from math import inf, isfinite, log, log1p

from yeet.vision.assignment import solve_assignment
from yeet.vision.association import (
    AssociationMatch,
    AssociationResult,
)
from yeet.vision.kalman import MotionState
from yeet.world.entities import EntityObservation


@dataclass(frozen=True, slots=True)
class MotionAssociationConfig:
    gate_probability: float = 0.99
    measurement_variance: float = 25.0
    size_weight: float = 0.5
    max_size_ratio: float = 3.0
    assignment: str = "greedy"

    def __post_init__(self) -> None:
        if not (isfinite(self.gate_probability) and 0.0 < self.gate_probability < 1.0):
            raise ValueError("Invalid gate probability")

        if not (
            isfinite(self.measurement_variance) and self.measurement_variance > 0.0
        ):
            raise ValueError("Invalid measurement variance")

        if not (isfinite(self.size_weight) and self.size_weight >= 0.0):
            raise ValueError("Invalid size weight")

        if not (isfinite(self.max_size_ratio) and self.max_size_ratio >= 1.0):
            raise ValueError("Invalid size ratio")

        if self.assignment not in ("greedy", "optimal"):
            raise ValueError("Invalid assignment strategy")

    @property
    def gate_threshold(self) -> float:
        return chi_squared_threshold(self.gate_probability)


DEFAULT_CONFIG = MotionAssociationConfig()


@dataclass(frozen=True, slots=True)
class MotionCandidate:
    observation: EntityObservation
    prediction: MotionState


def chi_squared_threshold(probability: float) -> float:
    if not (isfinite(probability) and 0.0 < probability < 1.0):
        raise ValueError("Invalid probability")

    return -2.0 * log1p(-probability)


def squared_mahalanobis(
    state: MotionState,
    detection: EntityObservation,
    measurement_variance: float,
) -> float:
    if not (isfinite(measurement_variance) and measurement_variance > 0.0):
        raise ValueError("Invalid measurement variance")

    dx = detection.center.x - state.x.position
    dy = detection.center.y - state.y.position

    sx = state.x.position_variance + measurement_variance
    sy = state.y.position_variance + measurement_variance

    return dx * dx / sx + dy * dy / sy


def motion_association_cost(
    candidate: MotionCandidate,
    detection: EntityObservation,
    config: MotionAssociationConfig = DEFAULT_CONFIG,
) -> float:
    previous_area = candidate.observation.bbox.area
    current_area = detection.bbox.area

    if previous_area <= 0 or current_area <= 0:
        return inf

    ratio = max(previous_area, current_area) / min(previous_area, current_area)

    if ratio > config.max_size_ratio:
        return inf

    state = candidate.prediction
    r = config.measurement_variance

    distance = squared_mahalanobis(
        state,
        detection,
        r,
    )

    if distance > config.gate_threshold:
        return inf

    uncertainty = log1p(state.x.position_variance / r) + log1p(
        state.y.position_variance / r
    )

    motion_cost = 0.5 * (distance + uncertainty)
    size_cost = config.size_weight * log(ratio)

    return motion_cost + size_cost


def associate_motion_optimal(
    tracks: Sequence[MotionCandidate],
    detections: Sequence[EntityObservation],
    config: MotionAssociationConfig = DEFAULT_CONFIG,
) -> AssociationResult:
    costs = [
        [
            motion_association_cost(
                track,
                detection,
                config,
            )
            for detection in detections
        ]
        for track in tracks
    ]

    result = solve_assignment(
        costs,
        column_count=len(detections),
    )

    return AssociationResult(
        matches=tuple(
            AssociationMatch(
                track_index=i,
                detection_index=j,
                cost=costs[i][j],
            )
            for i, j in result.pairs
        ),
        unmatched_tracks=result.unmatched_rows,
        unmatched_detections=result.unmatched_columns,
    )


def associate_motion(
    tracks: Sequence[MotionCandidate],
    detections: Sequence[EntityObservation],
    config: MotionAssociationConfig = DEFAULT_CONFIG,
) -> AssociationResult:
    if config.assignment == "optimal":
        return associate_motion_optimal(
            tracks,
            detections,
            config,
        )

    candidates: list[AssociationMatch] = []

    for i, track in enumerate(tracks):
        for j, detection in enumerate(detections):
            cost = motion_association_cost(
                track,
                detection,
                config,
            )

            if isfinite(cost):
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

    for match in candidates:
        i = match.track_index
        j = match.detection_index

        if i in used_tracks or j in used_detections:
            continue

        used_tracks.add(i)
        used_detections.add(j)
        matches.append(match)

    matches.sort(key=lambda match: match.track_index)

    return AssociationResult(
        matches=tuple(matches),
        unmatched_tracks=tuple(i for i in range(len(tracks)) if i not in used_tracks),
        unmatched_detections=tuple(
            j for j in range(len(detections)) if j not in used_detections
        ),
    )
