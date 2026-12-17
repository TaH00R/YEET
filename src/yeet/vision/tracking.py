from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import isfinite

from yeet.vision.association import (
    AssociationConfig,
    associate_entities,
)
from yeet.world.entities import EntityObservation


class TrackState(StrEnum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    OCCLUDED = "occluded"
    LOST = "lost"


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    min_hits: int = 2
    max_misses: int = 5
    tentative_max_misses: int = 1
    confidence_alpha: float = 0.35
    confidence_decay: float = 0.85
    association: AssociationConfig = field(default_factory=AssociationConfig)

    def __post_init__(self) -> None:
        for value in (
            self.min_hits,
            self.max_misses,
            self.tentative_max_misses,
        ):
            if type(value) is not int:
                raise ValueError("Expected integer threshold")

        if self.min_hits < 1:
            raise ValueError("Invalid minimum hits")

        if self.max_misses < 0:
            raise ValueError("Invalid maximum misses")

        if not 0 <= self.tentative_max_misses <= self.max_misses:
            raise ValueError("Invalid tentative miss threshold")

        for value in (
            self.confidence_alpha,
            self.confidence_decay,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid confidence parameter")


@dataclass(frozen=True, slots=True)
class EntityTrack:
    id: int
    observation: EntityObservation
    state: TrackState
    age: int
    hits: int
    consecutive_hits: int
    misses: int
    confidence: float
    first_frame: int
    last_seen_frame: int

    @property
    def visible(self) -> bool:
        return self.misses == 0 and self.state != TrackState.LOST

    @property
    def established(self) -> bool:
        return self.state in (
            TrackState.CONFIRMED,
            TrackState.OCCLUDED,
        )


@dataclass(frozen=True, slots=True)
class TrackingResult:
    frame: int
    tracks: tuple[EntityTrack, ...]
    created: tuple[int, ...]
    recovered: tuple[int, ...]
    lost: tuple[EntityTrack, ...]

    @property
    def visible(self) -> tuple[EntityTrack, ...]:
        return tuple(track for track in self.tracks if track.visible)

    @property
    def confirmed(self) -> tuple[EntityTrack, ...]:
        return tuple(
            track for track in self.tracks if track.state == TrackState.CONFIRMED
        )

    @property
    def occluded(self) -> tuple[EntityTrack, ...]:
        return tuple(
            track for track in self.tracks if track.state == TrackState.OCCLUDED
        )


class EntityTracker:
    def __init__(
        self,
        config: TrackingConfig = TrackingConfig(),
    ) -> None:
        self.config = config
        self._tracks: dict[int, EntityTrack] = {}
        self._next_id = 1
        self._frame = 0

    @property
    def tracks(self) -> tuple[EntityTrack, ...]:
        return tuple(self._tracks.values())

    @property
    def frame(self) -> int:
        return self._frame

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._frame = 0

    def _create(
        self,
        detection: EntityObservation,
    ) -> EntityTrack:
        track_id = self._next_id
        self._next_id += 1

        state = (
            TrackState.CONFIRMED if self.config.min_hits == 1 else TrackState.TENTATIVE
        )

        return EntityTrack(
            id=track_id,
            observation=detection,
            state=state,
            age=1,
            hits=1,
            consecutive_hits=1,
            misses=0,
            confidence=detection.score,
            first_frame=self._frame,
            last_seen_frame=self._frame,
        )

    def _match(
        self,
        track: EntityTrack,
        detection: EntityObservation,
    ) -> EntityTrack:
        hits = track.hits + 1
        streak = track.consecutive_hits + 1
        alpha = self.config.confidence_alpha

        confidence = (1.0 - alpha) * track.confidence + alpha * detection.score

        state = (
            TrackState.CONFIRMED
            if track.established or streak >= self.config.min_hits
            else TrackState.TENTATIVE
        )

        return replace(
            track,
            observation=detection,
            state=state,
            age=track.age + 1,
            hits=hits,
            consecutive_hits=streak,
            misses=0,
            confidence=confidence,
            last_seen_frame=self._frame,
        )

    def _miss(
        self,
        track: EntityTrack,
    ) -> EntityTrack:
        misses = track.misses + 1

        limit = (
            self.config.tentative_max_misses
            if track.state == TrackState.TENTATIVE
            else self.config.max_misses
        )

        if misses > limit:
            state = TrackState.LOST
        elif track.established:
            state = TrackState.OCCLUDED
        else:
            state = TrackState.TENTATIVE

        return replace(
            track,
            state=state,
            age=track.age + 1,
            consecutive_hits=0,
            misses=misses,
            confidence=(track.confidence * self.config.confidence_decay),
        )

    def update(
        self,
        detections: Sequence[EntityObservation],
    ) -> TrackingResult:
        self._frame += 1

        previous = self.tracks

        association = associate_entities(
            [track.observation for track in previous],
            detections,
            self.config.association,
        )

        created: list[int] = []
        recovered: list[int] = []
        lost: list[EntityTrack] = []

        for match in association.matches:
            track = previous[match.track_index]
            detection = detections[match.detection_index]

            updated = self._match(track, detection)
            self._tracks[track.id] = updated

            if track.state == TrackState.OCCLUDED:
                recovered.append(track.id)

        for index in association.unmatched_tracks:
            track = previous[index]
            updated = self._miss(track)

            if updated.state == TrackState.LOST:
                lost.append(updated)
                del self._tracks[track.id]
            else:
                self._tracks[track.id] = updated

        for index in association.unmatched_detections:
            track = self._create(detections[index])
            self._tracks[track.id] = track
            created.append(track.id)

        return TrackingResult(
            frame=self._frame,
            tracks=self.tracks,
            created=tuple(created),
            recovered=tuple(recovered),
            lost=tuple(lost),
        )
