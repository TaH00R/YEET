from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import isfinite

from yeet.vision.kalman import (
    KalmanConfig,
    KalmanFilter,
    MotionState,
)
from yeet.vision.motion_association import (
    MotionAssociationConfig,
    MotionCandidate,
    associate_motion,
)
from yeet.vision.tracking import (
    EntityTrack,
    EntityTracker,
    TrackingConfig,
    TrackingResult,
    TrackState,
)
from yeet.world.entities import EntityObservation
from yeet.world.geometry import Point


@dataclass(frozen=True, slots=True)
class MotionTrackingConfig:
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    kalman: KalmanConfig = field(default_factory=KalmanConfig)

    association: MotionAssociationConfig = field(
        default_factory=MotionAssociationConfig
    )

    max_position_uncertainty: float = 100.0

    def __post_init__(self) -> None:
        if not (
            isfinite(self.max_position_uncertainty)
            and self.max_position_uncertainty > 0.0
        ):
            raise ValueError("Invalid uncertainty limit")


@dataclass(frozen=True, slots=True)
class MotionTrack:
    track: EntityTrack
    motion: MotionState

    @property
    def id(self) -> int:
        return self.track.id

    @property
    def position(self) -> Point:
        return self.motion.position

    @property
    def velocity(self) -> Point:
        return self.motion.velocity

    @property
    def uncertainty(self) -> float:
        return self.motion.position_uncertainty

    @property
    def visible(self) -> bool:
        return self.track.visible

    @property
    def established(self) -> bool:
        return self.track.established


@dataclass(frozen=True, slots=True)
class MotionTrackingResult:
    lifecycle: TrackingResult
    motion_tracks: tuple[MotionTrack, ...]

    @property
    def frame(self) -> int:
        return self.lifecycle.frame

    @property
    def tracks(self) -> tuple[MotionTrack, ...]:
        return self.motion_tracks

    @property
    def created(self) -> tuple[int, ...]:
        return self.lifecycle.created

    @property
    def recovered(self) -> tuple[int, ...]:
        return self.lifecycle.recovered

    @property
    def lost(self) -> tuple[EntityTrack, ...]:
        return self.lifecycle.lost

    @property
    def visible(self) -> tuple[MotionTrack, ...]:
        return tuple(track for track in self.motion_tracks if track.visible)

    @property
    def confirmed(self) -> tuple[MotionTrack, ...]:
        return tuple(
            track
            for track in self.motion_tracks
            if track.track.state == TrackState.CONFIRMED
        )

    @property
    def occluded(self) -> tuple[MotionTrack, ...]:
        return tuple(
            track
            for track in self.motion_tracks
            if track.track.state == TrackState.OCCLUDED
        )


class _MotionLifecycle(EntityTracker):
    def __init__(
        self,
        config: MotionTrackingConfig,
    ) -> None:
        super().__init__(config.tracking)

        self.motion_config = config
        self.filter = KalmanFilter(config.kalman)

        self.association_config = replace(
            config.association,
            measurement_variance=(config.kalman.measurement_variance),
        )

        self.motion_states: dict[int, MotionState] = {}

    def reset(self) -> None:
        super().reset()
        self.motion_states.clear()

    def advance(
        self,
        detections: Sequence[EntityObservation],
        dt: float,
    ) -> MotionTrackingResult:
        if not isfinite(dt) or dt <= 0.0:
            raise ValueError("Invalid timestep")

        self._frame += 1

        previous = self.tracks

        predictions = {
            track.id: self.filter.predict(
                self.motion_states[track.id],
                dt,
            )
            for track in previous
        }

        candidates = [
            MotionCandidate(
                observation=track.observation,
                prediction=predictions[track.id],
            )
            for track in previous
        ]

        association = associate_motion(
            candidates,
            detections,
            self.association_config,
        )

        created: list[int] = []
        recovered: list[int] = []
        lost: list[EntityTrack] = []

        for match in association.matches:
            track = previous[match.track_index]
            detection = detections[match.detection_index]

            prediction = predictions[track.id]

            correction = self.filter.correct(
                prediction,
                detection.center,
            )

            updated = self._match(
                track,
                detection,
            )

            self._tracks[track.id] = updated
            self.motion_states[track.id] = correction.state

            if track.state == TrackState.OCCLUDED:
                recovered.append(track.id)

        for index in association.unmatched_tracks:
            track = previous[index]
            prediction = predictions[track.id]

            updated = self._miss(track)

            excessive_uncertainty = (
                prediction.position_uncertainty
                > self.motion_config.max_position_uncertainty
            )

            if excessive_uncertainty:
                updated = replace(
                    updated,
                    state=TrackState.LOST,
                )

            if updated.state == TrackState.LOST:
                lost.append(updated)

                del self._tracks[track.id]
                del self.motion_states[track.id]
            else:
                self._tracks[track.id] = updated
                self.motion_states[track.id] = prediction

        for index in association.unmatched_detections:
            detection = detections[index]
            track = self._create(detection)

            self._tracks[track.id] = track

            self.motion_states[track.id] = self.filter.initialize(detection.center)

            created.append(track.id)

        lifecycle = TrackingResult(
            frame=self._frame,
            tracks=self.tracks,
            created=tuple(created),
            recovered=tuple(recovered),
            lost=tuple(lost),
        )

        return MotionTrackingResult(
            lifecycle=lifecycle,
            motion_tracks=self.snapshot(),
        )

    def snapshot(self) -> tuple[MotionTrack, ...]:
        return tuple(
            MotionTrack(
                track=track,
                motion=self.motion_states[track.id],
            )
            for track in self.tracks
        )


DEFAULT_CONFIG = MotionTrackingConfig()


class MotionEntityTracker:
    def __init__(
        self,
        config: MotionTrackingConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self._engine = _MotionLifecycle(config)

    @property
    def frame(self) -> int:
        return self._engine.frame

    @property
    def tracks(self) -> tuple[MotionTrack, ...]:
        return self._engine.snapshot()

    def reset(self) -> None:
        self._engine.reset()

    def update(
        self,
        detections: Sequence[EntityObservation],
        dt: float = 1.0,
    ) -> MotionTrackingResult:
        return self._engine.advance(
            detections,
            dt,
        )
