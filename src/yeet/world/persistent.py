from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite

from yeet.vision.kalman import KalmanConfig
from yeet.vision.motion_association import (
    MotionAssociationConfig,
)
from yeet.vision.motion_tracking import (
    MotionEntityTracker,
    MotionTrack,
    MotionTrackingConfig,
    MotionTrackingResult,
)
from yeet.vision.tracking import TrackingConfig
from yeet.world.entities import EntityObservation
from yeet.world.existence import validate_probability
from yeet.world.geometry import Point
from yeet.world.identity_resolution import (
    CountEstimate,
    IdentityResolutionConfig,
    IdentityResolvedRegistry,
)
from yeet.world.registry import (
    EntityCategory,
    RegistryObservation,
    RegistrySnapshot,
    RegistryUpdate,
    TrackKey,
    WorldEntity,
)


def default_tracking_config() -> MotionTrackingConfig:
    return MotionTrackingConfig(
        tracking=TrackingConfig(
            min_hits=2,
            max_misses=10,
            tentative_max_misses=1,
            confidence_alpha=0.35,
            confidence_decay=0.85,
        ),
        kalman=KalmanConfig(
            measurement_variance=25.0,
            acceleration_variance=0.1,
            initial_position_variance=25.0,
            initial_velocity_variance=100.0,
        ),
        association=MotionAssociationConfig(
            gate_probability=0.999,
            assignment="optimal",
        ),
        max_position_uncertainty=100.0,
    )


@dataclass(frozen=True, slots=True)
class PersistentWorldConfig:
    pig_tracking: MotionTrackingConfig = field(default_factory=default_tracking_config)

    bird_tracking: MotionTrackingConfig = field(default_factory=default_tracking_config)

    block_tracking: MotionTrackingConfig = field(
        default_factory=default_tracking_config
    )

    identity: IdentityResolutionConfig = field(default_factory=IdentityResolutionConfig)

    evidence_epoch_length: int = 5

    def __post_init__(self) -> None:
        if type(self.evidence_epoch_length) is not int:
            raise TypeError("Invalid epoch length type")

        if self.evidence_epoch_length <= 0:
            raise ValueError("Invalid epoch length")


DEFAULT_CONFIG = PersistentWorldConfig()


@dataclass(frozen=True, slots=True)
class PersistentEntity:
    entity: WorldEntity
    motion: MotionTrack | None

    @property
    def id(self) -> int:
        return self.entity.id

    @property
    def category(self) -> EntityCategory:
        return self.entity.category

    @property
    def probability(self) -> float:
        return self.entity.probability

    @property
    def visible(self) -> bool:
        return self.entity.visible

    @property
    def destroyed(self) -> bool:
        return self.entity.destroyed

    @property
    def dormant(self) -> bool:
        return self.entity.dormant

    @property
    def last_observed_position(self) -> Point:
        return self.entity.position

    @property
    def position(self) -> Point:
        if self.motion is None:
            return self.entity.position

        return self.motion.position

    @property
    def velocity(self) -> Point | None:
        if self.motion is None:
            return None

        return self.motion.velocity

    @property
    def uncertainty(self) -> float | None:
        if self.motion is None:
            return None

        return self.motion.uncertainty

    @property
    def predicted(self) -> bool:
        return not self.visible and self.motion is not None


@dataclass(frozen=True, slots=True)
class CategoryTracking:
    category: EntityCategory
    result: MotionTrackingResult


@dataclass(frozen=True, slots=True)
class PersistentWorldSnapshot:
    frame: int
    evidence_epoch: int

    registry: RegistrySnapshot

    entities: tuple[PersistentEntity, ...]
    tracking: tuple[CategoryTracking, ...]
    counts: tuple[CountEstimate, ...]

    raw_detection_counts: tuple[tuple[EntityCategory, int], ...]

    def by_category(
        self,
        category: EntityCategory,
    ) -> tuple[PersistentEntity, ...]:
        return tuple(entity for entity in self.entities if entity.category == category)

    @property
    def pigs(self) -> tuple[PersistentEntity, ...]:
        return self.by_category(EntityCategory.PIG)

    @property
    def birds(self) -> tuple[PersistentEntity, ...]:
        return self.by_category(EntityCategory.BIRD)

    @property
    def blocks(self) -> tuple[PersistentEntity, ...]:
        return self.by_category(EntityCategory.BLOCK)

    @property
    def visible(self) -> tuple[PersistentEntity, ...]:
        return tuple(
            entity
            for entity in self.entities
            if entity.visible and not entity.destroyed
        )

    @property
    def hidden(self) -> tuple[PersistentEntity, ...]:
        return tuple(
            entity
            for entity in self.entities
            if not entity.visible and not entity.destroyed
        )

    @property
    def destroyed(self) -> tuple[PersistentEntity, ...]:
        return tuple(entity for entity in self.entities if entity.destroyed)

    @property
    def dormant(self) -> tuple[PersistentEntity, ...]:
        return tuple(entity for entity in self.entities if entity.dormant)

    def get(
        self,
        entity_id: int,
    ) -> PersistentEntity:
        for entity in self.entities:
            if entity.id == entity_id:
                return entity

        raise KeyError(entity_id)

    def count(
        self,
        category: EntityCategory,
    ) -> CountEstimate:
        for estimate in self.counts:
            if estimate.category == category:
                return estimate

        raise KeyError(category)

    def raw_detected_count(
        self,
        category: EntityCategory,
    ) -> int:
        for key, value in self.raw_detection_counts:
            if key == category:
                return value

        return 0

    @property
    def pig_count(self) -> CountEstimate:
        return self.count(EntityCategory.PIG)

    @property
    def bird_count(self) -> CountEstimate:
        return self.count(EntityCategory.BIRD)

    @property
    def block_count(self) -> CountEstimate:
        return self.count(EntityCategory.BLOCK)

    @property
    def estimated_pigs(self) -> float:
        return self.pig_count.adjusted_expected_count

    @property
    def visible_pigs(self) -> int:
        return self.pig_count.visible_count

    @property
    def raw_detected_pigs(self) -> int:
        return self.raw_detected_count(EntityCategory.PIG)


@dataclass(frozen=True, slots=True)
class PersistentWorldUpdate:
    snapshot: PersistentWorldSnapshot
    registry_update: RegistryUpdate

    @property
    def created(self) -> tuple[int, ...]:
        return self.registry_update.created

    @property
    def detached(self) -> tuple[int, ...]:
        return self.registry_update.detached

    @property
    def reidentification_count(self) -> int:
        return len(self.registry_update.reidentified)

    @property
    def ambiguity_count(self) -> int:
        return len(self.registry_update.ambiguous)


class PersistentWorldModel:
    def __init__(
        self,
        config: PersistentWorldConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config

        self.registry = IdentityResolvedRegistry(config.identity)

        self._trackers = {
            EntityCategory.PIG: MotionEntityTracker(config.pig_tracking),
            EntityCategory.BIRD: MotionEntityTracker(config.bird_tracking),
            EntityCategory.BLOCK: MotionEntityTracker(config.block_tracking),
        }

        self._frame = 0
        self._evidence_epoch = -1

        self._tracking: tuple[CategoryTracking, ...] = ()

        self._raw_counts = {category: 0 for category in EntityCategory}

        self._suppressed: set[TrackKey] = set()

        self._destruction_events: set[str] = set()

    @property
    def frame(self) -> int:
        return self._frame

    @property
    def evidence_epoch(self) -> int:
        return self._evidence_epoch

    def reset(self) -> None:
        for tracker in self._trackers.values():
            tracker.reset()

        self.registry.reset()

        self._frame = 0
        self._evidence_epoch = -1

        self._tracking = ()

        self._raw_counts = {category: 0 for category in EntityCategory}

        self._suppressed.clear()
        self._destruction_events.clear()

    def _motion_lookup(
        self,
    ) -> dict[TrackKey, MotionTrack]:
        result = {}

        for category_tracking in self._tracking:
            category = category_tracking.category

            for track in category_tracking.result.tracks:
                key = TrackKey(
                    category,
                    track.id,
                )

                if key not in self._suppressed:
                    result[key] = track

        return result

    def snapshot(self) -> PersistentWorldSnapshot:
        motion = self._motion_lookup()

        entities = tuple(
            PersistentEntity(
                entity=entity,
                motion=(
                    motion.get(entity.current_track)
                    if entity.current_track is not None and not entity.destroyed
                    else None
                ),
            )
            for entity in self.registry.entities
        )

        return PersistentWorldSnapshot(
            frame=self._frame,
            evidence_epoch=self._evidence_epoch,
            registry=self.registry.snapshot(),
            entities=entities,
            tracking=self._tracking,
            counts=tuple(
                self.registry.estimate_count(category) for category in EntityCategory
            ),
            raw_detection_counts=tuple(self._raw_counts.items()),
        )

    def update(
        self,
        pigs: Sequence[EntityObservation] = (),
        birds: Sequence[EntityObservation] = (),
        blocks: Sequence[EntityObservation] = (),
        *,
        dt: float = 1.0,
        evidence_epoch: int | None = None,
        visibility: Mapping[int, float] | None = None,
        camera_aligned: bool = True,
    ) -> PersistentWorldUpdate:
        if not isfinite(dt) or dt <= 0.0:
            raise ValueError("Invalid timestep")

        if not camera_aligned:
            raise ValueError("World model requires aligned coordinates")

        frame = self._frame + 1

        epoch = (
            (frame - 1) // self.config.evidence_epoch_length
            if evidence_epoch is None
            else evidence_epoch
        )

        if type(epoch) is not int:
            raise TypeError("Invalid evidence epoch type")

        if epoch < 0 or epoch < self._evidence_epoch:
            raise ValueError("Invalid evidence epoch")

        visibility = {} if visibility is None else visibility

        for value in visibility.values():
            validate_probability(value)

        detections = {
            EntityCategory.PIG: tuple(pigs),
            EntityCategory.BIRD: tuple(birds),
            EntityCategory.BLOCK: tuple(blocks),
        }

        for observations in detections.values():
            if any(
                not isinstance(
                    observation,
                    EntityObservation,
                )
                for observation in observations
            ):
                raise TypeError("Expected entity observations")

        tracking = []

        active_tracks: set[TrackKey] = set()
        registry_observations = []

        all_tracks: set[TrackKey] = set()

        for category, observations in detections.items():
            tracker = self._trackers[category]

            result = tracker.update(
                observations,
                dt=dt,
            )

            tracking.append(
                CategoryTracking(
                    category=category,
                    result=result,
                )
            )

            for track in result.tracks:
                key = TrackKey(
                    category,
                    track.id,
                )

                all_tracks.add(key)

                if key in self._suppressed:
                    continue

                if not track.established:
                    continue

                active_tracks.add(key)

                if not track.visible:
                    continue

                observation = track.track.observation

                registry_observations.append(
                    RegistryObservation(
                        key=key,
                        position=observation.center,
                        bbox=observation.bbox,
                        score=observation.score,
                    )
                )

        self._suppressed.intersection_update(all_tracks)

        registry_update = self.registry.update(
            observations=registry_observations,
            active_tracks=tuple(active_tracks),
            frame=frame,
            evidence_epoch=epoch,
            visibility=visibility,
        )

        self._frame = frame
        self._evidence_epoch = epoch

        self._tracking = tuple(tracking)

        self._raw_counts = {
            category: len(observations) for category, observations in detections.items()
        }

        return PersistentWorldUpdate(
            snapshot=self.snapshot(),
            registry_update=registry_update,
        )

    def destruction_evidence(
        self,
        entity_id: int,
        event_id: str,
        reliability: float = 1.0,
    ) -> bool:
        validate_probability(reliability)

        if not isinstance(event_id, str):
            raise TypeError("Invalid event ID type")

        if not event_id:
            raise ValueError("Empty event ID")

        entity = self.registry.get(entity_id)

        key = f"{entity_id}:{event_id}"

        if key in self._destruction_events or entity.destroyed or reliability == 0.0:
            return False

        self.registry.destruction_evidence(
            entity_id,
            reliability=reliability,
        )

        self._destruction_events.add(key)

        return True

    def confirm_destroyed(
        self,
        entity_id: int,
    ) -> PersistentWorldSnapshot:
        entity = self.registry.get(entity_id)

        if entity.current_track is not None:
            self._suppressed.add(entity.current_track)

        self.registry.confirm_destroyed(entity_id)

        return self.snapshot()
