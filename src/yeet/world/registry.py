from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import inf, isfinite, log

from yeet.world.existence import (
    CountDistribution,
    ExistenceBelief,
    ExistenceConfig,
    ExistenceEvidence,
    ExistenceFilter,
    count_distribution,
    validate_probability,
)
from yeet.world.geometry import BoundingBox, Point


class EntityCategory(StrEnum):
    PIG = "pig"
    BIRD = "bird"
    BLOCK = "block"


@dataclass(frozen=True, slots=True)
class TrackKey:
    category: EntityCategory
    track_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.category, EntityCategory):
            raise TypeError("Invalid entity category")

        if type(self.track_id) is not int:
            raise TypeError("Invalid track ID type")

        if self.track_id <= 0:
            raise ValueError("Invalid track ID")


@dataclass(frozen=True, slots=True)
class RegistryObservation:
    key: TrackKey
    position: Point
    bbox: BoundingBox
    score: float = 1.0

    def __post_init__(self) -> None:
        validate_probability(self.score)


@dataclass(frozen=True, slots=True)
class RegistryConfig:
    existence: ExistenceConfig = field(default_factory=ExistenceConfig)

    max_reidentification_distance: float = 45.0
    max_reidentification_age: int = 120
    max_size_ratio: float = 3.0
    min_reidentification_probability: float = 0.05

    distance_weight: float = 0.65
    size_weight: float = 0.20
    time_weight: float = 0.15

    ambiguity_margin: float = 0.10
    detection_reliability: float = 1.0
    absence_reliability: float = 0.5

    def __post_init__(self) -> None:
        if not (
            isfinite(self.max_reidentification_distance)
            and self.max_reidentification_distance > 0.0
        ):
            raise ValueError("Invalid reidentification distance")

        if type(self.max_reidentification_age) is not int:
            raise TypeError("Invalid reidentification age type")

        if self.max_reidentification_age <= 0:
            raise ValueError("Invalid reidentification age")

        if not (isfinite(self.max_size_ratio) and self.max_size_ratio > 1.0):
            raise ValueError("Invalid size ratio")

        weights = (
            self.distance_weight,
            self.size_weight,
            self.time_weight,
        )

        if any(not isfinite(weight) or weight < 0.0 for weight in weights):
            raise ValueError("Invalid reidentification weights")

        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("Weights must sum to one")

        for value in (
            self.min_reidentification_probability,
            self.ambiguity_margin,
            self.detection_reliability,
            self.absence_reliability,
        ):
            validate_probability(value)


DEFAULT_CONFIG = RegistryConfig()


@dataclass(frozen=True, slots=True)
class WorldEntity:
    id: int
    category: EntityCategory
    position: Point
    bbox: BoundingBox
    belief: ExistenceBelief

    current_track: TrackKey | None
    track_history: tuple[TrackKey, ...]

    first_frame: int
    last_seen_frame: int
    last_evidence_epoch: int

    observation_count: int
    visible: bool

    @property
    def probability(self) -> float:
        return self.belief.probability

    @property
    def destroyed(self) -> bool:
        return self.belief.confirmed_destroyed

    @property
    def dormant(self) -> bool:
        return self.current_track is None and not self.destroyed


@dataclass(frozen=True, slots=True)
class Reidentification:
    entity_id: int
    previous_track: TrackKey
    new_track: TrackKey
    cost: float


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    frame: int
    evidence_epoch: int
    entities: tuple[WorldEntity, ...]

    @property
    def visible(self) -> tuple[WorldEntity, ...]:
        return tuple(
            entity
            for entity in self.entities
            if entity.visible and not entity.destroyed
        )

    @property
    def dormant(self) -> tuple[WorldEntity, ...]:
        return tuple(entity for entity in self.entities if entity.dormant)

    @property
    def destroyed(self) -> tuple[WorldEntity, ...]:
        return tuple(entity for entity in self.entities if entity.destroyed)

    def by_category(
        self,
        category: EntityCategory,
    ) -> tuple[WorldEntity, ...]:
        return tuple(entity for entity in self.entities if entity.category == category)

    def count(
        self,
        category: EntityCategory,
    ) -> CountDistribution:
        return count_distribution(
            [entity.probability for entity in self.by_category(category)]
        )


@dataclass(frozen=True, slots=True)
class RegistryUpdate:
    snapshot: RegistrySnapshot
    created: tuple[int, ...]
    reidentified: tuple[Reidentification, ...]
    detached: tuple[int, ...]
    ambiguous: tuple[TrackKey, ...]


def reidentification_cost(
    entity: WorldEntity,
    observation: RegistryObservation,
    frame: int,
    config: RegistryConfig = DEFAULT_CONFIG,
) -> float:
    if entity.destroyed:
        return inf

    if not entity.dormant:
        return inf

    if entity.category != observation.key.category:
        return inf

    if entity.probability < config.min_reidentification_probability:
        return inf

    age = frame - entity.last_seen_frame

    if age < 0 or age > config.max_reidentification_age:
        return inf

    distance = entity.position.distance_to(observation.position)

    if distance > config.max_reidentification_distance:
        return inf

    previous_area = entity.bbox.area
    current_area = observation.bbox.area

    ratio = max(previous_area, current_area) / min(previous_area, current_area)

    if ratio > config.max_size_ratio:
        return inf

    distance_cost = distance / config.max_reidentification_distance

    size_cost = log(ratio) / log(config.max_size_ratio)

    time_cost = age / config.max_reidentification_age

    return (
        config.distance_weight * distance_cost
        + config.size_weight * size_cost
        + config.time_weight * time_cost
    )


class EntityRegistry:
    def __init__(
        self,
        config: RegistryConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self.filter = ExistenceFilter(config.existence)

        self._entities: dict[int, WorldEntity] = {}
        self._bindings: dict[TrackKey, int] = {}

        self._next_id = 1
        self._frame = 0
        self._evidence_epoch = -1

    @property
    def frame(self) -> int:
        return self._frame

    @property
    def entities(self) -> tuple[WorldEntity, ...]:
        return tuple(self._entities.values())

    def reset(self) -> None:
        self._entities.clear()
        self._bindings.clear()

        self._next_id = 1
        self._frame = 0
        self._evidence_epoch = -1

    def get(
        self,
        entity_id: int,
    ) -> WorldEntity:
        return self._entities[entity_id]

    def entity_for_track(
        self,
        key: TrackKey,
    ) -> WorldEntity | None:
        entity_id = self._bindings.get(key)

        if entity_id is None:
            return None

        return self._entities[entity_id]

    def snapshot(self) -> RegistrySnapshot:
        return RegistrySnapshot(
            frame=self._frame,
            evidence_epoch=self._evidence_epoch,
            entities=self.entities,
        )

    def _create(
        self,
        observation: RegistryObservation,
    ) -> WorldEntity:
        belief = self.filter.initialize()

        belief = self.filter.update(
            belief,
            ExistenceEvidence.DETECTED,
            reliability=(self.config.detection_reliability * observation.score),
        )

        entity = WorldEntity(
            id=self._next_id,
            category=observation.key.category,
            position=observation.position,
            bbox=observation.bbox,
            belief=belief,
            current_track=observation.key,
            track_history=(observation.key,),
            first_frame=self._frame,
            last_seen_frame=self._frame,
            last_evidence_epoch=self._evidence_epoch,
            observation_count=1,
            visible=True,
        )

        self._next_id += 1

        self._entities[entity.id] = entity
        self._bindings[observation.key] = entity.id

        return entity

    def _observe(
        self,
        entity: WorldEntity,
        observation: RegistryObservation,
    ) -> WorldEntity:
        belief = entity.belief
        epoch = entity.last_evidence_epoch

        if epoch != self._evidence_epoch:
            belief = self.filter.update(
                belief,
                ExistenceEvidence.DETECTED,
                reliability=(self.config.detection_reliability * observation.score),
            )

            epoch = self._evidence_epoch

        history = entity.track_history

        if history[-1] != observation.key:
            history = (*history, observation.key)

        updated = replace(
            entity,
            position=observation.position,
            bbox=observation.bbox,
            belief=belief,
            current_track=observation.key,
            track_history=history,
            last_seen_frame=self._frame,
            last_evidence_epoch=epoch,
            observation_count=(entity.observation_count + 1),
            visible=True,
        )

        self._entities[entity.id] = updated
        self._bindings[observation.key] = entity.id

        return updated

    def _detach_inactive(
        self,
        active_tracks: set[TrackKey],
    ) -> tuple[int, ...]:
        detached = []

        for key, entity_id in tuple(self._bindings.items()):
            if key in active_tracks:
                continue

            entity = self._entities[entity_id]

            self._entities[entity_id] = replace(
                entity,
                current_track=None,
                visible=False,
            )

            del self._bindings[key]

            detached.append(entity_id)

        return tuple(detached)

    def _reidentify(
        self,
        observations: Sequence[RegistryObservation],
    ) -> tuple[
        dict[TrackKey, tuple[int, float]],
        tuple[TrackKey, ...],
    ]:
        dormant = [entity for entity in self._entities.values() if entity.dormant]

        by_track: dict[
            TrackKey,
            list[tuple[float, int]],
        ] = {}

        by_entity: dict[
            int,
            list[tuple[float, TrackKey]],
        ] = {}

        for observation in observations:
            for entity in dormant:
                cost = reidentification_cost(
                    entity,
                    observation,
                    self._frame,
                    self.config,
                )

                if not isfinite(cost):
                    continue

                by_track.setdefault(
                    observation.key,
                    [],
                ).append((cost, entity.id))

                by_entity.setdefault(
                    entity.id,
                    [],
                ).append((cost, observation.key))

        for candidates in by_track.values():
            candidates.sort()

        for candidates in by_entity.values():
            candidates.sort(
                key=lambda item: (
                    item[0],
                    item[1].category.value,
                    item[1].track_id,
                )
            )

        margin = self.config.ambiguity_margin

        accepted = {}
        ambiguous = []

        for key, candidates in by_track.items():
            cost, entity_id = candidates[0]

            track_ambiguous = len(candidates) > 1 and candidates[1][0] - cost < margin

            reverse = by_entity[entity_id]

            entity_ambiguous = (
                len(reverse) > 1 and reverse[1][0] - reverse[0][0] < margin
            )

            mutual = reverse[0][1] == key

            if track_ambiguous or entity_ambiguous or not mutual:
                ambiguous.append(key)
                continue

            accepted[key] = (entity_id, cost)

        return accepted, tuple(ambiguous)

    def update(
        self,
        observations: Sequence[RegistryObservation],
        active_tracks: Sequence[TrackKey],
        frame: int,
        evidence_epoch: int | None = None,
        visibility: Mapping[int, float] | None = None,
    ) -> RegistryUpdate:
        if type(frame) is not int:
            raise TypeError("Invalid frame type")

        if frame <= self._frame:
            raise ValueError("Frame must increase")

        epoch = frame if evidence_epoch is None else evidence_epoch

        if type(epoch) is not int:
            raise TypeError("Invalid evidence epoch type")

        if epoch < 0 or epoch < self._evidence_epoch:
            raise ValueError("Invalid evidence epoch")

        visibility = {} if visibility is None else visibility

        for value in visibility.values():
            validate_probability(value)

        active = set(active_tracks)

        observed_keys = [observation.key for observation in observations]

        if len(observed_keys) != len(set(observed_keys)):
            raise ValueError("Duplicate track observation")

        if not set(observed_keys).issubset(active):
            raise ValueError("Observation has inactive track")

        self._frame = frame
        self._evidence_epoch = epoch

        for entity_id, entity in tuple(self._entities.items()):
            if entity.visible:
                self._entities[entity_id] = replace(
                    entity,
                    visible=False,
                )

        detached = self._detach_inactive(active)

        created = []
        reidentified = []
        new_observations = []

        for observation in observations:
            entity = self.entity_for_track(observation.key)

            if entity is None:
                new_observations.append(observation)
                continue

            self._observe(
                entity,
                observation,
            )

        accepted, ambiguous = self._reidentify(new_observations)

        for observation in new_observations:
            match = accepted.get(observation.key)

            if match is None:
                entity = self._create(observation)
                created.append(entity.id)
                continue

            entity_id, cost = match
            entity = self._entities[entity_id]

            reidentified.append(
                Reidentification(
                    entity_id=entity_id,
                    previous_track=entity.track_history[-1],
                    new_track=observation.key,
                    cost=cost,
                )
            )

            self._observe(
                entity,
                observation,
            )

        for entity_id, entity in tuple(self._entities.items()):
            if entity.visible or entity.destroyed:
                continue

            if entity.last_evidence_epoch == epoch:
                continue

            entity_visibility = visibility.get(
                entity_id,
                0.0,
            )

            if entity_visibility == 0.0:
                continue

            belief = self.filter.update(
                entity.belief,
                ExistenceEvidence.MISSING,
                visibility=entity_visibility,
                reliability=self.config.absence_reliability,
            )

            self._entities[entity_id] = replace(
                entity,
                belief=belief,
                last_evidence_epoch=epoch,
            )

        return RegistryUpdate(
            snapshot=self.snapshot(),
            created=tuple(created),
            reidentified=tuple(reidentified),
            detached=detached,
            ambiguous=ambiguous,
        )

    def destruction_evidence(
        self,
        entity_id: int,
        reliability: float = 1.0,
    ) -> WorldEntity:
        entity = self.get(entity_id)

        belief = self.filter.update(
            entity.belief,
            ExistenceEvidence.DESTRUCTION,
            reliability=reliability,
        )

        updated = replace(
            entity,
            belief=belief,
        )

        self._entities[entity_id] = updated

        return updated

    def confirm_destroyed(
        self,
        entity_id: int,
    ) -> WorldEntity:
        entity = self.get(entity_id)

        if entity.current_track is not None:
            self._bindings.pop(
                entity.current_track,
                None,
            )

        updated = replace(
            entity,
            belief=self.filter.confirm_destroyed(entity.belief),
            current_track=None,
            visible=False,
        )

        self._entities[entity_id] = updated

        return updated
